import { readFile } from 'node:fs/promises';
import pg from 'pg';
import { vectorParameter } from './embeddings.mjs';

const indexName = 'documents_embedding_hnsw';

export async function connect() {
  const localUrl = new URL('postgresql://semantic@127.0.0.1:55432/semantic');
  const password = process.env.COURSE_DB_PASSWORD;
  if (!process.env.DATABASE_URL && !password) {
    throw new Error('Для подключения заполните COURSE_DB_PASSWORD в локальном .env или задайте DATABASE_URL.');
  }
  localUrl.password = password ?? '';
  const db = new pg.Client({
    connectionString: process.env.DATABASE_URL || localUrl.href,
    connectionTimeoutMillis: 10000,
    application_name: 'kursovaya-vector-search',
  });
  await db.connect();
  return db;
}

export async function initialize(db) {
  await db.query(await readFile(new URL('../sql/schema.sql', import.meta.url), 'utf8'));
}

export async function buildIndex(db) {
  const start = performance.now();
  await db.query(await readFile(new URL('../sql/index.sql', import.meta.url), 'utf8'));
  return performance.now() - start;
}

export async function inTransaction(db, action, readOnly = false) {
  await db.query(readOnly ? 'BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY' : 'BEGIN');
  try {
    const result = await action();
    await db.query('COMMIT');
    return result;
  } catch (error) {
    await db.query('ROLLBACK');
    throw error;
  }
}

export async function saveDocuments(db, rows, vectors) {
  if (rows.length !== vectors.length) throw new Error('Число документов и векторов различается.');
  return inTransaction(db, async () => {
    for (let offset = 0; offset < rows.length; offset += 64) {
      const batch = rows.slice(offset, offset + 64);
      const values = [];
      const placeholders = batch.map(({ key, title, body, topic }, i) => {
        const first = values.length + 1;
        values.push(key, title, body, topic, vectorParameter(vectors[offset + i]));
        return `($${first}, $${first + 1}, $${first + 2}, $${first + 3}, $${first + 4}::vector)`;
      });
      await db.query(`
        INSERT INTO semantic_search.documents (document_key, title, body, topic, embedding)
        VALUES ${placeholders.join(', ')}
        ON CONFLICT (document_key) DO UPDATE SET
          title = EXCLUDED.title, body = EXCLUDED.body, topic = EXCLUDED.topic,
          embedding = EXCLUDED.embedding
        WHERE (documents.title, documents.body, documents.topic, documents.embedding)
          IS DISTINCT FROM (EXCLUDED.title, EXCLUDED.body, EXCLUDED.topic, EXCLUDED.embedding)
      `, values);
    }
    await db.query('ANALYZE semantic_search.documents');
  });
}

export async function assertIndex(db) {
  const { rows } = await db.query(`
    SELECT indisvalid, indisready FROM pg_index
    WHERE indexrelid = to_regclass('semantic_search.documents_embedding_hnsw')
  `);
  if (!rows[0]?.indisvalid || !rows[0]?.indisready) {
    throw new Error('Индекс HNSW отсутствует или недействителен. Выполните команду index.');
  }
}

export async function configureSearch(db, mode, ef) {
  const exact = mode === 'exact';
  await db.query(`
    SELECT set_config('enable_seqscan', $1, true),
           set_config('enable_indexscan', $2, true),
           set_config('enable_indexonlyscan', $2, true),
           set_config('enable_bitmapscan', $2, true),
           set_config('max_parallel_workers_per_gather', '0', true),
           set_config('jit', 'off', true),
           set_config('hnsw.ef_search', $3, true)
  `, [exact ? 'on' : 'off', exact ? 'off' : 'on', String(ef)]);
}

export function searchStatement(mode) {
  const tieOrder = mode === 'exact' ? ', id' : '';
  return `
    SELECT id, document_key, title, body, topic, embedding <=> $1::vector AS distance
    FROM semantic_search.documents
    ORDER BY embedding <=> $1::vector${tieOrder}
    LIMIT $2
  `;
}

export async function neighbors(db, vector, limit, mode) {
  return (await db.query(searchStatement(mode), [vector, limit])).rows;
}

export async function explain(db, vector, limit, mode) {
  const { rows } = await db.query(
    'EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) ' + searchStatement(mode),
    [vector, limit],
  );
  const profile = rows[0]['QUERY PLAN'][0];
  const visit = function* (node) {
    yield node;
    for (const child of node.Plans ?? []) yield* visit(child);
  };
  const nodes = [...visit(profile.Plan)];
  const usedHnsw = nodes.some(node => node['Index Name'] === indexName);
  if (mode === 'hnsw' ? !usedHnsw : !nodes.some(node => node['Node Type'] === 'Seq Scan') || usedHnsw) {
    throw new Error(`План не соответствует режиму ${mode}.`);
  }
  return profile;
}

export async function databaseFacts(db) {
  return (await db.query(`
    SELECT version() AS engine,
      (SELECT extversion FROM pg_extension WHERE extname = 'vector') AS pgvector,
      current_setting('shared_buffers') AS shared_buffers,
      pg_relation_size('semantic_search.documents')::integer AS table_bytes,
      pg_relation_size('semantic_search.documents_embedding_hnsw')::integer AS hnsw_bytes,
      (SELECT count(*)::integer FROM semantic_search.documents) AS documents
  `)).rows[0];
}
