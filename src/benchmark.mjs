import { cpus, platform, release, totalmem } from 'node:os';
import { demoDocuments, demoQueries } from './corpus.mjs';
import { cachedEmbeddings, model, vectorParameter } from './embeddings.mjs';
import { assertIndex, configureSearch, databaseFacts, explain, inTransaction, neighbors } from './db.mjs';

const mean = values => values.reduce((total, x) => total + x, 0) / values.length;
const k = 10;

export function recallAtK(reference, candidates, limit) {
  const ids = new Set(reference.slice(0, limit).map(row => row.document_key));
  const unique = new Set(candidates.slice(0, limit).map(row => row.document_key));
  return [...unique].filter(id => ids.has(id)).length / limit;
}

function relevance(rows, topic) {
  const rank = rows.findIndex(row => row.topic === topic) + 1;
  return {
    hit: Number(rank > 0),
    reciprocal_rank: rank > 0 ? 1 / rank : 0,
    precision: rows.filter(row => row.topic === topic).length / k,
  };
}

function summarize(measurements) {
  const latencies = measurements.map(row => row.ms).sort((a, b) => a - b);
  const percentile = p => latencies[Math.ceil(p * latencies.length) - 1];
  return {
    samples: latencies.length,
    p50_ms: percentile(0.5),
    p95_ms: percentile(0.95),
    recall_at_10: mean(measurements.map(row => row.recall)),
    hit_at_10: mean(measurements.map(row => row.hit)),
    mrr_at_10: mean(measurements.map(row => row.reciprocal_rank)),
    precision_at_10: mean(measurements.map(row => row.precision)),
    short_results: measurements.filter(row => row.count < k).length,
  };
}

export async function benchmark(db, repeats) {
  const queries = demoQueries();
  const documents = demoDocuments();
  const vectors = (await cachedEmbeddings(queries.map(query => query.text))).map(vectorParameter);
  return inTransaction(db, async () => {
    const facts = await databaseFacts(db);
    const keys = new Set((await db.query('SELECT document_key FROM semantic_search.documents'))
      .rows.map(row => row.document_key));
    if (keys.size !== documents.length || documents.some(row => !keys.has(row.key))) {
      throw new Error('Эксперимент требует отдельную базу с полным набором из команды seed.');
    }
    await assertIndex(db);
    const cases = [
      { label: 'exact', mode: 'exact', ef: 40 },
      ...[10, 20, 40, 100, 200].map(ef => ({ label: `hnsw-${ef}`, mode: 'hnsw', ef })),
    ];
    const reference = [];
    const plans = {};
    for (const test of cases) {
      await configureSearch(db, test.mode, test.ef);
      plans[test.label] = await explain(db, vectors[0], k, test.mode);
      for (const vector of vectors) {
        const rows = await neighbors(db, vector, test.mode === 'exact' ? k + 1 : k, test.mode);
        if (test.mode === 'exact') reference.push(rows);
      }
    }

    const measurements = Object.fromEntries(cases.map(test => [test.label, []]));
    for (let repetition = 0; repetition < repeats; repetition++) {
      for (let offset = 0; offset < cases.length; offset++) {
        const test = cases[(offset + repetition) % cases.length];
        await configureSearch(db, test.mode, test.ef);
        for (let i = 0; i < queries.length; i++) {
          const index = (i + repetition * 11) % queries.length;
          const start = performance.now();
          const rows = await neighbors(db, vectors[index], k, test.mode);
          const ms = performance.now() - start;
          measurements[test.label].push({
            repetition: repetition + 1, query_id: queries[index].id, ms, count: rows.length,
            recall: recallAtK(reference[index], rows, k),
            ...relevance(rows, queries[index].topic),
            first_key: rows[0]?.document_key ?? null,
            first_title: rows[0]?.title ?? null,
            first_distance: rows[0]?.distance ?? null,
          });
        }
      }
    }
    return {
      timestamp: new Date().toISOString(),
      model, ...facts, k, repeats,
      node: process.version,
      client_os: `${platform()} ${release()}`,
      client_cpu: cpus()[0]?.model,
      client_ram_bytes: totalmem(),
      boundary_ties: reference.filter(rows => rows[k - 1]?.distance === rows[k]?.distance).length,
      queries: queries.map((query, i) => ({
        ...query,
        exact_top3: reference[i].slice(0, 3).map(({ document_key, title, topic, distance }) =>
          ({ document_key, title, topic, distance })),
      })),
      summary: Object.fromEntries(cases.map(test => [test.label, summarize(measurements[test.label])])),
      plans, measurements,
    };
  }, true);
}
