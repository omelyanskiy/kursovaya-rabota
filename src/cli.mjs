import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { benchmark } from './benchmark.mjs';
import { demoDocuments } from './corpus.mjs';
import { cachedEmbeddings, documentText, embed, vectorParameter } from './embeddings.mjs';
import {
  assertIndex, buildIndex, configureSearch, connect, explain, initialize, inTransaction,
  neighbors, saveDocuments,
} from './db.mjs';

const usage = `node src/cli.mjs <команда>
  init                           Создать расширение, схему и таблицу
  seed                           Загрузить 2700 учебных документов
  ingest <файл.jsonl>             Загрузить документы по ключам
  index                          Построить HNSW
  search <запрос> [--mode hnsw|exact] [--k 10] [--ef 40] [--explain]
  benchmark [--repeats 7] [--out results/benchmark.json]`;

function numberOption(value, name, min, max) {
  if (!/^\d+$/.test(value) || Number(value) < min || Number(value) > max) {
    throw new Error(`Параметр --${name}: требуется целое число от ${min} до ${max}.`);
  }
  return Number(value);
}

async function importedDocuments(path) {
  const keys = new Set();
  const lines = (await readFile(path, 'utf8')).replace(/^\uFEFF/, '').split(/\r?\n/);
  const documents = [];
  for (const [i, line] of lines.entries()) {
    if (!line.trim()) continue;
    try {
      const record = JSON.parse(line);
      const values = ['key', 'title', 'body', 'topic'].map(field => {
        if (typeof record?.[field] !== 'string' || !record[field].trim() || record[field].includes('\0')) {
          throw new Error(`поле ${field} должно содержать непустую строку без NUL`);
        }
        return record[field].trim();
      });
      const [key, title, body, topic] = values;
      if (key.startsWith('demo/') || keys.has(key)) throw new Error('зарезервированный или повторный ключ');
      keys.add(key);
      documents.push({ key, title, body, topic });
    } catch (error) {
      throw new Error(`Строка ${i + 1}: ${error.message}`, { cause: error });
    }
  }
  if (!documents.length) throw new Error('В файле нет документов.');
  return documents;
}

function parse(command, args) {
  const options = {
    search: {
      mode: { type: 'string', default: 'hnsw' }, k: { type: 'string', default: '10' },
      ef: { type: 'string', default: '40' }, explain: { type: 'boolean', default: false },
    },
    benchmark: {
      repeats: { type: 'string', default: '7' },
      out: { type: 'string', default: 'results/benchmark.json' },
    },
  };
  const parsed = parseArgs({ args, options: options[command] ?? {}, allowPositionals: true });
  const required = ['search', 'ingest'].includes(command) ? 1 : 0;
  if (parsed.positionals.length !== required) throw new Error(usage);
  return parsed;
}

async function run([command, ...args]) {
  if (!command || command === '--help') {
    console.log(usage);
    return;
  }
  if (!['init', 'seed', 'ingest', 'index', 'search', 'benchmark'].includes(command)) {
    throw new Error(usage);
  }
  const { values, positionals: [argument] } = parse(command, args);
  let searchOptions;
  if (command === 'search') {
    const mode = values.mode;
    if (mode !== 'exact' && mode !== 'hnsw') throw new Error('Режим поиска: exact или hnsw.');
    if (!argument.trim() || argument.includes('\0')) throw new Error('Недопустимый поисковый запрос.');
    const k = numberOption(values.k, 'k', 1, 100);
    const ef = numberOption(values.ef, 'ef', 1, 1000);
    if (mode === 'hnsw' && ef < k) throw new Error('Для HNSW требуется --ef не меньше --k.');
    searchOptions = { mode, k, ef };
  }
  const repeats = command === 'benchmark' ? numberOption(values.repeats, 'repeats', 1, 100) : 0;
  const documents = command === 'seed' ? demoDocuments()
    : command === 'ingest' ? await importedDocuments(argument) : null;
  const db = await connect();
  try {
    if (documents) {
      const vectors = await cachedEmbeddings(documents.map(documentText));
      await saveDocuments(db, documents, vectors);
      console.log(JSON.stringify({ processed: documents.length }, null, 2));
    } else if (command === 'init') {
      await initialize(db);
      console.log('Схема semantic_search готова.');
    } else if (command === 'index') {
      const buildMs = await buildIndex(db);
      await assertIndex(db);
      console.log(JSON.stringify({ index_command_ms: buildMs }, null, 2));
    } else if (command === 'search') {
      const { mode, k, ef } = searchOptions;
      if (mode === 'hnsw') await assertIndex(db);
      const [embedding] = await embed([argument]);
      const vector = vectorParameter(embedding);
      const result = await inTransaction(db, async () => {
        await configureSearch(db, mode, ef);
        const rows = await neighbors(db, vector, k, mode);
        const plan = values.explain ? await explain(db, vector, k, mode) : undefined;
        return { mode, query: argument, hits: rows, plan };
      }, true);
      console.log(JSON.stringify(result, null, 2));
    } else {
      const result = await benchmark(db, repeats);
      const path = resolve(values.out);
      await mkdir(dirname(path), { recursive: true });
      await writeFile(path, JSON.stringify(result, null, 2) + '\n', 'utf8');
      console.log(JSON.stringify(result.summary, null, 2));
    }
  } finally {
    await db.end();
  }
}

run(process.argv.slice(2)).catch(error => {
  console.error(error.message);
  process.exitCode = 1;
});
