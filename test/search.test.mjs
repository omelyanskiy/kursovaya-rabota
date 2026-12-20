import assert from 'node:assert/strict';
import test from 'node:test';
import { demoDocuments, demoQueries } from '../src/corpus.mjs';
import { model, vectorParameter } from '../src/embeddings.mjs';
import { recallAtK } from '../src/benchmark.mjs';
import { searchStatement } from '../src/db.mjs';

test('Корпус содержит уникальные ключи и два запроса для каждой темы', () => {
  const documents = demoDocuments();
  const queries = demoQueries();
  const topics = new Set(documents.map(row => row.topic));
  assert.equal(documents.length, 2700);
  assert.equal(new Set(documents.map(row => row.key)).size, documents.length);
  assert.equal(new Set(documents.map(row => row.body + row.title)).size, documents.length);
  assert.equal(topics.size, 18);
  assert.equal(queries.length, 36);
  for (const topic of topics) assert.equal(queries.filter(row => row.topic === topic).length, 2);
});

test('В PostgreSQL передаются векторы нужной размерности с ненулевой нормой', () => {
  const vector = Array(model.dimensions).fill(0);
  assert.throws(() => vectorParameter(vector), /ненулевую норму/);
  assert.throws(() => vectorParameter([1]), /384/);
  vector[0] = NaN;
  assert.throws(() => vectorParameter(vector), /конечных/);
  vector[0] = 1;
  assert.deepEqual(JSON.parse(vectorParameter(vector)), vector);
});

test('Recall@k сохраняет знаменатель при укороченной выдаче и не считает дубликаты', () => {
  const rows = keys => keys.map(document_key => ({ document_key }));
  assert.equal(recallAtK(rows(['1', '2', '3', '4']), rows(['2', '2', '5']), 4), 0.25);
});

test('SQL для HNSW сохраняет совместимый порядок сортировки по расстоянию', () => {
  assert.match(searchStatement('hnsw'), /ORDER BY embedding <=> \$1::vector\s+LIMIT \$2/);
  assert.match(searchStatement('exact'), /ORDER BY embedding <=> \$1::vector, id/);
});
