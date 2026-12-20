import { createHash } from 'node:crypto';
import { mkdir, readFile, rename, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

export const model = Object.freeze({
  id: 'Xenova/paraphrase-multilingual-MiniLM-L12-v2',
  revision: '2c4055b12046f11709e9df2c122e59ffbdc2f900',
  dtype: 'q8',
  dimensions: 384,
  maxLength: 128,
  pooling: 'mean',
  normalized: true,
});

const cacheDir = fileURLToPath(new URL('../.embeddings/', import.meta.url));
let encoder;

async function loadEncoder() {
  const { env, pipeline } = await import('@huggingface/transformers');
  env.cacheDir = fileURLToPath(new URL('../.model-cache/', import.meta.url));
  env.allowLocalModels = false;
  const encode = await pipeline('feature-extraction', model.id, {
    revision: model.revision,
    dtype: model.dtype,
    device: 'cpu',
    session_options: { intraOpNumThreads: 4, interOpNumThreads: 1 },
  });
  encode.tokenizer.model_max_length = model.maxLength;
  return encode;
}

export function vectorParameter(vector) {
  if (!Array.isArray(vector) || vector.length !== model.dimensions
      || !vector.every(Number.isFinite) || !vector.some(value => value !== 0)) {
    throw new Error('Вектор должен содержать 384 конечных числа и иметь ненулевую норму.');
  }
  return JSON.stringify(vector);
}

export function documentText(row) {
  return `${row.title}. ${row.body}`;
}

export async function embed(texts) {
  encoder ??= loadEncoder();
  const encode = await encoder;
  const batchSize = 16;
  const vectors = [];
  for (let offset = 0; offset < texts.length; offset += batchSize) {
    const batch = texts.slice(offset, offset + batchSize);
    const result = await encode(batch, {
      pooling: model.pooling, normalize: model.normalized,
    });
    vectors.push(...result.tolist());
    if (texts.length > 100 && (offset + batchSize) % 320 === 0) {
      console.error(`Эмбеддинги: ${Math.min(offset + batchSize, texts.length)}/${texts.length}`);
    }
  }
  return vectors;
}

export async function cachedEmbeddings(texts) {
  const key = createHash('sha256').update(JSON.stringify([model, texts])).digest('hex');
  const path = join(cacheDir, `${key}.json`);
  try {
    const vectors = JSON.parse(await readFile(path, 'utf8'));
    if (vectors.length === texts.length) {
      vectors.forEach(vectorParameter);
      return vectors;
    }
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
  }
  const vectors = await embed(texts);
  vectors.forEach(vectorParameter);
  await mkdir(cacheDir, { recursive: true });
  const temporary = `${path}.${process.pid}.tmp`;
  await writeFile(temporary, JSON.stringify(vectors), 'utf8');
  await rename(temporary, path);
  return vectors;
}
