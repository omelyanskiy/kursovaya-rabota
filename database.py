import json
import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row

ROOT = Path(__file__).resolve().parent
INDEX = "documents_embedding_hnsw"
UPSERT = """
INSERT INTO semantic_search.documents (document_key, title, body, topic, embedding)
VALUES (%s, %s, %s, %s, %s::vector)
ON CONFLICT (document_key) DO UPDATE SET
    title = EXCLUDED.title, body = EXCLUDED.body, topic = EXCLUDED.topic,
    embedding = EXCLUDED.embedding
WHERE (documents.title, documents.body, documents.topic, documents.embedding)
   IS DISTINCT FROM (EXCLUDED.title, EXCLUDED.body, EXCLUDED.topic, EXCLUDED.embedding)
"""
SEARCH = """
SELECT id::text AS id, document_key, title, body, topic, embedding <=> %(vector)s::vector AS distance
FROM semantic_search.documents
ORDER BY embedding <=> %(vector)s::vector{tie_order}
LIMIT %(limit)s
"""


def connect():
    load_dotenv(ROOT / ".env")
    options = dict(autocommit=True, row_factory=dict_row, connect_timeout=10,
                   prepare_threshold=None, application_name="kursovaya-vector-search")
    if url := os.getenv("DATABASE_URL"):
        return psycopg.connect(url, **options)
    if not (password := os.getenv("COURSE_DB_PASSWORD")):
        raise ValueError("В файле .env задайте COURSE_DB_PASSWORD или DATABASE_URL.")
    return psycopg.connect(host="127.0.0.1", port=os.getenv("COURSE_DB_PORT", "5432"), dbname="semantic",
                           user="semantic", password=password, **options)


def run_sql(db, name):
    db.execute((ROOT / "sql" / name).read_text(encoding="utf-8"))


def vector_value(vector):
    return json.dumps(vector.tolist(), separators=(",", ":"), allow_nan=False)


def save_documents(db, documents, vectors):
    with db.transaction(), db.cursor() as cursor:
        cursor.executemany(UPSERT, ((*row, vector_value(vector))
                                   for row, vector in zip(documents, vectors, strict=True)))
        db.execute("ANALYZE semantic_search.documents")


def require_index(db):
    row = db.execute("""
        SELECT indisvalid AND indisready AS ready FROM pg_index
        WHERE indexrelid = to_regclass(%s)
    """, (f"semantic_search.{INDEX}",)).fetchone()
    if not row or not row["ready"]:
        raise ValueError("Индекс HNSW отсутствует или недействителен. Выполните команду index.")


def configure_search(db, mode, ef):
    exact = mode == "exact"
    sequential, indexed = ("on", "off") if exact else ("off", "on")
    db.execute("""
        SELECT set_config('enable_seqscan', %(sequential)s, true),
               set_config('enable_indexscan', %(indexed)s, true),
               set_config('enable_indexonlyscan', %(indexed)s, true),
               set_config('enable_bitmapscan', %(indexed)s, true),
               set_config('max_parallel_workers_per_gather', '0', true),
               set_config('jit', 'off', true),
               set_config('hnsw.ef_search', %(ef)s, true)
    """, {"sequential": sequential, "indexed": indexed, "ef": str(ef)})


def neighbors(db, vector, limit, mode, explain=False):
    query = SEARCH.format(tie_order=", documents.id" if mode == "exact" else "")
    parameters = {"vector": vector, "limit": limit}
    if not explain:
        return db.execute(query, parameters).fetchall()
    profile = db.execute("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + query,
                         parameters).fetchone()["QUERY PLAN"][0]
    nodes = [profile["Plan"]]
    for node in nodes:
        nodes.extend(node.get("Plans", []))
    indexed = any(node.get("Index Name") == INDEX for node in nodes)
    sequential = any(node["Node Type"] == "Seq Scan" for node in nodes)
    if (mode == "hnsw" and not indexed) or (mode == "exact" and (indexed or not sequential)):
        raise ValueError(f"План PostgreSQL не соответствует режиму {mode}.")
    return profile
