import platform
from datetime import datetime, timezone
from math import ceil
from statistics import mean
from time import perf_counter

from corpus import demo_corpus
from database import configure_search, neighbors, require_index, vector_value
from embeddings import DIMENSIONS, MAX_TOKENS, MODEL, REVISION, cached_embeddings

K = 10
CASES = [("exact", "exact", 40)] + [(f"hnsw-{ef}", "hnsw", ef) for ef in (10, 20, 40, 100, 200)]


def metrics(reference, rows, topic):
    expected = {row["document_key"] for row in reference[:K]}
    returned = {row["document_key"] for row in rows}
    ranks = [rank for rank, row in enumerate(rows, 1) if row["topic"] == topic]
    return {
        "recall": len(expected & returned) / K,
        "hit": int(bool(ranks)),
        "reciprocal_rank": 1 / ranks[0] if ranks else 0,
        "precision": len(ranks) / K,
    }


def summarize(samples):
    latency = sorted(row["ms"] for row in samples)
    return {
        "samples": len(latency),
        "p50_ms": latency[ceil(len(latency) * 0.50) - 1],
        "p95_ms": latency[ceil(len(latency) * 0.95) - 1],
        "recall_at_10": mean(row["recall"] for row in samples),
        "hit_at_10": mean(row["hit"] for row in samples),
        "mrr_at_10": mean(row["reciprocal_rank"] for row in samples),
        "precision_at_10": mean(row["precision"] for row in samples),
        "short_results": sum(row["count"] < K for row in samples),
    }


def run_benchmark(db, repeats):
    documents, queries = demo_corpus()
    vectors = list(map(vector_value, cached_embeddings([query["text"] for query in queries])))
    with db.transaction():
        db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        require_index(db)
        keys = db.execute("SELECT document_key FROM semantic_search.documents").fetchall()
        if {row["document_key"] for row in keys} != {row[0] for row in documents}:
            raise ValueError("Эксперимент требует базу с полным набором из команды seed.")
        facts = db.execute("""
            SELECT version() AS engine,
                (SELECT extversion FROM pg_extension WHERE extname = 'vector') AS pgvector,
                current_setting('shared_buffers') AS shared_buffers,
                pg_relation_size('semantic_search.documents') AS table_bytes,
                pg_relation_size('semantic_search.documents_embedding_hnsw') AS hnsw_bytes
        """).fetchone()
        reference, plans = [], {}
        for label, mode, ef in CASES:
            configure_search(db, mode, ef)
            plans[label] = neighbors(db, vectors[0], K, mode, explain=True)
            for vector in vectors:
                rows = neighbors(db, vector, K + 1 if mode == "exact" else K, mode)
                if mode == "exact":
                    reference.append(rows)

        measurements = {label: [] for label, _, _ in CASES}
        for repeat in range(repeats):
            shift = repeat % len(CASES)
            for label, mode, ef in CASES[shift:] + CASES[:shift]:
                configure_search(db, mode, ef)
                for position in range(len(queries)):
                    i = (position + repeat * 11) % len(queries)
                    start = perf_counter()
                    rows = neighbors(db, vectors[i], K, mode)
                    elapsed = (perf_counter() - start) * 1000
                    first = rows[0] if rows else {}
                    measurements[label].append({
                        "query_id": queries[i]["id"], "repetition": repeat + 1,
                        "ms": elapsed, "count": len(rows),
                        **metrics(reference[i], rows, queries[i]["topic"]),
                        "first_key": first.get("document_key"), "first_title": first.get("title"),
                        "first_distance": first.get("distance"),
                    })

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "client_os": platform.platform(),
        "model": {"id": MODEL, "revision": REVISION, "dtype": "q8", "dimensions": DIMENSIONS,
                  "maxLength": MAX_TOKENS, "pooling": "mean", "normalized": True},
        **facts, "k": K, "repeats": repeats, "documents": len(documents),
        "boundary_ties": sum(len(rows) > K and rows[K - 1]["distance"] == rows[K]["distance"]
                             for rows in reference),
        "queries": [dict(query, exact_top3=[
            {key: row[key] for key in ("document_key", "title", "topic", "distance")}
            for row in rows[:3]
        ]) for query, rows in zip(queries, reference, strict=True)],
        "summary": {label: summarize(samples) for label, samples in measurements.items()},
        "plans": plans, "measurements": measurements,
    }
