CREATE INDEX IF NOT EXISTS documents_embedding_hnsw
ON semantic_search.documents
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);
