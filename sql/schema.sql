CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS semantic_search;

CREATE TABLE IF NOT EXISTS semantic_search.documents (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_key text NOT NULL UNIQUE,
    title text NOT NULL CHECK (btrim(title) <> ''),
    body text NOT NULL CHECK (btrim(body) <> ''),
    topic text NOT NULL CHECK (btrim(topic) <> ''),
    embedding vector(384) NOT NULL CHECK (vector_norm(embedding) > 0)
);
