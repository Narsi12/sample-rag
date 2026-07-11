import config

# vector(N) must match config.EMBEDDING_DIMENSIONS — changing embedding models
# to one with a different output size requires dropping and recreating
# document_chunks (existing vectors are meaningless under a new model anyway).
CREATE_TABLES_SQL = f"""
CREATE TABLE IF NOT EXISTS users (
    id       SERIAL PRIMARY KEY,
    email    VARCHAR UNIQUE NOT NULL,
    password VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    id           SERIAL PRIMARY KEY,
    filename     VARCHAR NOT NULL,
    file_type    VARCHAR NOT NULL,
    storage_path VARCHAR NOT NULL,
    metadata     JSONB NOT NULL DEFAULT '{{}}',
    uploaded_at  TIMESTAMP DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS document_chunks (
    id          SERIAL PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    chunk_text  TEXT NOT NULL,
    metadata    JSONB NOT NULL DEFAULT '{{}}',
    embedding   vector({config.EMBEDDING_DIMENSIONS}),
    -- generated column: Postgres keeps this in sync with chunk_text automatically,
    -- so keyword search never sees stale text (see retrieval Stage 5)
    tsv         tsvector GENERATED ALWAYS AS (to_tsvector('english', chunk_text)) STORED
);

CREATE INDEX IF NOT EXISTS document_chunks_document_id_idx
    ON document_chunks (document_id);

-- HNSW: approximate nearest-neighbor index over the embedding column, so
-- similarity search doesn't have to scan every row. vector_cosine_ops makes
-- the `<=>` operator (cosine distance) the one this index accelerates —
-- has to match whatever operator similarity_search() actually queries with.
CREATE INDEX IF NOT EXISTS document_chunks_embedding_idx
    ON document_chunks USING hnsw (embedding vector_cosine_ops);

-- GIN index over the tsvector column, for the keyword half of hybrid retrieval.
CREATE INDEX IF NOT EXISTS document_chunks_tsv_idx
    ON document_chunks USING gin (tsv);
"""
