CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS bible_chunks (
    id BIGSERIAL PRIMARY KEY,
    book TEXT NOT NULL,
    chapter INTEGER NOT NULL,
    verses TEXT NOT NULL,
    content TEXT NOT NULL,
    embedding VECTOR(384) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_bible_chunks_book_chapter
    ON bible_chunks (book, chapter, id);

CREATE TABLE IF NOT EXISTS bible_entities (
    id BIGSERIAL PRIMARY KEY,
    subject TEXT NOT NULL,
    subject_canonical TEXT NOT NULL,
    relation TEXT NOT NULL,
    object TEXT NOT NULL,
    parent TEXT,
    chunk_frequency INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (subject_canonical, relation, object)
);

ALTER TABLE bible_entities
    ADD COLUMN IF NOT EXISTS subject_canonical TEXT;

UPDATE bible_entities
SET subject_canonical = COALESCE(subject_canonical, lower(subject))
WHERE subject_canonical IS NULL;

ALTER TABLE bible_entities
    ALTER COLUMN subject_canonical SET NOT NULL;

ALTER TABLE bible_entities
    ADD COLUMN IF NOT EXISTS chunk_frequency INTEGER NOT NULL DEFAULT 0;

ALTER TABLE bible_entities
    DROP CONSTRAINT IF EXISTS bible_entities_subject_relation_object_key;

ALTER TABLE bible_entities
    ADD CONSTRAINT bible_entities_subject_canonical_relation_object_key
        UNIQUE (subject_canonical, relation, object);

CREATE TABLE IF NOT EXISTS chunk_entities (
    chunk_id BIGINT NOT NULL REFERENCES bible_chunks(id) ON DELETE CASCADE,
    entity_id BIGINT NOT NULL REFERENCES bible_entities(id) ON DELETE CASCADE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (chunk_id, entity_id)
);

CREATE INDEX IF NOT EXISTS idx_chunk_entities_entity ON chunk_entities (entity_id);

CREATE INDEX IF NOT EXISTS idx_bible_entities_canonical
    ON bible_entities (subject_canonical);

CREATE INDEX IF NOT EXISTS idx_bible_entities_parent ON bible_entities (parent);

CREATE INDEX IF NOT EXISTS idx_bible_chunks_embedding
    ON bible_chunks USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);

CREATE TABLE IF NOT EXISTS entity_aliases (
    alias TEXT PRIMARY KEY,
    canonical TEXT NOT NULL,
    entity_id BIGINT NOT NULL REFERENCES bible_entities(id) ON DELETE CASCADE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_entity_aliases_entity
    ON entity_aliases (entity_id);

CREATE TABLE IF NOT EXISTS entity_edges (
    source_entity_id BIGINT NOT NULL REFERENCES bible_entities(id) ON DELETE CASCADE,
    target_entity_id BIGINT NOT NULL REFERENCES bible_entities(id) ON DELETE CASCADE,
    weight INTEGER NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (source_entity_id, target_entity_id)
);

CREATE INDEX IF NOT EXISTS idx_entity_edges_weight
    ON entity_edges (weight DESC);

CREATE TABLE IF NOT EXISTS entity_relations (
    id BIGSERIAL PRIMARY KEY,
    chunk_id BIGINT NOT NULL REFERENCES bible_chunks(id) ON DELETE CASCADE,
    subject_entity_id BIGINT NOT NULL REFERENCES bible_entities(id) ON DELETE CASCADE,
    object_entity_id BIGINT NOT NULL REFERENCES bible_entities(id) ON DELETE CASCADE,
    action TEXT NOT NULL,
    verb_original TEXT,
    voice TEXT NOT NULL DEFAULT 'active',
    confidence REAL NOT NULL DEFAULT 1.0,
    sentence TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_entity_relations_subject
    ON entity_relations (subject_entity_id, action, object_entity_id);

CREATE INDEX IF NOT EXISTS idx_entity_relations_object
    ON entity_relations (object_entity_id, action, subject_entity_id);
