"""SQLite storage layer.

Storage & retrieval strategy (see ARCHITECTURE.md for the full defense):

  * Prose / figure descriptions  -> chunked text, FTS5 keyword index + vector index
  * Tables                       -> BOTH (a) chunked natural-language serialization
                                       for semantic retrieval, AND
                                    (b) normalized rows in relational tables for
                                       exact numerical lookup / dynamic SQL-ish
                                       answering.
  * Every unit of extracted content carries a citation key: (document, page,
    region) so answers can be grounded and verified.

WAL mode + one connection per operation keeps this safe for the async worker
pool without an external DB server.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Iterable

from . import config

_local = threading.local()

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS documents (
    id              TEXT PRIMARY KEY,
    filename        TEXT NOT NULL,
    sha256          TEXT,
    status          TEXT NOT NULL DEFAULT 'pending',
    -- pending | processing | completed | partial | failed
    total_pages     INTEGER DEFAULT 0,
    processed_pages INTEGER DEFAULT 0,
    failed_units    INTEGER DEFAULT 0,
    table_count     INTEGER DEFAULT 0,
    entity_count    INTEGER DEFAULT 0,
    figure_count    INTEGER DEFAULT 0,
    error           TEXT,
    created_at      TEXT,
    updated_at      TEXT
);

-- Checkpoint table: one row per page-unit. This is what makes resume work.
CREATE TABLE IF NOT EXISTS units (
    document_id TEXT NOT NULL,
    unit_index  INTEGER NOT NULL,     -- page number (0-based)
    stage       TEXT NOT NULL DEFAULT 'pending',
    -- pending | extracting | indexing | done | failed
    attempts    INTEGER NOT NULL DEFAULT 0,
    error       TEXT,
    updated_at  TEXT,
    PRIMARY KEY (document_id, unit_index),
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS pages (
    document_id TEXT NOT NULL,
    page_number INTEGER NOT NULL,     -- 1-based, as shown to users
    width       REAL, height REAL,
    char_count  INTEGER DEFAULT 0,
    has_scan    INTEGER DEFAULT 0,    -- page needed OCR
    ocr_used    INTEGER DEFAULT 0,
    render_path TEXT,
    PRIMARY KEY (document_id, page_number),
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
);

-- Unified content index: prose, table serializations, figure captions.
CREATE TABLE IF NOT EXISTS chunks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    region      TEXT NOT NULL,        -- 'body', 'table:3', 'figure:2'
    kind        TEXT NOT NULL,        -- 'prose' | 'table' | 'figure'
    ordinal     INTEGER DEFAULT 0,
    text        TEXT NOT NULL,
    embedding   BLOB,                 -- float32 vector, may be NULL
    flag        TEXT,                 -- NULL | 'split_across_pages' | 'ocr_uncertain' | ...
    -- Structured payload for tables (rows as list of lists) when kind='table'.
    payload     TEXT,
    created_at  TEXT,
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
);

-- Normalized table rows for exact numerical queries.
CREATE TABLE IF NOT EXISTS table_rows (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    chunk_id    INTEGER NOT NULL,
    document_id TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    table_index INTEGER NOT NULL,
    row_index   INTEGER NOT NULL,
    cells       TEXT NOT NULL,        -- JSON array of cell strings
    FOREIGN KEY (chunk_id) REFERENCES chunks(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS entities (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id TEXT NOT NULL,
    page_number INTEGER,
    kind        TEXT,                 -- 'person' | 'org' | 'metric' | 'currency' ...
    value       TEXT,
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
);

-- Everything that was NOT silently dropped, surfaced in the UI.
CREATE TABLE IF NOT EXISTS issues (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id TEXT NOT NULL,
    page_number INTEGER,
    severity    TEXT NOT NULL,        -- 'warning' | 'error'
    category    TEXT,                 -- 'table_split' | 'ocr' | 'unparseable' | ...
    message     TEXT NOT NULL,
    created_at  TEXT,
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
);

-- Query + metrics history (rate-limit / cost awareness).
CREATE TABLE IF NOT EXISTS queries (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    question      TEXT NOT NULL,
    answer        TEXT,
    status        TEXT,               -- 'answered' | 'refused' | 'error'
    citations     TEXT,               -- JSON array
    doc_ids       TEXT,               -- JSON array of scoped document ids
    latency_ms    INTEGER,
    prompt_tokens INTEGER DEFAULT 0,
    completion_tokens INTEGER DEFAULT 0,
    model         TEXT,
    created_at    TEXT
);

CREATE TABLE IF NOT EXISTS api_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    scope       TEXT NOT NULL,        -- 'ingest' | 'query'
    document_id TEXT,
    ok          INTEGER NOT NULL,
    latency_ms  INTEGER,
    tokens_in   INTEGER DEFAULT 0,
    tokens_out  INTEGER DEFAULT 0,
    error       TEXT,
    created_at  TEXT
);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text, content='chunks', content_rowid='id'
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(document_id, page_number);
CREATE INDEX IF NOT EXISTS idx_rows_lookup ON table_rows(document_id, row_index);
CREATE INDEX IF NOT EXISTS idx_issues_doc ON issues(document_id);
"""

VEC_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0(
    id INTEGER PRIMARY KEY, embedding float[{dim}]
);
"""


def _connect() -> sqlite3.Connection:
    conn = getattr(_local, "conn", None)
    if conn is None:
        conn = sqlite3.connect(config.DATABASE_PATH, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        _local.conn = conn
    return conn


def init_db() -> None:
    # vec0 extension (sqlite-vec) is optional: fall back to brute-force cosine.
    sql = SCHEMA.replace("{dim}", str(config.EMBEDDING_DIM))
    conn = _connect()
    try:
        conn.executescript(sql)
    except sqlite3.Error:
        # vec0 unavailable -> recreate schema without the vector table.
        sql_no_vec = SCHEMA.replace("{dim}", str(config.EMBEDDING_DIM))
        conn.executescript(sql_no_vec)
    conn.commit()
    try:
        conn.executescript(VEC_SCHEMA.replace("{dim}", str(config.EMBEDDING_DIM)))
        conn.commit()
    except sqlite3.Error:
        pass


def has_vec_extension() -> bool:
    try:
        return _connect().execute(
            "SELECT name FROM sqlite_master WHERE name='chunks_vec'"
        ).fetchone() is not None and _connect().execute(
            "SELECT name FROM pragma_module_list WHERE name='vec0'"
        ).fetchone() is not None
    except sqlite3.Error:
        return False


def query(sql: str, params: Iterable[Any] = ()) -> list[sqlite3.Row]:
    conn = _connect()
    cur = conn.execute(sql, tuple(params))
    rows = cur.fetchall()
    if cur.description is None or sql.strip().upper().startswith(
        ("INSERT", "UPDATE", "DELETE", "CREATE", "DROP", "REPLACE")
    ):
        conn.commit()
    return rows


def execute(sql: str, params: Iterable[Any] = ()) -> sqlite3.Cursor:
    conn = _connect()
    cur = conn.execute(sql, tuple(params))
    conn.commit()
    return cur


def scalar(sql: str, params: Iterable[Any] = ()) -> Any:
    row = query(sql, params)
    return row[0][0] if row else None


def now() -> str:
    import datetime

    return datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z"


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


def loads(text: str | None, default: Any = None) -> Any:
    if not text:
        return default
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return default
