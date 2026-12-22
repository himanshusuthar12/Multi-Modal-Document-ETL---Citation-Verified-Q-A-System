"""Checkpointed, fault-tolerant ingestion pipeline.

Design:
  * A document is split into UNITS (one per page).
  * Each unit moves through stages: pending -> extracting -> indexing -> done,
    with an attempts counter. Every stage transition is committed to SQLite.
  * On failure the unit becomes `failed` with the error recorded; the document
    becomes `partial`. Retrying re-enqueues ONLY units not in `done`, so a
    50-page document that dies on page 37 resumes at page 37.
  * API calls (figure captioning) go through a shared rate limiter; rate-limit
    errors are retried with exponential backoff and never lose extracted data
    (extraction is committed before captioning).

No silent data loss: extraction anomalies are written to `issues` and surfaced
in the UI.
"""
from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import fitz

from .. import config, db
from . import extractor as ext
from ..retrieval import embedder

try:
    from ..qa.llm import LLMClient, RateLimited
except Exception:  # noqa: BLE001 - llm module imports httpx, always present in prod
    LLMClient = None  # type: ignore[assignment]

    class RateLimited(Exception):  # type: ignore[no-redef]
        pass


# ---------------------------------------------------------------------------
# Rate limiter (token bucket) shared by ingestion + Q&A
# ---------------------------------------------------------------------------
class RateLimiter:
    def __init__(self, rpm: int):
        self.rpm = max(1, rpm)
        self._interval = 60.0 / self.rpm
        self._lock = asyncio.Lock()
        self._next_slot = 0.0

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            wait = self._next_slot - now
            self._next_slot = max(now, self._next_slot) + self._interval
        if wait > 0:
            await asyncio.sleep(wait)


rate_limiter = RateLimiter(config.LLM_RPM)


# ---------------------------------------------------------------------------
# Document registration
# ---------------------------------------------------------------------------
@dataclass
class IngestResult:
    document_id: str
    status: str
    processed: int
    failed: int


def register_document(path: str, filename: str, doc_id: str | None = None) -> str:
    doc_id = doc_id or uuid.uuid4().hex[:12]
    import hashlib

    sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    now = db.now()
    db.execute(
        """INSERT INTO documents
           (id, filename, sha256, status, created_at, updated_at)
           VALUES (?,?,?,?,?,?)""",
        (doc_id, filename, sha, "pending", now, now),
    )
    doc = fitz.open(path)
    try:
        for i in range(doc.page_count):
            db.execute(
                "INSERT OR IGNORE INTO units (document_id, unit_index, stage, "
                "attempts, updated_at) VALUES (?,?, 'pending', 0, ?)",
                (doc_id, i, now),
            )
        db.execute(
            "UPDATE documents SET total_pages=?, updated_at=? WHERE id=?",
            (doc.page_count, now, doc_id),
        )
    finally:
        doc.close()
    return doc_id


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
async def ingest_document(
    document_id: str,
    path: str,
    llm: LLMClient | None = None,
    resume: bool = False,
) -> IngestResult:
    """Run (or resume) ingestion for a document. Units already `done` are skipped."""
    db.execute(
        "UPDATE documents SET status='processing', error=NULL, updated_at=? WHERE id=?",
        (db.now(), document_id),
    )

    pending = db.query(
        "SELECT unit_index FROM units WHERE document_id=? AND stage != 'done' "
        "ORDER BY unit_index",
        (document_id,),
    )
    unit_indexes = [r["unit_index"] for r in pending]
    total = db.scalar("SELECT total_pages FROM documents WHERE id=?", (document_id,)) or 0

    sem = asyncio.Semaphore(config.INGESTION_CONCURRENCY)
    results: list[tuple[int, str, str | None]] = []

    async def run_unit(idx: int) -> None:
        async with sem:
            outcome, err = await _process_unit(document_id, idx, path, llm)
            results.append((idx, outcome, err))

    await asyncio.gather(*(run_unit(i) for i in unit_indexes))

    failed = db.scalar(
        "SELECT COUNT(*) FROM units WHERE document_id=? AND stage='failed'",
        (document_id,),
    )
    done = db.scalar(
        "SELECT COUNT(*) FROM units WHERE document_id=? AND stage='done'",
        (document_id,),
    )
    if failed:
        status = "partial" if done else "failed"
    else:
        status = "completed"

    _finalize_document(document_id, status)
    return IngestResult(document_id, status, done or 0, failed or 0)


async def _process_unit(
    document_id: str, unit_index: int, path: str, llm: LLMClient | None
) -> tuple[str, str | None]:
    now = db.now()
    row = db.query(
        "SELECT attempts, stage FROM units WHERE document_id=? AND unit_index=?",
        (document_id, unit_index),
    )
    if not row:
        return "skipped", None
    attempts = row[0]["attempts"]
    if attempts >= config.MAX_UNIT_RETRIES and row[0]["stage"] == "failed":
        return "failed", row[0]["error"]

    db.execute(
        "UPDATE units SET stage='extracting', attempts=?, error=NULL, updated_at=? "
        "WHERE document_id=? AND unit_index=?",
        (attempts + 1, now, document_id, unit_index),
    )

    try:
        page_render = await asyncio.to_thread(_extract_and_store, document_id, unit_index, path)
        db.execute(
            "UPDATE units SET stage='indexing', updated_at=? WHERE document_id=? "
            "AND unit_index=?",
            (db.now(), document_id, unit_index),
        )
        await asyncio.to_thread(_index_unit, document_id, unit_index)
        # Figure captioning is best-effort and happens AFTER the unit's core
        # content is committed, so an API failure can never lose extracted data.
        if llm is not None:
            await _caption_figures(document_id, unit_index, llm)
        db.execute(
            "UPDATE units SET stage='done', updated_at=? WHERE document_id=? "
            "AND unit_index=?",
            (db.now(), document_id, unit_index),
        )
        return "done", None
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
        db.execute(
            "UPDATE units SET stage='failed', error=?, updated_at=? WHERE "
            "document_id=? AND unit_index=?",
            (err[:1000], db.now(), document_id, unit_index),
        )
        db.execute(
            "INSERT INTO issues (document_id, page_number, severity, category, "
            "message, created_at) VALUES (?,?,?,?,?,?)",
            (
                document_id,
                unit_index + 1,
                "error",
                "processing",
                f"Unit {unit_index + 1} failed (attempt {attempts + 1}): {err[:500]}",
                db.now(),
            ),
        )
        return "failed", err


def _extract_and_store(document_id: str, unit_index: int, path: str) -> str:
    doc = fitz.open(path)
    try:
        page = ext.extract_page(doc, unit_index)
    finally:
        doc.close()

    # Render page image for the frontend viewer + citation highlight.
    render_path = ""
    try:
        doc = fitz.open(path)
        try:
            pix = doc.load_page(unit_index).get_pixmap(dpi=110)
            out_dir = Path(config.PAGE_RENDER_DIR) / document_id
            out_dir.mkdir(parents=True, exist_ok=True)
            render_path = str(out_dir / f"page_{unit_index + 1}.png")
            pix.save(render_path)
        finally:
            doc.close()
    except Exception as exc:  # noqa: BLE001 - render is a convenience, not critical
        render_path = ""

    now = db.now()
    db.execute(
        "INSERT OR REPLACE INTO pages (document_id, page_number, width, height, "
        "char_count, has_scan, ocr_used, render_path) VALUES (?,?,?,?,?,?,?,?)",
        (
            document_id,
            page.page_number,
            page.width,
            page.height,
            len(page.text),
            1 if page.ocr_used else 0,
            1 if page.ocr_used else 0,
            render_path,
        ),
    )

    # Wipe prior content for this page (idempotent re-processing).
    chunk_ids = [
        r["id"]
        for r in db.query(
            "SELECT id FROM chunks WHERE document_id=? AND page_number=?",
            (document_id, page.page_number),
        )
    ]
    for cid in chunk_ids:
        db.execute("DELETE FROM table_rows WHERE chunk_id=?", (cid,))
    db.execute(
        "DELETE FROM chunks WHERE document_id=? AND page_number=?",
        (document_id, page.page_number),
    )
    db.execute(
        "DELETE FROM entities WHERE document_id=? AND page_number=?",
        (document_id, page.page_number),
    )
    db.execute(
        "DELETE FROM issues WHERE document_id=? AND page_number=? "
        "AND category IN ('table_split','ocr','unparseable')",
        (document_id, page.page_number),
    )

    for issue in page.issues:
        db.execute(
            "INSERT INTO issues (document_id, page_number, severity, category, "
            "message, created_at) VALUES (?,?,?,?,?,?)",
            (
                document_id,
                issue.get("page_number", page.page_number),
                issue.get("severity", "warning"),
                issue.get("category", "unparseable"),
                issue.get("message", ""),
                now,
            ),
        )

    # Store raw page text as the first prose chunk (keeps page-level grounding).
    if page.text.strip():
        db.execute(
            "INSERT INTO chunks (document_id, page_number, region, kind, ordinal, "
            "text, flag, payload, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (
                document_id,
                page.page_number,
                "body",
                "prose",
                0,
                page.text.strip(),
                "ocr_uncertain" if page.ocr_used and len(page.text) < 200 else None,
                None,
                now,
            ),
        )

    for table in page.tables:
        serialization = ext.table_to_serialization(table, page.page_number)
        flag = ",".join(table.flags) if table.flags else None
        cur = db.execute(
            "INSERT INTO chunks (document_id, page_number, region, kind, ordinal, "
            "text, flag, payload, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (
                document_id,
                page.page_number,
                f"table:{table.index}",
                "table",
                table.index,
                serialization,
                flag,
                db.dumps(table.rows),
                now,
            ),
        )
        chunk_id = cur.lastrowid
        for ri, cells in enumerate(table.rows):
            db.execute(
                "INSERT INTO table_rows (chunk_id, document_id, page_number, "
                "table_index, row_index, cells) VALUES (?,?,?,?,?,?)",
                (
                    chunk_id,
                    document_id,
                    page.page_number,
                    table.index,
                    ri,
                    db.dumps(cells),
                ),
            )

    for fig in page.figures:
        db.execute(
            "INSERT INTO chunks (document_id, page_number, region, kind, ordinal, "
            "text, flag, payload, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (
                document_id,
                page.page_number,
                f"figure:{fig.index}",
                "figure",
                fig.index,
                f"Figure on page {page.page_number}. {fig.caption}".strip(),
                None,
                db.dumps({"bbox": fig.bbox, "caption": fig.caption}),
                now,
            ),
        )

    # Cheap entity/metric extraction for the library sidebar.
    _extract_entities(document_id, page)
    return render_path


def _extract_entities(document_id: str, page: ext.PageExtraction) -> None:
    import re

    text = page.text
    now = db.now()
    seen: set[tuple[str, str]] = set()

    currency = re.findall(
        r"\$\s?\d[\d,]*(?:\.\d+)?\s?(?:million|billion|thousand)?", text
    )
    for m in currency[:30]:
        key = ("currency", m)
        if key not in seen:
            seen.add(key)
            db.execute(
                "INSERT INTO entities (document_id, page_number, kind, value) "
                "VALUES (?,?,?,?)",
                (document_id, page.page_number, "currency", m),
            )

    metrics = re.findall(
        r"\b(revenue|net income|R&D(?:\s+expense)?|operating income|gross margin|"
        r"total assets|liabilities|shareholders' equity|capex|EPS)\b",
        text,
        re.IGNORECASE,
    )
    for m in list(dict.fromkeys(x.lower() for x in metrics))[:30]:
        db.execute(
            "INSERT INTO entities (document_id, page_number, kind, value) "
            "VALUES (?,?,?,?)",
            (document_id, page.page_number, "metric", m),
        )

    orgs = re.findall(r"\b([A-Z][A-Za-z&.,]+(?:\s+[A-Z&][A-Za-z&.,]+){1,4})\b", text)
    stop = {"The", "This", "That", "These", "Those", "For", "Item", "Note", "Table"}
    for o in orgs[:20]:
        if o.split()[0] in stop or len(o) < 4:
            continue
        key = ("org", o)
        if key not in seen:
            seen.add(key)
            db.execute(
                "INSERT INTO entities (document_id, page_number, kind, value) "
                "VALUES (?,?,?,?)",
                (document_id, page.page_number, "org", o),
            )


def _index_unit(document_id: str, unit_index: int) -> None:
    rows = db.query(
        "SELECT id, text FROM chunks WHERE document_id=? AND page_number=? "
        "AND embedding IS NULL",
        (document_id, unit_index + 1),
    )
    for row in rows:
        vec = embedder.embed(row["text"][:6000])
        blob = embedder.to_blob(vec)
        db.execute(
            "UPDATE chunks SET embedding=? WHERE id=?", (blob, row["id"])
        )
        db.execute(
            "INSERT OR REPLACE INTO chunks_fts(rowid, text) VALUES (?,?)",
            (row["id"], row["text"][:50000]),
        )
        if db.has_vec_extension():
            try:
                db.execute(
                    "INSERT OR REPLACE INTO chunks_vec (id, embedding) VALUES (?,?)",
                    (row["id"], blob),
                )
            except Exception:  # noqa: BLE001 - fall back to brute-force scan
                pass


async def _caption_figures(
    document_id: str, unit_index: int, llm: LLMClient
) -> None:
    rows = db.query(
        "SELECT id, region, payload, text FROM chunks WHERE document_id=? AND "
        "page_number=? AND kind='figure'",
        (document_id, unit_index + 1),
    )
    for row in rows:
        payload = db.loads(row["payload"], {}) or {}
        if payload.get("caption"):
            continue  # caption already found in page text
        try:
            await rate_limiter.acquire()
            caption = await llm.caption_figure(payload.get("bbox"), row["text"])
        except RateLimited:
            db.execute(
                "INSERT INTO issues (document_id, page_number, severity, category, "
                "message, created_at) VALUES (?,?,?,?,?,?)",
                (
                    document_id,
                    unit_index + 1,
                    "warning",
                    "rate_limit",
                    "Rate limit hit while captioning a figure; figure left "
                    "without an LLM caption (content still indexed).",
                    db.now(),
                ),
            )
            continue
        except Exception as exc:  # noqa: BLE001 - captioning is best-effort
            db.execute(
                "INSERT INTO issues (document_id, page_number, severity, category, "
                "message, created_at) VALUES (?,?,?,?,?,?)",
                (
                    document_id,
                    unit_index + 1,
                    "warning",
                    "caption",
                    f"Figure captioning failed: {exc}"[:400],
                    db.now(),
                ),
            )
            continue
        if caption:
            payload["caption"] = caption
            db.execute(
                "UPDATE chunks SET text=?, payload=? WHERE id=?",
                (row["text"] + " " + caption, db.dumps(payload), row["id"]),
            )


def _finalize_document(document_id: str, status: str) -> None:
    now = db.now()
    table_count = db.scalar(
        "SELECT COUNT(*) FROM chunks WHERE document_id=? AND kind='table'",
        (document_id,),
    )
    entity_count = db.scalar(
        "SELECT COUNT(*) FROM entities WHERE document_id=?", (document_id,)
    )
    figure_count = db.scalar(
        "SELECT COUNT(*) FROM chunks WHERE document_id=? AND kind='figure'",
        (document_id,),
    )
    processed = db.scalar(
        "SELECT COUNT(*) FROM units WHERE document_id=? AND stage='done'",
        (document_id,),
    )
    failed = db.scalar(
        "SELECT COUNT(*) FROM units WHERE document_id=? AND stage='failed'",
        (document_id,),
    )
    db.execute(
        """UPDATE documents SET status=?, table_count=?, entity_count=?,
           figure_count=?, processed_pages=?, failed_units=?, updated_at=?
           WHERE id=?""",
        (
            status,
            table_count,
            entity_count,
            figure_count,
            processed or 0,
            failed or 0,
            now,
            document_id,
        ),
    )


async def retry_document(document_id: str, llm: LLMClient | None = None) -> IngestResult:
    """Resume a partial/failed document from its failed/pending units."""
    doc = db.query("SELECT filename FROM documents WHERE id=?", (document_id,))
    if not doc:
        raise KeyError(f"document {document_id} not found")
    from .. import storage

    path = storage.upload_path(document_id, doc[0]["filename"])
    # Reset failed units to pending so they get a fresh attempts budget.
    db.execute(
        "UPDATE units SET stage='pending', error=NULL, attempts=0 WHERE "
        "document_id=? AND stage='failed'",
        (document_id,),
    )
    return await ingest_document(document_id, str(path), llm=llm, resume=True)


def start_ingestion(document_id: str, path: str, llm: LLMClient | None = None) -> None:
    """Fire-and-forget entrypoint used by the API route (runs in the event loop)."""
    asyncio.get_running_loop().create_task(
        _guarded_ingest(document_id, path, llm)
    )


async def _guarded_ingest(document_id: str, path: str, llm: LLMClient | None) -> None:
    try:
        await ingest_document(document_id, path, llm=llm)
    except Exception as exc:  # noqa: BLE001 - never let a task die silently
        db.execute(
            "UPDATE documents SET status='failed', error=?, updated_at=? WHERE id=?",
            (str(exc)[:500], db.now(), document_id),
        )
        db.execute(
            "INSERT INTO issues (document_id, page_number, severity, category, "
            "message, created_at) VALUES (?,?,?,?,?,?)",
            (document_id, None, "error", "processing", str(exc)[:500], db.now()),
        )
