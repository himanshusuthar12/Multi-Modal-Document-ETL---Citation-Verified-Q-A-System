"""FastAPI application: document library, ingestion control, Q&A, metrics."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config, db, storage
from .etl import pipeline
from .qa import answerer
from .qa.llm import llm
from .retrieval import retriever

app = FastAPI(title="Multi-Modal Document ETL & Citation-Verified Q&A")

FRONTEND_DIR = Path(__file__).parent / "frontend"


@app.on_event("startup")
def _startup() -> None:
    db.init_db()


# --------------------------------------------------------------- documents ---
class UploadResponse(BaseModel):
    document_id: str
    filename: str
    status: str
    total_pages: int


@app.post("/api/documents", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    name = file.filename or "unnamed.pdf"
    if not name.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported")
    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty file")
    import uuid

    doc_id = uuid.uuid4().hex[:12]
    path = storage.save_upload(doc_id, name, data)
    pipeline.register_document(str(path), name, doc_id=doc_id)
    pipeline.start_ingestion(doc_id, str(path), llm=llm)
    row = db.query("SELECT * FROM documents WHERE id=?", (doc_id,))[0]
    return UploadResponse(
        document_id=doc_id,
        filename=row["filename"],
        status=row["status"],
        total_pages=row["total_pages"],
    )


@app.get("/api/documents")
def list_documents() -> list[dict]:
    rows = db.query(
        "SELECT * FROM documents ORDER BY created_at DESC"
    )
    out = []
    for r in rows:
        issues = db.query(
            "SELECT severity, category, page_number, message FROM issues "
            "WHERE document_id=? ORDER BY id DESC LIMIT 20",
            (r["id"],),
        )
        units = db.query(
            "SELECT stage, COUNT(*) AS n FROM units WHERE document_id=? "
            "GROUP BY stage",
            (r["id"],),
        )
        out.append(
            {
                "id": r["id"],
                "filename": r["filename"],
                "status": r["status"],
                "total_pages": r["total_pages"],
                "processed_pages": r["processed_pages"],
                "failed_units": r["failed_units"],
                "table_count": r["table_count"],
                "entity_count": r["entity_count"],
                "figure_count": r["figure_count"],
                "error": r["error"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
                "units": {u["stage"]: u["n"] for u in units},
                "issues": [dict(i) for i in issues],
            }
        )
    return out


@app.get("/api/documents/{doc_id}")
def get_document(doc_id: str) -> dict:
    rows = db.query("SELECT * FROM documents WHERE id=?", (doc_id,))
    if not rows:
        raise HTTPException(404, "Document not found")
    r = rows[0]
    pages = db.query(
        "SELECT page_number, char_count, has_scan, ocr_used FROM pages "
        "WHERE document_id=? ORDER BY page_number",
        (doc_id,),
    )
    tables = db.query(
        "SELECT id, page_number, region, flag FROM chunks WHERE document_id=? "
        "AND kind='table' ORDER BY page_number, ordinal",
        (doc_id,),
    )
    entities = db.query(
        "SELECT kind, value, page_number FROM entities WHERE document_id=? "
        "ORDER BY id LIMIT 200",
        (doc_id,),
    )
    issues = db.query(
        "SELECT * FROM issues WHERE document_id=? ORDER BY id DESC", (doc_id,)
    )
    return {
        **{k: r[k] for k in r.keys() if k != "sha256"},
        "pages": [dict(p) for p in pages],
        "tables": [dict(t) for t in tables],
        "entities": [dict(e) for e in entities],
        "issues": [dict(i) for i in issues],
    }


@app.post("/api/documents/{doc_id}/retry")
async def retry_document(doc_id: str) -> dict:
    rows = db.query("SELECT status FROM documents WHERE id=?", (doc_id,))
    if not rows:
        raise HTTPException(404, "Document not found")
    task = asyncio.get_running_loop().create_task(
        _guarded_retry(doc_id)
    )
    return {"document_id": doc_id, "status": "retrying"}


async def _guarded_retry(doc_id: str) -> None:
    try:
        await pipeline.retry_document(doc_id, llm=llm)
    except Exception as exc:  # noqa: BLE001
        db.execute(
            "UPDATE documents SET status='failed', error=?, updated_at=? WHERE id=?",
            (str(exc)[:500], db.now(), doc_id),
        )


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str) -> dict:
    rows = db.query("SELECT filename FROM documents WHERE id=?", (doc_id,))
    if not rows:
        raise HTTPException(404, "Document not found")
    db.execute("DELETE FROM documents WHERE id=?", (doc_id,))
    try:
        db.execute(
            "DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE "
            "document_id=?)",
            (doc_id,),
        )
    except Exception:  # noqa: BLE001
        pass
    storage.delete_upload(doc_id)
    return {"deleted": doc_id}


@app.get("/api/documents/{doc_id}/pages/{page_number}/image")
def page_image(doc_id: str, page_number: int):
    rows = db.query(
        "SELECT render_path FROM pages WHERE document_id=? AND page_number=?",
        (doc_id, page_number),
    )
    if not rows or not rows[0]["render_path"]:
        raise HTTPException(404, "Page render not available")
    path = Path(rows[0]["render_path"])
    if not path.exists():
        raise HTTPException(404, "Page render missing on disk")
    return FileResponse(path, media_type="image/png")


@app.get("/api/documents/{doc_id}/pages/{page_number}/text")
def page_text(doc_id: str, page_number: int) -> dict:
    rows = db.query(
        "SELECT text, region, kind, flag, payload, id FROM chunks WHERE "
        "document_id=? AND page_number=? ORDER BY kind='prose' DESC, ordinal",
        (doc_id, page_number),
    )
    return {
        "page_number": page_number,
        "chunks": [
            {
                "chunk_id": r["id"],
                "region": r["region"],
                "kind": r["kind"],
                "flag": r["flag"],
                "text": r["text"],
                "payload": db.loads(r["payload"]) if r["kind"] == "table" else None,
            }
            for r in rows
        ],
    }


# --------------------------------------------------------------------- Q&A ---
class AskRequest(BaseModel):
    question: str
    document_ids: list[str] | None = None
    stream: bool = False


class AskResponse(BaseModel):
    answer: str
    status: str
    citations: list[dict]
    latency_ms: int
    model: str
    problems: list[str]
    evidence: list[dict]
    prompt_tokens: int
    completion_tokens: int


@app.post("/api/ask")
async def ask(req: AskRequest) -> AskResponse:
    if not req.question.strip():
        raise HTTPException(400, "Question is empty")
    result = await answerer.answer_question(
        req.question, doc_ids=req.document_ids, llm=llm
    )
    return AskResponse(
        answer=result.answer,
        status=result.status,
        citations=result.citations,
        latency_ms=result.latency_ms,
        model=result.model,
        problems=result.problems,
        evidence=[
            {
                **e.citation(),
                "chunk_id": e.chunk_id,
                "score": round(e.score, 3),
                "flag": e.flag,
                "preview": e.text[:200],
            }
            for e in result.evidence
        ],
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
    )


@app.post("/api/ask/stream")
async def ask_stream(req: AskRequest):
    async def gen():
        async for event in answerer.stream_answer(
            req.question, doc_ids=req.document_ids, llm=llm
        ):
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ----------------------------------------------------------------- metrics ---
@app.get("/api/metrics")
def metrics() -> dict:
    ingest = db.query(
        "SELECT COUNT(*) AS calls, COALESCE(SUM(tokens_in),0) AS tin, "
        "COALESCE(SUM(tokens_out),0) AS tout, COALESCE(AVG(latency_ms),0) AS avg_ms, "
        "COALESCE(SUM(CASE WHEN ok=0 THEN 1 ELSE 0 END),0) AS failures "
        "FROM api_events WHERE scope='ingest'"
    )[0]
    queries = db.query(
        "SELECT COUNT(*) AS calls, COALESCE(SUM(tokens_in),0) AS tin, "
        "COALESCE(SUM(tokens_out),0) AS tout, COALESCE(AVG(latency_ms),0) AS avg_ms, "
        "COALESCE(SUM(CASE WHEN ok=0 THEN 1 ELSE 0 END),0) AS failures "
        "FROM api_events WHERE scope='query'"
    )[0]
    by_doc = db.query(
        """SELECT d.id, d.filename,
                  COUNT(DISTINCT u.unit_index) AS units,
                  SUM(CASE WHEN u.stage='failed' THEN 1 ELSE 0 END) AS failed,
                  COALESCE(SUM(u.attempts),0) AS attempts
           FROM documents d LEFT JOIN units u ON u.document_id=d.id
           GROUP BY d.id"""
    )
    qa = db.query(
        "SELECT status, COUNT(*) AS n, COALESCE(AVG(latency_ms),0) AS avg_ms "
        "FROM queries GROUP BY status"
    )
    recent = db.query(
        "SELECT question, status, latency_ms, prompt_tokens, completion_tokens, "
        "model, created_at FROM queries ORDER BY id DESC LIMIT 25"
    )
    return {
        "ingestion": dict(ingest),
        "queries": dict(queries),
        "llm_client": {
            "provider": llm.provider,
            "available": llm.available,
            "prompt_tokens_total": llm.usage.prompt_tokens,
            "completion_tokens_total": llm.usage.completion_tokens,
            "rate_limited_events": llm.usage.rate_limited,
            "errors": llm.usage.errors,
        },
        "per_document": [dict(r) for r in by_doc],
        "qa_breakdown": [dict(r) for r in qa],
        "recent_queries": [dict(r) for r in recent],
    }


@app.get("/api/config")
def get_config() -> dict:
    """Effective runtime configuration (never exposes API keys)."""
    provider = llm.provider
    models = {
        "groq": config.GROQ_MODEL,
        "openrouter": config.OPENROUTER_MODEL,
        "gemini": config.GEMINI_MODEL,
    }
    return {
        "storage": {
            "database_path": config.DATABASE_PATH,
            "upload_dir": config.UPLOAD_DIR,
            "page_render_dir": config.PAGE_RENDER_DIR,
        },
        "ingestion": {
            "concurrency": config.INGESTION_CONCURRENCY,
            "max_unit_retries": config.MAX_UNIT_RETRIES,
            "max_llm_chars_per_unit": config.MAX_LLM_CHARS_PER_UNIT,
            "supported_extensions": sorted(config.SUPPORTED_EXTENSIONS),
        },
        "retrieval": {
            "min_relevance_score": config.MIN_RELEVANCE_SCORE,
            "min_term_coverage": config.MIN_TERM_COVERAGE,
            "embedding_dim": config.EMBEDDING_DIM,
            "embedding_mode": "api" if config.EMBEDDING_API_BASE else "local deterministic",
        },
        "llm": {
            "rpm_limit": config.LLM_RPM,
            "provider": provider,
            "available": llm.available,
            "model": models.get(provider or ""),
            "mode": "generative" if llm.available else "extractive (no key configured)",
        },
    }


@app.get("/api/retrieve")
def debug_retrieve(q: str, doc_id: str | None = None, top_k: int = 8) -> list[dict]:
    evidence = retriever.retrieve(q, doc_ids=[doc_id] if doc_id else None, top_k=top_k)
    return [
        {**e.citation(), "chunk_id": e.chunk_id, "score": round(e.score, 3),
         "flag": e.flag, "preview": e.text[:200]}
        for e in evidence
    ]


# --------------------------------------------------------------- frontend ---
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def index():
    return FileResponse(FRONTEND_DIR / "index.html")
