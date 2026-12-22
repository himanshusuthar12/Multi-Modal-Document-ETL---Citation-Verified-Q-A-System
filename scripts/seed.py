"""Seed the database by ingesting a directory of PDFs (headless, no UI).

Usage:
    python scripts/seed.py [samples_dir]

Defaults to data/samples. Prints per-document status when done.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import config, db, storage  # noqa: E402
from app.etl import pipeline  # noqa: E402
from app.qa.llm import llm  # noqa: E402


async def main() -> int:
    directory = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "data" / "samples")
    pdfs = sorted(directory.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs in {directory}. Run scripts/generate_samples.py first.")
        return 1

    db.init_db()
    jobs = []
    for pdf in pdfs:
        # skip duplicates by sha
        import hashlib

        sha = hashlib.sha256(pdf.read_bytes()).hexdigest()
        existing = db.query("SELECT id FROM documents WHERE sha256=?", (sha,))
        if existing:
            print(f"  skip (already ingested): {pdf.name}")
            continue
        import uuid

        doc_id = uuid.uuid4().hex[:12]
        path = storage.save_upload(doc_id, pdf.name, pdf.read_bytes())
        pipeline.register_document(str(path), pdf.name, doc_id=doc_id)
        print(f"  ingesting {pdf.name} …")
        jobs.append(pipeline.ingest_document(doc_id, str(path), llm=llm))

    if jobs:
        await asyncio.gather(*jobs)

    print("\nDocument status:")
    for r in db.query("SELECT filename, status, total_pages, processed_pages, "
                      "table_count, entity_count, failed_units FROM documents"):
        print(f"  {r['filename']}: {r['status']} "
              f"({r['processed_pages']}/{r['total_pages']} pages, "
              f"{r['table_count']} tables, {r['entity_count']} entities, "
              f"{r['failed_units']} failed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
