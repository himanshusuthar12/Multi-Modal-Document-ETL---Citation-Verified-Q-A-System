"""File storage helpers for uploaded documents."""
from __future__ import annotations

import re
import shutil
from pathlib import Path

from . import config


def upload_path(document_id: str, filename: str) -> Path:
    safe = re.sub(r"[^\w.\-]+", "_", filename)[-120:]
    d = Path(config.UPLOAD_DIR) / document_id
    d.mkdir(parents=True, exist_ok=True)
    return d / safe


def save_upload(document_id: str, filename: str, data: bytes) -> Path:
    path = upload_path(document_id, filename)
    path.write_bytes(data)
    return path


def delete_upload(document_id: str) -> None:
    d = Path(config.UPLOAD_DIR) / document_id
    if d.exists():
        shutil.rmtree(d, ignore_errors=True)
    renders = Path(config.PAGE_RENDER_DIR) / document_id
    if renders.exists():
        shutil.rmtree(renders, ignore_errors=True)
