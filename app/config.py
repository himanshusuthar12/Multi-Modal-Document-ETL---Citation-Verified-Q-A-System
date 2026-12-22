"""Central configuration. All values can be overridden via environment / .env file."""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv() -> None:
    """Tiny .env loader (no external dependency)."""
    env_path = BASE_DIR / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()


def env(key: str, default: str = "") -> str:
    return os.environ.get(key, default)


# ---------------------------------------------------------------- database ---
DATABASE_PATH = str(BASE_DIR / env("DATABASE_PATH", "data/app.db"))
UPLOAD_DIR = str(BASE_DIR / "data" / "uploads")
PAGE_RENDER_DIR = str(BASE_DIR / "data" / "page_renders")

# --------------------------------------------------------------------- LLM ---
GROQ_API_KEY = env("GROQ_API_KEY")
GROQ_MODEL = env("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

OPENROUTER_API_KEY = env("OPENROUTER_API_KEY")
OPENROUTER_MODEL = env("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

GEMINI_API_KEY = env("GEMINI_API_KEY")
GEMINI_MODEL = env("GEMINI_MODEL", "gemini-2.0-flash")
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"

LLM_RPM = int(env("LLM_RPM", "30"))
MAX_UNIT_RETRIES = int(env("MAX_UNIT_RETRIES", "3"))
MIN_RELEVANCE_SCORE = float(env("MIN_RELEVANCE_SCORE", "0.12"))
# Minimum fraction of the question's distinctive terms that must appear in the
# retrieved evidence; trap questions score near zero and are refused.
MIN_TERM_COVERAGE = float(env("MIN_TERM_COVERAGE", "0.5"))

# ------------------------------------------------------------ embeddings ----
EMBEDDING_API_BASE = env("EMBEDDING_API_BASE")
EMBEDDING_API_KEY = env("EMBEDDING_API_KEY")
EMBEDDING_MODEL = env("EMBEDDING_MODEL")
EMBEDDING_DIM = 384  # dimension of the local deterministic embedder

# --------------------------------------------------------------- ingestion --
# One "unit" == one page. Checkpointing happens at unit granularity so a
# 50-page PDF that fails on page 37 resumes at page 37, not page 1.
INGESTION_CONCURRENCY = int(env("INGESTION_CONCURRENCY", "2"))
MAX_LLM_CHARS_PER_UNIT = 4000  # cap for per-page figure captioning / OCR cleanup

SUPPORTED_EXTENSIONS = {".pdf"}

for _dir in (UPLOAD_DIR, PAGE_RENDER_DIR, Path(DATABASE_PATH).parent):
    Path(_dir).mkdir(parents=True, exist_ok=True)
