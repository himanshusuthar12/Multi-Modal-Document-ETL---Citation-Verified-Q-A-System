# Multi-Modal Document ETL & Citation-Verified Q&A

The short version: you give it PDFs, it pulls them apart page by
page and stores everything in SQLite, then answers questions about what's in
those documents — but it has to be able to show you exactly where the answer
came from. Page number, and the table or figure region if that's what it used.
If it can't back a claim up, it says it doesn't know instead of guessing.

## Screenshots

**Library** — KPI cards up top, the document table underneath, quick actions
and the upload drop zone on the right:

![Library dashboard](docs/library.jpg)

**Q&A Workspace** — split screen: the answer and its citations on the left,
the cited page loaded on the right with the source region highlighted:

![Q&A workspace with citation viewer](docs/workspace.jpg)

**Metrics** — latency, token usage and rate-limit events per endpoint:

![Metrics view](docs/metrics.jpg)

The `Settings` and `Help & Support` views are in `docs/` as well.

## What's in here

- **Checkpointed ingestion.** Each page is its own unit of work with its own
  status row. If the process dies halfway through a 50-page filing it resumes
  at the page that failed, not page 1. Retries are capped, and after that the
  unit is marked failed rather than being retried forever. Nothing gets marked
  `done` until it's actually written out.
- **Text, tables and figures.** Prose goes in as chunks, tables go in twice
  (flattened for search, and row-by-row so you can look up an exact number),
  figures get rendered to PNG and captioned.
- **Hybrid retrieval.** Full-text search and vector search, fused with
  reciprocal rank fusion. Neither one alone was good enough — FTS misses
  paraphrases, vectors are bad at exact identifiers and years.
- **Refusals.** Questions about things the corpus doesn't contain get turned
  away. "What was the CEO's favourite colour in 2019" should come back as a
  refusal, not an invented answer.
- **Metrics.** `/api/metrics` tracks request counts, latency, token usage and
  rate-limit hits against the LLM provider.

## Setting it up

Python 3.10 or newer. I ran everything on 3.13.

```
pip install -r requirements.txt
```

One warning if you're on Windows and have conda installed: `pip` on your PATH
is probably conda's pip, and it will cheerfully install into an environment you
aren't using. Use this instead:

```
python -m pip install -r requirements.txt
```

That cost me an hour, so. Anyway.

OCR is optional. `pytesseract` is in the requirements but it needs the actual
Tesseract binary installed separately, and if it isn't there the extractor
just skips OCR and moves on. Nothing crashes.

## Running it

Three commands, in this order:

```
# 1. generate the sample PDFs (runs offline, nothing is downloaded)
python scripts/generate_samples.py

# 2. ingest them into the database
python scripts/seed.py

# 3. start the server
python run.py
```

Then open <http://127.0.0.1:8000>.

Step 1 writes three documents into `data/samples/` — two fictional annual
reports with financial tables and a vendor compliance review. They're synthetic
but they have the structure the pipeline cares about: multi-page, mixed
prose/tables/charts, a few numbers that only make sense read across rows.

`scripts/seed.py` takes a directory argument if you'd rather use your own
files:

```
python scripts/seed.py "C:\some\folder\of\pdfs"
```

Or skip seeding entirely — start the server first and upload PDFs through the
browser. It's the same pipeline, and you get to watch the per-page progress
ticks up.

## Asking it things

Left panel is the document list, right side is the chat. Click any citation
`[C3]` under an answer and the viewer jumps to that page and highlights the
region the claim was pulled from.

Things it should get right: numbers lifted out of tables, comparisons that
need two documents, "what does X say about Y" questions where the answer is a
sentence you can find. Things it should refuse: anything about a year no
document covers, anything not in the corpus at all, and questions where the
retrieved evidence doesn't actually contain the terms being asked about.

## Evaluation

```
python -W ignore evaluation/run_evaluation.py
```

Twelve cases in `evaluation/questions.json` — quantitative lookups, cross-doc
comparisons, qualitative questions, and three traps that are supposed to be
refused. Each case asserts on the answer text, whether citations exist, and
how many distinct documents the citations span.

Right now it's 12/12. Useful flags:

```
python evaluation/run_evaluation.py --filter trap      # just the refusals
python evaluation/run_evaluation.py --json results.json
```

The `-W ignore` is there because PyMuPDF prints deprecation warnings that
otherwise clutter the table. It runs against the pipeline directly, no server
needed, so make sure you've seeded first.

## LLM keys (optional)

Without any keys the system runs in **extractive mode** — answers are pulled
straight out of retrieved evidence rather than generated. That's the default
and it's what the evaluation runs on, so you don't need to configure anything
to see it work.

If you want generated answers, copy `.env.example` to `.env` and fill in one
of these. Whichever one you configure first is the one that gets used, so set
just a single key rather than all three:

| Provider | Free tier | Notes |
|---|---|---|
| Groq | yes | fastest, `llama-3.3-70b-versatile` |
| OpenRouter | yes | `llama-3.3-70b-instruct:free` |
| Gemini | yes | `gemini-2.0-flash` |

Same for embeddings — leave `EMBEDDING_*` empty and a deterministic local
embedder is used instead. Set them if you want real semantic vectors; the
retrieval interface doesn't change.

## Configuration

Everything lives in `app/config.py` and reads from the environment (or `.env`).
The ones you'd actually touch:

- `LLM_RPM` (30) — requests per minute toward the LLM API. Free tiers will
  cut you off otherwise.
- `MIN_TERM_COVERAGE` (0.5) — how much of a question's distinctive terms must
  appear in the retrieved evidence before it'll try to answer. Lower this and
  it gets chattier and more wrong; raise it and it refuses more.
- `MIN_RELEVANCE_SCORE` (0.12) — retrieval score floor.
- `MAX_UNIT_RETRIES` (3) — attempts per page before it's marked failed.
- `INGESTION_CONCURRENCY` (2) — pages processed in parallel.

## Layout

```
app/
  main.py            FastAPI routes (upload, ask, stream, metrics)
  config.py          env-driven settings
  db.py              SQLite schema + helpers (WAL, FTS5)
  storage.py         file storage, sha, page renders
  etl/
    extractor.py     PyMuPDF text/tables/figures, optional OCR
    pipeline.py      the checkpointed worker
  retrieval/
    embedder.py      local or API embeddings
    retriever.py     hybrid search + RRF fusion
  qa/
    answerer.py      orchestration, refusal gates
    verifier.py      citation + number checking
    llm.py           provider fallback, streaming, rate limiting
    prompts.py
  frontend/          plain HTML/CSS/JS, no build step
scripts/             sample generation, seeding, dataset fetch
evaluation/          the 12 cases + runner
```

## Things worth knowing

- Re-running `scripts/seed.py` is safe — it checks each file's SHA-256 first
  and skips anything already ingested, so you won't end up with the same
  document listed twice. Uploading the same PDF through the web UI *will* create
  a second entry; there's no dedupe on that path.
- `data/` is gitignored — database, uploads and page renders are all
  regenerable. Run the three commands above on a fresh clone and you're back
  where you started.
- There's no auth and no multi-user anything. It binds to `127.0.0.1` on
  purpose.
- `scripts/fetch_datasets.py` pulls real documents from SEC EDGAR and DocVQA
  if you want a less artificial corpus. It needs the `datasets` package and a
  network connection, and it fails loudly rather than silently giving you an
  empty folder — use `generate_samples.py` if you want to stay offline.
