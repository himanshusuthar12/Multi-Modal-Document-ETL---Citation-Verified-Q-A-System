"""Hybrid retriever: vector similarity + FTS5 keyword + structured table lookup.

Why hybrid (see ARCHITECTURE.md):
  * Semantic/vector search alone misses exact figures ("$4.7 billion") because
    the local embedder (and many free-tier embedders) blur numerals.
  * Keyword/FTS alone fails on paraphrased narrative questions
    ("supply chain risks" vs. "disruptions in logistics").
  * Pure SQL-over-tables cannot answer open-ended prose questions at all.

So: rank chunks with Reciprocal Rank Fusion (vector + FTS), then run a
structured numeric probe over `table_rows` and boost chunks whose tables
contain the question's numbers. The fused top-K chunks (each carrying
document/page/region) become the evidence pack for the Q&A layer.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from .. import config, db
from . import embedder

NUMBER_RE = re.compile(r"\d[\d,]*\.?\d*")


@dataclass
class Evidence:
    chunk_id: int
    document_id: str
    document_name: str
    page_number: int
    region: str
    kind: str
    text: str
    score: float
    flag: str | None = None
    matched_numbers: list[str] = field(default_factory=list)

    def citation(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "document": self.document_name,
            "page": self.page_number,
            "region": self.region,
            "kind": self.kind,
        }


def _numbers_in(text: str) -> list[str]:
    out = []
    for m in NUMBER_RE.findall(text or ""):
        normalized = m.replace(",", "")
        try:
            val = float(normalized)
        except ValueError:
            continue
        if val == 0:
            continue
        out.append(normalized)
    return out


def _vector_search(
    query_vec: list[float], doc_ids: list[str] | None, top_n: int = 60
) -> list[tuple[int, float]]:
    if doc_ids is not None and not doc_ids:
        return []
    if db.has_vec_extension():
        try:
            blob = embedder.to_blob(query_vec)
            if doc_ids:
                placeholders = ",".join("?" * len(doc_ids))
                rows = db.query(
                    f"""SELECT c.id AS id, v.distance FROM chunks_vec v
                        JOIN chunks c ON c.id = v.id
                        WHERE c.document_id IN ({placeholders})
                        ORDER BY v.distance LIMIT ?""",
                    (*doc_ids, top_n),
                )
            else:
                rows = db.query(
                    "SELECT id, distance FROM chunks_vec ORDER BY distance LIMIT ?",
                    (top_n,),
                )
            return [(r["id"], 1.0 / (1.0 + r["distance"])) for r in rows]
        except Exception:  # noqa: BLE001 - fall through to brute force
            pass
    # Brute-force cosine over blobs (fine for corpora of hundreds of docs).
    sql = "SELECT id, embedding FROM chunks WHERE embedding IS NOT NULL"
    params: list[Any] = []
    if doc_ids:
        placeholders = ",".join("?" * len(doc_ids))
        sql += f" AND document_id IN ({placeholders})"
        params = list(doc_ids)
    rows = db.query(sql, params)
    scored: list[tuple[int, float]] = []
    for row in rows:
        vec = embedder.from_blob(row["embedding"])
        if vec is None:
            continue
        scored.append((row["id"], embedder.cosine(query_vec, vec)))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_n]


def _fts_search(query: str, doc_ids: list[str] | None, top_n: int = 60) -> list[tuple[int, float]]:
    if doc_ids is not None and not doc_ids:
        return []
    # FTS5 syntax safety: quote each term, AND them.
    terms = [t for t in re.findall(r"\w+", query) if len(t) > 1][:12]
    if not terms:
        return []
    match = " ".join(f'"{t}"*' for t in terms)
    try:
        if doc_ids:
            placeholders = ",".join("?" * len(doc_ids))
            rows = db.query(
                f"""SELECT c.id AS id, bm25(chunks_fts) AS rank
                    FROM chunks_fts f JOIN chunks c ON c.id = f.rowid
                    WHERE chunks_fts MATCH ? AND c.document_id IN ({placeholders})
                    ORDER BY rank LIMIT ?""",
                (match, *doc_ids, top_n),
            )
        else:
            rows = db.query(
                """SELECT rowid AS id, bm25(chunks_fts) AS rank
                   FROM chunks_fts WHERE chunks_fts MATCH ?
                   ORDER BY rank LIMIT ?""",
                (match, top_n),
            )
    except Exception:  # noqa: BLE001 - malformed MATCH input
        return []
    # bm25 returns lower-is-better (negative); convert to positive score.
    return [(r["id"], max(0.0, -r["rank"])) for r in rows]


def _structured_table_probe(query: str, doc_ids: list[str] | None) -> dict[int, float]:
    """Find table rows containing numbers from the question -> chunk_id -> boost."""
    q_nums = set(_numbers_in(query))
    if not q_nums:
        return {}
    # Also probe near-matches (e.g. "4.7" matches "4,700" is too fuzzy; instead
    # match on the numeric value with trailing zeros stripped).
    q_vals: set[float] = set()
    for n in q_nums:
        try:
            q_vals.add(float(n))
        except ValueError:
            continue
    if not q_vals:
        return {}
    sql = "SELECT chunk_id, cells FROM table_rows"
    params: list[Any] = []
    if doc_ids:
        placeholders = ",".join("?" * len(doc_ids))
        sql += f" WHERE document_id IN ({placeholders})"
        params = list(doc_ids)
    boosts: dict[int, float] = {}
    for row in db.query(sql, params):
        cells: list[str] = db.loads(row["cells"], []) or []
        row_text = " ".join(cells)
        for n in _numbers_in(row_text):
            try:
                v = float(n)
            except ValueError:
                continue
            if any(math.isclose(v, qv, rel_tol=1e-4) for qv in q_vals):
                cid = row["chunk_id"]
                boosts[cid] = boosts.get(cid, 0.0) + 0.6
    return boosts


def _rrf(
    ranked_lists: list[list[tuple[int, float]]], k: int = 60
) -> dict[int, float]:
    scores: dict[int, float] = {}
    for ranked in ranked_lists:
        for rank, (cid, _raw) in enumerate(ranked, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return scores


def retrieve(
    question: str,
    doc_ids: list[str] | None = None,
    top_k: int = 8,
) -> list[Evidence]:
    query_vec = embedder.embed(question)
    vec_hits = _vector_search(query_vec, doc_ids)
    fts_hits = _fts_search(question, doc_ids)
    fused = _rrf([vec_hits, fts_hits])

    numeric_boosts = _structured_table_probe(question, doc_ids)
    for cid, boost in numeric_boosts.items():
        fused[cid] = fused.get(cid, 0.0) + boost

    if not fused:
        return []
    ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)[: top_k * 2]

    # Load chunk rows with document names.
    ids = [cid for cid, _ in ranked]
    placeholders = ",".join("?" * len(ids))
    rows = {
        r["id"]: r
        for r in db.query(
            f"""SELECT c.*, d.filename AS doc_name FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE c.id IN ({placeholders})""",
            ids,
        )
    }
    q_nums = set(_numbers_in(question))
    out: list[Evidence] = []
    max_score = ranked[0][1] if ranked else 1.0
    for cid, score in ranked:
        row = rows.get(cid)
        if row is None:
            continue
        text = row["text"]
        matched = [
            n for n in q_nums
            if n in text.replace(",", "") or n in text
        ]
        out.append(
            Evidence(
                chunk_id=cid,
                document_id=row["document_id"],
                document_name=row["doc_name"],
                page_number=row["page_number"],
                region=row["region"],
                kind=row["kind"],
                text=text[:6000],
                score=score / max_score,
                flag=row["flag"],
                matched_numbers=matched,
            )
        )
        if len(out) >= top_k:
            break
    # Prefer table chunks when the question is numeric.
    if q_nums:
        out.sort(key=lambda e: (e.kind == "table", e.score), reverse=True)
    return out[:top_k]


def top_relevance(evidence: list[Evidence]) -> float:
    return max((e.score for e in evidence), default=0.0)
