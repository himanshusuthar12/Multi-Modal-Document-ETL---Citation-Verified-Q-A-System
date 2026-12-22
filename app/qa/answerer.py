"""Answer orchestration: retrieval -> LLM (or extractive fallback) -> verification.

Guarantees:
  * Refusal when relevance is below threshold or evidence is too thin.
  * Every answer passes the citation verifier; unverifiable LLM output triggers
    ONE repair round, then an explicit refusal (never a hallucinated answer).
  * Token usage / latency recorded per query for cost awareness.
"""
from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from .. import config, db
from ..retrieval import retriever
from ..retrieval.retriever import Evidence
from . import prompts, verifier
from .llm import LLMClient, LLMUnavailable, RateLimited

REFUSAL_TEXT = (
    "I cannot answer this question based on the uploaded documents. "
    "The retrieved passages do not contain enough information to support a "
    "grounded answer."
)

# Question words and meta-verbs that carry no evidence signal.
STOPWORDS = {
    "what", "which", "who", "whom", "when", "where", "why", "how", "much",
    "many", "were", "was", "are", "is", "been", "being", "the", "and", "for",
    "with", "this", "that", "these", "those", "does", "did", "do", "can",
    "could", "would", "should", "will", "shall", "may", "might", "tell",
    "explain", "describe", "disclosed", "described", "reported", "mentioned",
    "stated", "across", "between", "during", "about", "from", "have", "has",
    "had", "its", "our", "their", "than", "then", "there", "into", "please",
    "give", "show", "list", "compare", "comparison", "versus", "based",
    "please", "among", "both", "each", "every", "any", "some", "over",
    "under", "more", "most", "least", "after", "before", "while", "also",
    "required", "require", "need", "needs", "wanted", "regarding",
}
# Cheap domain synonyms so paraphrased questions hit the corpus vocabulary.
SYNONYMS = {
    "spending": "expense", "spent": "expense", "expenditures": "expense",
    "expenditure": "expense", "sales": "revenue", "earnings": "income",
    "profit": "income", "profits": "income", "outlay": "expense",
}
YEAR_RE = re.compile(r"^(?:19|20)\d{2}$")


def _stem(token: str) -> str:
    """Very light stemmer so 'risks' matches 'risk', 'costs' matches 'cost'."""
    if len(token) > 3 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def content_terms(question: str) -> set[str]:
    """Distinctive, non-stopword terms of the question (stemmed, synonyms applied)."""
    terms: set[str] = set()
    for raw in re.findall(r"[A-Za-z][A-Za-z'&]*|\d[\d,.]*", question):
        t = raw.lower().strip("'")
        if not t or t in STOPWORDS or YEAR_RE.match(t):
            continue
        t = SYNONYMS.get(t, t)
        if len(t) < 3 and not t.isdigit():
            continue
        terms.add(_stem(t))
    return terms


def term_coverage(question: str, evidence: list[Evidence]) -> float:
    """Fraction of the question's distinctive terms present in the evidence.

    Returns 1.0 when the question has no distinctive terms (nothing to check).
    """
    terms = content_terms(question)
    if not terms:
        return 1.0
    hay = " ".join(e.text.lower() for e in evidence)
    hay_tokens = {_stem(t) for t in re.findall(r"[a-z]+|\d[\d,.]*", hay)}
    # also allow substring matches for short tokens (e.g. 'eps' in 'eps.')
    matched = 0
    for t in terms:
        if t in hay_tokens or (len(t) >= 4 and t in hay):
            matched += 1
    return matched / len(terms)


def missing_years(question: str, doc_ids: list[str] | None) -> set[int]:
    """Years asked about that NO document in scope mentions at all.

    A question about a fiscal period the corpus doesn't cover is unanswerable
    by construction ('dividends in 2019' when only 2020-2022 filings exist).
    Checked corpus-wide (not just top-k evidence) to avoid false refusals
    caused by a retrieval miss.
    """
    years = {int(y) for y in re.findall(r"\b(?:19|20)\d{2}\b", question)}
    if not years:
        return set()
    missing: set[int] = set()
    for y in years:
        sql = "SELECT 1 FROM chunks WHERE text LIKE ? LIMIT 1"
        params: list = [f"%{y}%"]
        if doc_ids:
            ph = ",".join("?" * len(doc_ids))
            sql += f" AND document_id IN ({ph})"
            params = [f"%{y}%"] + list(doc_ids)
        if not db.query(sql, params):
            missing.add(y)
    return missing


def _question_entities(question: str) -> set[str]:
    """Capitalized multi-word names in the question (excluding the sentence-initial word)."""
    words = question.split()
    proper = set(re.findall(r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})*\b", question))
    # Drop the sentence-initial opener ("What", "Compare", ...) and stopwords.
    if words:
        first = words[0]
        proper = {p for p in proper if not p.startswith(first)}
    return {p for p in proper if p.lower() not in STOPWORDS}


def _entity_documents(question: str) -> set[str] | None:
    """Documents whose pages mention the org-like names in the question.

    Used to scope table lookups when the question names specific companies.
    Returns None when the question names no known entity (no scoping).
    """
    proper = _question_entities(question)
    if not proper:
        return None
    docs: set[str] = set()
    found_any = False
    for name in proper:
        rows = db.query(
            "SELECT DISTINCT document_id FROM chunks WHERE lower(text) LIKE ?",
            (f"%{name.lower()}%",),
        )
        if rows:
            found_any = True
            docs.update(r["document_id"] for r in rows)
    return docs if found_any else set()


def structured_table_answer(
    question: str, evidence: list[Evidence]
) -> list[tuple[str, list[Evidence]]]:
    """Exact numerical lookup over parsed table rows.

    Handles quantitative questions like 'What was X's R&D expense in 2022?'
    by locating the row whose LABEL matches the question's METRIC terms
    (content terms minus the company names) and reading the value under the
    requested year column. Returns answer fragments paired with evidence.
    """
    years = [int(y) for y in re.findall(r"\b(20\d{2})\b", question)]
    q_terms = content_terms(question)
    if not q_terms:
        return []
    # Metric terms = content terms excluding the company names being asked about.
    entity_tokens: set[str] = set()
    for name in _question_entities(question):
        entity_tokens.update(
            _stem(t) for t in re.findall(r"[a-z]+", name.lower())
        )
    metric_terms = q_terms - entity_tokens
    if not metric_terms:
        metric_terms = q_terms
    scoped_docs = _entity_documents(question)

    out: list[tuple[int, str, list[Evidence]]] = []
    seen_values: set[str] = set()
    for ev in evidence:
        if ev.kind != "table":
            continue
        if scoped_docs is not None and ev.document_id not in scoped_docs:
            continue
        rows = db.loads(
            db.scalar("SELECT payload FROM chunks WHERE id=?", (ev.chunk_id,)),
            None,
        )
        if not rows or len(rows) < 2:
            continue
        header = [c.strip() for c in rows[0]]
        # map year -> column index
        year_cols: dict[int, int] = {}
        for i, cell in enumerate(header):
            m = re.search(r"\b(20\d{2})\b", cell)
            if m:
                year_cols[int(m.group(1))] = i
        if not year_cols:
            continue
        if years and not any(y in year_cols for y in years):
            # The question asks about a period this table doesn't cover —
            # never silently substitute other years (that would be a wrong
            # answer dressed up as a right one).
            continue
        target_years = [y for y in years if y in year_cols] or sorted(year_cols)
        label_col = 0
        for ri, row in enumerate(rows[1:], start=1):
            if not row:
                continue
            label = (row[label_col] or "").strip()
            if not label or len(label) < 2:
                continue
            label_l = label.lower()
            label_tokens = {_stem(t) for t in re.findall(r"[a-z]+", label_l)}
            # Tier 0: LABEL matches a metric term directly ('R&D expense').
            # Tier 1: HEADER matches a metric term ('2022 impact ($M)') AND the
            #          row label names one of the entities in the question.
            overlap = metric_terms & label_tokens
            if not overlap:
                overlap = {
                    t for t in metric_terms if len(t) >= 4 and t in label_l
                }
            if overlap:
                tier = 0
                match_count = len(overlap)
            else:
                header_l = " ".join(header).lower()
                header_hit = any(
                    t in header_l for t in metric_terms if len(t) >= 3
                )
                if header_hit and entity_tokens and any(
                    et in label_l for et in entity_tokens
                ):
                    tier = 1
                    match_count = 0
                else:
                    continue
            parts = []
            for y in target_years:
                ci = year_cols[y]
                if ci < len(row):
                    val = (row[ci] or "").strip()
                    if val and re.search(r"\d", val):
                        parts.append((y, val))
            if not parts:
                continue
            frag = f"{label}: " + ", ".join(f"{v} ({y})" for y, v in parts)
            key = frag.lower()
            if key in seen_values:
                continue
            seen_values.add(key)
            maxval = max(
                (float(v.replace(",", "")) for _y, v in parts if v.replace(",", "").replace(".", "").isdigit()),
                default=0.0,
            )
            ent_hit = next(
                (et for et in entity_tokens if et in label_l), ""
            ) if tier == 1 else ""
            out.append((tier, -match_count, len(label), -maxval, ent_hit, frag, [ev]))
    # Direct label matches win, then more specific matches, then shorter labels.
    out.sort()
    # One row per entity for entity-keyed (tier-1) tables: keep the largest
    # impact figure rather than every row of the same company.
    result: list[tuple[str, list[Evidence]]] = []
    seen_entities: set[str] = set()
    for _t, _m, _l, _v, ent_hit, frag, evs in out:
        if ent_hit:
            if ent_hit in seen_entities:
                continue
            seen_entities.add(ent_hit)
        result.append((frag, evs))
    return result


COMPARE_WORDS = (
    "more", "less", "difference", "compare", "versus", "vs", "higher",
    "lower", "how much", "by how much", "exceed",
)


def structured_difference(
    question: str, found: list[tuple[str, list[Evidence]]], evidence: list[Evidence]
) -> tuple[str, list[Evidence]] | None:
    """When the question asks to compare, compute the difference between the
    same metric found in two different documents (341.7 - 203.8 = 137.9)."""
    if not any(w in question.lower() for w in COMPARE_WORDS):
        return None
    # group structured results by label + year
    parsed: dict[str, list[tuple[float, str, Evidence]]] = {}
    for frag, evs in found:
        m = re.match(r"^(.*?):\s*(.+)$", frag)
        if not m:
            continue
        label, rest = m.group(1), m.group(2)
        for vm in re.finditer(r"([\d,]+\.?\d*)\s*\((20\d{2})\)", rest):
            try:
                val = float(vm.group(1).replace(",", ""))
            except ValueError:
                continue
            key = f"{label}|{vm.group(2)}"
            parsed.setdefault(key, []).append((val, vm.group(1), evs[0]))
    for key, items in parsed.items():
        # one value per distinct document
        by_doc: dict[str, tuple[float, str, Evidence]] = {}
        for val, raw, ev in items:
            by_doc.setdefault(ev.document_id, (val, raw, ev))
        if len(by_doc) < 2:
            continue
        (v1, r1, e1), (v2, r2, e2) = list(by_doc.values())[:2]
        label, year = key.rsplit("|", 1)
        diff = abs(v1 - v2)
        frag = (
            f"Difference in {label} ({year}): {r1} - {r2} = {diff:g}"
        )
        return frag, [e1, e2]
    return None


@dataclass
class QAResult:
    answer: str
    status: str  # 'answered' | 'refused' | 'error'
    citations: list[dict] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    latency_ms: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""
    problems: list[str] = field(default_factory=list)


async def answer_question(
    question: str,
    doc_ids: list[str] | None = None,
    llm: LLMClient | None = None,
) -> QAResult:
    start = time.monotonic()
    evidence = retriever.retrieve(question, doc_ids=doc_ids, top_k=8)

    # ---------------------------------------------------------- refusal gate
    # Coverage of the question's distinctive terms in the retrieved evidence.
    # Trap questions ("CEO's favorite color", "dividends in 2019") score near
    # zero and are refused before any generation happens.
    coverage = term_coverage(question, evidence)
    absent_years = missing_years(question, doc_ids)
    if not evidence or coverage < config.MIN_TERM_COVERAGE or absent_years:
        reasons = []
        if absent_years:
            reasons.append(f"no document covers year(s) {sorted(absent_years)}")
        if coverage < config.MIN_TERM_COVERAGE:
            reasons.append(
                f"term coverage {coverage:.2f} < {config.MIN_TERM_COVERAGE}"
            )
        if not evidence:
            reasons.append("no relevant evidence retrieved")
        result = QAResult(
            answer=REFUSAL_TEXT,
            status="refused",
            evidence=evidence,
            latency_ms=int((time.monotonic() - start) * 1000),
            problems=["; ".join(reasons)],
        )
        _persist(question, doc_ids, result)
        return result

    doc_names = _scope_names(doc_ids)

    # --------------------------------------------------------------- LLM path
    if llm is not None and llm.available:
        try:
            result = await _llm_answer(question, evidence, doc_names, llm, start)
            _persist(question, doc_ids, result)
            return result
        except (RateLimited, LLMUnavailable) as exc:
            # Fall back to extractive answering rather than failing the query.
            result = await _extractive_answer(question, evidence, start)
            result.problems.append(f"LLM unavailable ({type(exc).__name__}); used extractive mode.")
            _persist(question, doc_ids, result)
            return result

    # ------------------------------------------------- extractive fallback ---
    result = await _extractive_answer(question, evidence, start)
    _persist(question, doc_ids, result)
    return result


async def stream_answer(
    question: str,
    doc_ids: list[str] | None = None,
    llm: LLMClient | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """Yield events: {type: 'status'|'evidence'|'delta'|'final'|'error'}."""
    yield {"type": "status", "stage": "retrieving"}
    evidence = retriever.retrieve(question, doc_ids=doc_ids, top_k=8)
    yield {
        "type": "evidence",
        "items": [
            {
                **e.citation(),
                "chunk_id": e.chunk_id,
                "score": round(e.score, 3),
                "flag": e.flag,
                "preview": e.text[:220],
            }
            for e in evidence
        ],
    }
    coverage = term_coverage(question, evidence)
    absent_years = missing_years(question, doc_ids)
    if not evidence or coverage < config.MIN_TERM_COVERAGE or absent_years:
        result = QAResult(
            answer=REFUSAL_TEXT, status="refused", evidence=evidence,
            latency_ms=0,
            problems=(
                [f"no document covers year(s) {sorted(absent_years)}"]
                if absent_years else []
            ),
        )
        _persist(question, doc_ids, result)
        yield {"type": "final", "result": _serialize(result)}
        return

    doc_names = _scope_names(doc_ids)
    if llm is not None and llm.available:
        try:
            yield {"type": "status", "stage": "generating"}
            async for ev in _stream_llm(question, evidence, doc_names, llm):
                yield ev
            return
        except (RateLimited, LLMUnavailable):
            yield {
                "type": "status",
                "stage": "llm_unavailable_extractive",
            }
    async for ev in _stream_extractive(question, evidence):
        yield ev


async def _stream_llm(
    question: str,
    evidence: list[Evidence],
    doc_names: list[str],
    llm: LLMClient,
) -> AsyncIterator[dict[str, Any]]:
    """Stream tokens from the LLM, then verify the assembled answer.

    If verification fails, one repair round runs (non-streamed); if that also
    fails, the final event carries an explicit refusal instead of the bad text.
    """
    messages = prompts.build_messages(question, evidence, doc_names)
    start = time.monotonic()
    parts: list[str] = []
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "model": ""}
    try:
        async for chunk in llm.chat_stream(messages, usage):
            parts.append(chunk)
            yield {"type": "delta", "text": chunk}
    except (RateLimited, LLMUnavailable):
        # Degrade to extractive rather than dropping the stream.
        async for ev in _stream_extractive(question, evidence):
            yield ev
        return

    raw = "".join(parts).strip()
    verdict = verifier.verify(raw, evidence)
    if not verdict.ok:
        yield {"type": "status", "stage": "repairing"}
        try:
            repair = (
                "Your previous answer failed verification:\n- "
                + "\n- ".join(verdict.problems[:5])
                + "\nRewrite it. Every claim needs a valid [C<n>] citation using "
                "ONLY the context, or start with INSUFFICIENT_EVIDENCE:"
            )
            resp = await llm.chat(
                messages
                + [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": repair},
                ],
                max_tokens=900,
                temperature=0.0,
            )
            verdict2 = verifier.verify(resp.text, evidence)
            usage["prompt_tokens"] += resp.prompt_tokens
            usage["completion_tokens"] += resp.completion_tokens
            if verdict2.ok:
                verdict = verdict2
                raw = resp.text.strip()
                yield {"type": "delta", "text": ""}  # mark replacement boundary
            else:
                result = QAResult(
                    answer=REFUSAL_TEXT,
                    status="refused",
                    evidence=evidence,
                    latency_ms=int((time.monotonic() - start) * 1000),
                    problems=verdict2.problems,
                    prompt_tokens=usage["prompt_tokens"],
                    completion_tokens=usage["completion_tokens"],
                )
                _persist(question, None, result)
                yield {"type": "final", "result": _serialize(result)}
                return
        except (RateLimited, LLMUnavailable):
            result = QAResult(
                answer=REFUSAL_TEXT,
                status="refused",
                evidence=evidence,
                latency_ms=int((time.monotonic() - start) * 1000),
                problems=verdict.problems,
            )
            _persist(question, None, result)
            yield {"type": "final", "result": _serialize(result)}
            return

    status = (
        "refused"
        if raw.upper().startswith(verifier.INSUFFICIENT_PREFIX)
        else "answered"
    )
    result = QAResult(
        answer=raw,
        status=status,
        citations=verdict.citations,
        evidence=evidence,
        latency_ms=int((time.monotonic() - start) * 1000),
        prompt_tokens=usage["prompt_tokens"],
        completion_tokens=usage["completion_tokens"],
        model=usage["model"],
    )
    _persist(question, None, result)
    yield {"type": "final", "result": _serialize(result)}


async def _llm_answer(
    question: str,
    evidence: list[Evidence],
    doc_names: list[str],
    llm: LLMClient,
    start: float,
) -> QAResult:
    messages = prompts.build_messages(question, evidence, doc_names)
    resp = await llm.chat(messages, max_tokens=900, temperature=0.0)
    verdict = verifier.verify(resp.text, evidence)

    if not verdict.ok:
        # One repair round: show the verifier what's wrong.
        repair = (
            "Your previous answer failed verification:\n- "
            + "\n- ".join(verdict.problems[:5])
            + "\nRewrite it. Every claim needs a valid [C<n>] citation using "
            "ONLY the context, or start with INSUFFICIENT_EVIDENCE:"
        )
        try:
            resp2 = await llm.chat(
                messages + [
                    {"role": "assistant", "content": resp.text},
                    {"role": "user", "content": repair},
                ],
                max_tokens=900,
                temperature=0.0,
            )
            verdict2 = verifier.verify(resp2.text, evidence)
            if verdict2.ok:
                resp, verdict = resp2, verdict2
            elif resp2.text.strip().upper().startswith(verifier.INSUFFICIENT_PREFIX):
                resp, verdict = resp2, verdict2
            else:
                return QAResult(
                    answer=REFUSAL_TEXT,
                    status="refused",
                    citations=[],
                    evidence=evidence,
                    latency_ms=int((time.monotonic() - start) * 1000),
                    prompt_tokens=resp.prompt_tokens + resp2.prompt_tokens,
                    completion_tokens=resp.completion_tokens + resp2.completion_tokens,
                    model=resp.model,
                    problems=verdict2.problems,
                )
        except (RateLimited, LLMUnavailable):
            return QAResult(
                answer=REFUSAL_TEXT,
                status="refused",
                evidence=evidence,
                latency_ms=int((time.monotonic() - start) * 1000),
                problems=verdict.problems,
            )

    if not verdict.ok:
        return QAResult(
            answer=REFUSAL_TEXT,
            status="refused",
            evidence=evidence,
            latency_ms=int((time.monotonic() - start) * 1000),
            problems=verdict.problems,
        )

    status = "refused" if verdict.text.upper().startswith(
        verifier.INSUFFICIENT_PREFIX
    ) else "answered"
    return QAResult(
        answer=verdict.text,
        status=status,
        citations=verdict.citations,
        evidence=evidence,
        latency_ms=int((time.monotonic() - start) * 1000),
        prompt_tokens=resp.prompt_tokens,
        completion_tokens=resp.completion_tokens,
        model=resp.model,
    )


async def _extractive_answer(
    question: str, evidence: list[Evidence], start: float
) -> QAResult:
    """Deterministic grounded answerer (no LLM needed).

    Scores every sentence of the retrieved evidence against the question's
    content terms and numbers, quotes the best sentences (each carrying its
    own citation), and refuses when nothing scores well enough.
    """
    await asyncio.sleep(0)  # keep it genuinely async-shaped
    q_terms = content_terms(question)
    q_nums = set(re.findall(r"\d[\d,]*\.?\d*", question))

    # ---- exact numerical table lookup (quantitative questions) ------------
    structured = structured_table_answer(question, evidence)
    parts: list[str] = []
    citations: list[dict] = []
    seen_chunks: set[int] = set()

    def _cite(ev: Evidence) -> int:
        idx = evidence.index(ev) + 1
        if ev.chunk_id not in seen_chunks:
            seen_chunks.add(ev.chunk_id)
            citations.append(
                {**ev.citation(), "chunk_id": ev.chunk_id, "context_index": idx}
            )
        return idx

    for frag, evs in structured[:3]:
        idx = _cite(evs[0])
        parts.append(f"{frag}. [C{idx}]")
        # a difference computed across two documents cites both
        if len(evs) > 1:
            for extra in evs[1:]:
                parts[-1] += f" [C{_cite(extra)}]"

    # cross-document difference ("...by how much?")
    diff = structured_difference(question, structured, evidence)
    if diff is not None:
        frag, evs = diff
        cited = " ".join(f"[C{_cite(e)}]" for e in evs)
        parts.append(f"{frag}. {cited}")

    # ---- sentence extraction (narrative questions / extra context) --------

    candidates: list[tuple[float, Evidence, str]] = []
    for ev in evidence:
        sentences = re.split(r"(?<=[.!?;])\s+|\n+", ev.text)
        for s in sentences:
            s = s.strip()
            if len(s) < 15:
                continue
            terms = {_stem(t) for t in re.findall(r"[a-z]+", s.lower())}
            overlap = len(q_terms & terms)
            if overlap == 0:
                continue
            nums = set(re.findall(r"\d[\d,]*\.?\d*", s))
            # numbers that are NOT just the years already in the question
            new_nums = {n for n in nums if n not in q_nums}
            has_new_num = bool(new_nums)
            year_hit = any(n in nums for n in q_nums)
            score = overlap * 2.0
            if has_new_num:
                score += 1.5
            if year_hit:
                score += 0.5
            # tables serialize as "label | v1 | v2" — favor dense numeric rows
            if has_new_num and s.count("|") >= 2:
                score += 1.0
            if score >= 3.0:
                candidates.append((score, ev, s))

    if not candidates and not parts:
        return QAResult(
            answer=REFUSAL_TEXT,
            status="refused",
            evidence=evidence,
            latency_ms=int((time.monotonic() - start) * 1000),
            problems=["Extractive mode: no evidence sentence matched the question."],
        )

    # Best sentence per document first (spreads citations for comparisons),
    # then fill up to 3 with globally-best remaining sentences.
    candidates.sort(key=lambda x: -x[0])
    picked: list[tuple[float, Evidence, str]] = []
    seen_docs: set[str] = set()
    for cand in candidates:
        if cand[1].document_id not in seen_docs:
            picked.append(cand)
            seen_docs.add(cand[1].document_id)
        if len(picked) >= 2:
            break
    for cand in candidates:
        if len(picked) >= 3:
            break
        if cand not in picked:
            picked.append(cand)
    picked.sort(key=lambda x: -x[0])

    for score, ev, sentence in picked[: max(0, 3 - len(structured))]:
        ctx_index = evidence.index(ev) + 1
        # one citation per sentence keeps the verifier's sentence check happy
        parts.append(f"{sentence.rstrip('.')} . [C{ctx_index}]".replace(" . ", ". "))
        if ev.chunk_id not in seen_chunks:
            seen_chunks.add(ev.chunk_id)
            citations.append(
                {**ev.citation(), "chunk_id": ev.chunk_id, "context_index": ctx_index}
            )

    answer = " ".join(parts)
    verdict = verifier.verify(answer, evidence)
    if not verdict.ok:
        return QAResult(
            answer=REFUSAL_TEXT,
            status="refused",
            evidence=evidence,
            latency_ms=int((time.monotonic() - start) * 1000),
            problems=verdict.problems,
        )
    return QAResult(
        answer=verdict.text,
        status="answered",
        citations=verdict.citations,
        evidence=evidence,
        latency_ms=int((time.monotonic() - start) * 1000),
        model="extractive-fallback",
    )


async def _stream_extractive(
    question: str, evidence: list[Evidence]
) -> AsyncIterator[dict[str, Any]]:
    start = time.monotonic()
    result = await _extractive_answer(question, evidence, start)
    # Simulate token streaming for the frontend.
    words = result.answer.split(" ")
    for i in range(0, len(words), 4):
        yield {"type": "delta", "text": " ".join(words[i : i + 4]) + " "}
        await asyncio.sleep(0.01)
    yield {"type": "final", "result": _serialize(result)}


def _scope_names(doc_ids: list[str] | None) -> list[str]:
    if not doc_ids:
        rows = db.query("SELECT filename FROM documents WHERE status IN ('completed','partial')")
        return [r["filename"] for r in rows]
    placeholders = ",".join("?" * len(doc_ids))
    rows = db.query(
        f"SELECT filename FROM documents WHERE id IN ({placeholders})", doc_ids
    )
    return [r["filename"] for r in rows]


def _serialize(result: QAResult) -> dict[str, Any]:
    return {
        "answer": result.answer,
        "status": result.status,
        "citations": result.citations,
        "problems": result.problems,
        "latency_ms": result.latency_ms,
        "model": result.model,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "evidence": [
            {
                **e.citation(),
                "chunk_id": e.chunk_id,
                "score": round(e.score, 3),
                "flag": e.flag,
            }
            for e in result.evidence
        ],
    }


def _persist(question: str, doc_ids: list[str] | None, result: QAResult) -> None:
    try:
        db.execute(
            "INSERT INTO queries (question, answer, status, citations, doc_ids, "
            "latency_ms, prompt_tokens, completion_tokens, model, created_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                question,
                result.answer[:20000],
                result.status,
                db.dumps(result.citations),
                db.dumps(doc_ids or []),
                result.latency_ms,
                result.prompt_tokens,
                result.completion_tokens,
                result.model,
                db.now(),
            ),
        )
        db.execute(
            "INSERT INTO api_events (scope, document_id, ok, latency_ms, "
            "tokens_in, tokens_out, error, created_at) VALUES "
            "('query', NULL, ?, ?, ?, ?, ?, ?)",
            (
                1 if result.status != "error" else 0,
                result.latency_ms,
                result.prompt_tokens,
                result.completion_tokens,
                None if result.status != "error" else "; ".join(result.problems)[:300],
                db.now(),
            ),
        )
    except Exception:  # noqa: BLE001 - metrics never break answers
        pass
