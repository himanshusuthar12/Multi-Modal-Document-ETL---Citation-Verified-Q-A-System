"""Citation verification.

Every claim in a model answer must be traceable to a context item that was
actually provided (and itself traceable to document/page/region).

Verification steps:
  1. Parse [C<n>] markers; drop/repair markers pointing outside the context.
  2. For each numeric token in the answer, require that at least one cited
     context item contains that number (exact or unit-scaled, e.g. 4.7 vs 4,700).
  3. If a claim has no valid citation -> it is unsupported; the whole answer is
     rejected and the system refuses rather than shipping a hallucination.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..retrieval.retriever import Evidence

CITE_RE = re.compile(r"\[(?:C|c)(\d+)\]")
INSUFFICIENT_PREFIX = "INSUFFICIENT_EVIDENCE"
NUMBER_RE = re.compile(r"\d[\d,]*\.?\d*")


@dataclass
class VerifiedAnswer:
    ok: bool
    text: str
    citations: list[dict] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


def _normalize_num(s: str) -> float | None:
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def _numbers_match(answer_num: float, source_text: str) -> bool:
    src: list[float] = []
    for m in NUMBER_RE.findall(source_text):
        val = _normalize_num(m)
        if val is not None and val != 0:
            src.append(val)
    for s in src:
        if abs(s - answer_num) <= max(abs(s) * 1e-6, 1e-9):
            return True
        # unit scaling: 4.7 vs 4,700,000 thousand forms
        if answer_num != 0 and abs(s / answer_num - round(s / answer_num)) < 1e-9:
            ratio = s / answer_num
            if ratio in (1000, 1_000, 10_000, 100, 10, 0.001, 0.000001, 0.1):
                return True
    # Derived figures: allow exact arithmetic combinations of cited numbers
    # (e.g. a cross-document difference 341.7 - 203.8 = 137.9). Years are
    # excluded from the pair pool so '2022 - 2021 = 1' can't validate junk.
    pool = [v for v in src if not (1900 < v < 2100 and float(v).is_integer())]
    tol = max(abs(answer_num) * 1e-6, 1e-6)
    for i, x in enumerate(pool):
        for y in pool:
            if abs((x + y) - answer_num) <= tol or abs((x - y) - answer_num) <= tol:
                return True
        for y in pool[i + 1 :]:
            if abs((y - x) - answer_num) <= tol:
                return True
    return False


def verify(answer_text: str, evidence: list[Evidence]) -> VerifiedAnswer:
    text = answer_text.strip()

    # --- explicit refusal path -------------------------------------------
    if text.upper().startswith(INSUFFICIENT_PREFIX):
        return VerifiedAnswer(ok=True, text=text, citations=[], problems=[])

    markers = [int(m) for m in CITE_RE.findall(text)]
    valid_markers = [m for m in markers if 1 <= m <= len(evidence)]
    if not valid_markers:
        return VerifiedAnswer(
            ok=False,
            text=text,
            problems=["No valid citation markers found in the answer."],
        )

    cited_by_id: dict[int, Evidence] = {}
    for m in valid_markers:
        ev = evidence[m - 1]
        cited_by_id[ev.chunk_id] = ev
    cited = list(cited_by_id.values())
    cited_ids = sorted(cited_by_id)
    citations = [
        {
            **e.citation(),
            "chunk_id": e.chunk_id,
            "context_index": i + 1,
        }
        for i, e in enumerate(evidence)
        if e.chunk_id in cited_ids
    ]

    # --- numeric grounding -------------------------------------------------
    problems: list[str] = []
    cited_text = "\n".join(e.text for e in cited)
    # Strip citation markers before scanning numbers.
    bare = CITE_RE.sub("", text)
    for num_str in NUMBER_RE.findall(bare):
        val = _normalize_num(num_str)
        if val is None or val == 0:
            continue
        if not _numbers_match(val, cited_text):
            problems.append(f"Number '{num_str}' does not appear in any cited context.")
    if problems:
        return VerifiedAnswer(ok=False, text=text, citations=citations, problems=problems)

    # --- every sentence needs a citation -----------------------------------
    # Markers are written right after a sentence's period, so splitting on
    # sentence boundaries can strand "[C<n>]" at the start of the NEXT
    # fragment. Attach such markers back to the preceding sentence.
    fragments = re.split(r"(?<=[.!?])\s+", text)
    cited = [False] * len(fragments)
    last_cited_boundary = -1  # fragments after this index are covered by a marker
    for i, frag in enumerate(fragments):
        m = re.match(r"^((?:\[C\d+\]\s*)+)", frag)
        if m:
            # cover every fragment since the previous marker (a single quoted
            # sentence may itself contain periods/abbreviations)
            for j in range(last_cited_boundary + 1, i + 1):
                cited[j] = True
            last_cited_boundary = i
            fragments[i] = frag[m.end():]
    problems: list[str] = []
    for frag, is_cited in zip(fragments, cited):
        raw = frag.strip()
        if not raw or len(raw.split()) < 4:
            continue  # headings / short lead-ins without claims are fine
        if is_cited:
            continue
        # any number => must cite; otherwise any real claim => must cite
        problems.append(
            f"Uncited claim: {raw[:120]}"
        )
    if problems:
        return VerifiedAnswer(ok=False, text=text, citations=citations, problems=problems)

    return VerifiedAnswer(ok=True, text=text, citations=citations, problems=[])
