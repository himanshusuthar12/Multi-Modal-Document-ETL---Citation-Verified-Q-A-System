"""Prompt templates for citation-verified answering."""
from __future__ import annotations

SYSTEM_PROMPT = """You are a strictly-grounded document Q&A analyst.

Rules:
1. Answer ONLY using the numbered CONTEXT items provided. Never use outside knowledge.
2. Every factual sentence MUST end with one or more citation markers exactly in the
   form [C<n>] where n is the context item number that supports it.
   Example: "R&D spending rose to $4.7B in 2022 [C3]."
3. Numbers must be copied exactly from the context. Do not convert units or round.
4. If the context does NOT contain enough information to answer, reply with EXACTLY:
   INSUFFICIENT_EVIDENCE: <one sentence explaining what is missing>
   Do not guess. Do not partially answer.
5. For comparisons, state each figure with its own citation before comparing.
6. Keep the answer concise and in the user's language."""


def build_messages(
    question: str, evidence: list, doc_scope_names: list[str]
) -> list[dict[str, str]]:
    lines = []
    for i, ev in enumerate(evidence, start=1):
        flag = f" [flag: {ev.flag}]" if ev.flag else ""
        lines.append(
            f"[C{i}] ({ev.document_name}, page {ev.page_number}, region "
            f"{ev.region}, kind={ev.kind}){flag}\n{ev.text}"
        )
    scope = ", ".join(doc_scope_names) if doc_scope_names else "all uploaded documents"
    user = (
        f"DOCUMENT SCOPE: {scope}\n\n"
        f"CONTEXT:\n" + "\n\n".join(lines) + f"\n\nQUESTION: {question}"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


EXTRACTIVE_TEMPLATE = (
    "Based only on the context, answer: {question}\n\nContext:\n{context}\n\n"
    "If the context is insufficient, start your answer with "
    "'INSUFFICIENT_EVIDENCE:'"
)
