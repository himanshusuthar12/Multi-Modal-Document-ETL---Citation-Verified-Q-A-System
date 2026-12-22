"""Automated evaluation runner for the citation-verified Q&A system.

Runs every case in evaluation/questions.json against the live answer pipeline
(directly, no HTTP server required) and prints a pass/fail table with reasons.

Checks implemented per case:
  * status:            'answered' must be returned (or 'refused' for traps)
  * must_contain_any:  at least one expected string appears in the answer
  * must_contain_all:  every expected string appears
  * must_not_contain:  forbidden strings (hallucination / guess detection)
  * must_cite:         answer carries at least one verified citation
  * min_distinct_documents: citations span >= N distinct documents
  * cite_kinds_any:    a citation of the given kind (table/prose/figure) exists

Usage:
    python evaluation/run_evaluation.py            # after seeding samples
    python evaluation/run_evaluation.py --json out.json
    python evaluation/run_evaluation.py --filter trap
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Windows console (cp1252) cannot print ✓/✗ — force UTF-8.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

from app import db  # noqa: E402
from app.qa import answerer  # noqa: E402
from app.qa.llm import llm  # noqa: E402


def _contains_any(text: str, needles: list[str]) -> bool:
    low = text.lower()
    return any(n.lower() in low for n in needles)


def _contains_all(text: str, needles: list[str]) -> bool:
    low = text.lower()
    return all(n.lower() in low for n in needles)


async def run_case(case: dict) -> dict:
    expect = case["expect"]
    start = time.monotonic()
    result = await answerer.answer_question(case["question"], llm=llm)
    elapsed_ms = int((time.monotonic() - start) * 1000)
    answer = result.answer
    checks: list[tuple[str, bool, str]] = []

    # ---- status -----------------------------------------------------------
    want = expect.get("status", "answered")
    checks.append(("status", result.status == want,
                   f"expected '{want}', got '{result.status}'"))

    # ---- content ----------------------------------------------------------
    if "must_contain_any" in expect:
        ok = _contains_any(answer, expect["must_contain_any"])
        checks.append(("must_contain_any", ok,
                       f"none of {expect['must_contain_any']} found"))
    if "must_contain_all" in expect:
        ok = _contains_all(answer, expect["must_contain_all"])
        missing = [n for n in expect["must_contain_all"]
                   if n.lower() not in answer.lower()]
        checks.append(("must_contain_all", ok, f"missing {missing}"))
    if "must_not_contain_any" in expect:
        ok = not _contains_any(answer, expect["must_not_contain_any"])
        checks.append(("must_not_contain_any", ok,
                       f"forbidden text present: {expect['must_not_contain_any']}"))

    # ---- citations --------------------------------------------------------
    citations = result.citations or []
    if expect.get("must_cite"):
        if want == "answered":
            checks.append(("must_cite", len(citations) > 0,
                           "answer has no citations"))
        else:
            checks.append(("must_cite", True, "n/a (refusal expected)"))
    if expect.get("min_distinct_documents"):
        docs = {c["document_id"] for c in citations}
        need = expect["min_distinct_documents"]
        checks.append(("min_distinct_documents", len(docs) >= need,
                       f"need >= {need} distinct docs, got {len(docs)}"))
    if expect.get("cite_kinds_any") and want == "answered":
        kinds = {c.get("kind") for c in citations}
        needed = set(expect["cite_kinds_any"])
        checks.append(("cite_kinds_any", bool(kinds & needed),
                       f"need one of {needed}, got {kinds}"))

    passed = all(ok for _, ok, _ in checks)
    return {
        "id": case["id"],
        "type": case["type"],
        "question": case["question"],
        "passed": passed,
        "status": result.status,
        "latency_ms": elapsed_ms,
        "model": result.model,
        "answer": answer,
        "citations": [
            {"document": c.get("document"), "page": c.get("page"),
             "region": c.get("region")}
            for c in citations
        ],
        "checks": [{"name": n, "ok": ok, "detail": d} for n, ok, d in checks],
        "problems": result.problems,
    }


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--filter", default=None, help="substring filter on case id")
    ap.add_argument("--json", dest="json_out", default=None,
                    help="write full results JSON to this path")
    args = ap.parse_args()

    suite = json.loads(
        (ROOT / "evaluation" / "questions.json").read_text(encoding="utf-8")
    )
    cases = suite["cases"]
    if args.filter:
        cases = [c for c in cases if args.filter in c["id"]]

    db.init_db()
    n_docs = db.scalar("SELECT COUNT(*) FROM documents") or 0
    print(f"Documents in corpus: {n_docs}")
    if n_docs == 0:
        print("Corpus is empty. Run:\n"
              "  python scripts/generate_samples.py\n"
              "  python scripts/seed.py\n"
              "first.")
        return 2

    results = []
    print(f"\nRunning {len(cases)} evaluation cases…\n")
    header = f"{'ID':<24} {'TYPE':<16} {'STATUS':<10} {'MS':>6}  RESULT"
    print(header)
    print("-" * len(header))
    for case in cases:
        r = await run_case(case)
        results.append(r)
        mark = "PASS" if r["passed"] else "FAIL"
        print(f"{r['id']:<24} {r['type']:<16} {r['status']:<10} "
              f"{r['latency_ms']:>6}  {mark}")
        if not r["passed"]:
            for c in r["checks"]:
                if not c["ok"]:
                    print(f"    ✗ {c['name']}: {c['detail']}")
            if r["problems"]:
                print(f"    problems: {r['problems'][:3]}")

    passed = sum(1 for r in results if r["passed"])
    total = len(results)
    print("\n" + "=" * len(header))
    print(f"RESULT: {passed}/{total} passed "
          f"({100 * passed / total:.0f}%)")

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"Full results written to {args.json_out}")

    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
