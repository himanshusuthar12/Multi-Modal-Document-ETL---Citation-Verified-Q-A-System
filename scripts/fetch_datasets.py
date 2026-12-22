"""Download a realistic subset of public multi-modal documents.

Sources (per assignment):
  * SEC EDGAR 10-K filings (financial reports + tables)
    https://huggingface.co/datasets/TeraflopAI/SEC-EDGAR
  * DocVQA (scanned document pages)
    https://huggingface.co/datasets/nielsr/docvqa

This script pulls N documents from the SEC-EDGAR dataset (which ships raw
HTML/文本 of 10-K filings) and renders them into multi-page PDFs with tables,
plus optionally grabs a few DocVQA pages as "scanned" PDFs.

Usage:
    python scripts/fetch_datasets.py --docs 8 --out data/samples

Falls back gracefully: if `datasets` is not installed or the network is
unavailable, it prints a message and exits non-zero so callers can use
`generate_samples.py` instead (fully offline).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def fetch_sec_edgar(count: int, out_dir: Path) -> list[Path]:
    from datasets import load_dataset  # type: ignore

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    ds = load_dataset("TeraflopAI/SEC-EDGAR", split="train", streaming=True)
    for i, row in enumerate(ds):
        if len(saved) >= count:
            break
        text = row.get("text") or row.get("content") or ""
        if len(text) < 5000:
            continue
        name = str(row.get("title") or row.get("ticker") or f"edgar_{i}")
        safe = "".join(c if c.isalnum() or c in "-_ " else "_" for c in name)[:60]
        # Render the filing text to a paginated PDF via PyMuPDF.
        pdf_path = out_dir / f"{safe}.pdf"
        try:
            render_text_to_pdf(text, pdf_path)
            saved.append(pdf_path)
            print(f"  saved {pdf_path.name}")
        except Exception as exc:  # noqa: BLE001
            print(f"  skip {name}: {exc}")
    return saved


def render_text_to_pdf(text: str, path: Path, chars_per_page: int = 2600) -> None:
    import fitz

    doc = fitz.open()
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    buffer: list[str] = []
    size = 0
    pages: list[str] = []
    for p in paragraphs:
        buffer.append(p)
        size += len(p)
        if size >= chars_per_page:
            pages.append("\n".join(buffer))
            buffer, size = [], 0
    if buffer:
        pages.append("\n".join(buffer))

    for page_text in pages:
        page = doc.new_page(width=612, height=792)
        rect = fitz.Rect(54, 54, 558, 738)
        # fitz.insert_textbox returns leftover height; shrink font until it fits
        fontsize = 9
        while fontsize >= 5:
            rc = page.insert_textbox(
                rect, page_text, fontsize=fontsize, fontname="helv", align=0
            )
            if rc >= 0:
                break
            # clear and retry (insert_textbox already wrote partial text)
            page.clean_contents()
            fontsize -= 0.5
    doc.save(path)
    doc.close()


def fetch_docvqa(count: int, out_dir: Path) -> list[Path]:
    """Render DocVQA pages (images of scanned docs) as single-page PDFs."""
    from datasets import load_dataset  # type: ignore
    import fitz
    from PIL import Image
    import io

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    ds = load_dataset("nielsr/docvqa", split="train", streaming=True)
    for i, row in enumerate(ds):
        if len(saved) >= count:
            break
        try:
            image = row["image"]
            buf = io.BytesIO()
            image.convert("RGB").save(buf, format="PNG")
            png = buf.getvalue()
        except Exception as exc:  # noqa: BLE001
            print(f"  skip docvqa row {i}: {exc}")
            continue
        path = out_dir / f"docvqa_scan_{i}.pdf"
        doc = fitz.open()
        page = doc.new_page(width=612, height=792)
        rect = page.rect
        # scale image to fit page
        import fitz as _fitz

        img_rect = _fitz.Rect(20, 20, rect.width - 20, rect.height - 20)
        page.insert_image(img_rect, stream=png)
        doc.save(path)
        doc.close()
        saved.append(path)
        print(f"  saved {path.name}")
    return saved


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--docs", type=int, default=8, help="number of 10-K docs")
    ap.add_argument("--scans", type=int, default=2, help="number of DocVQA scans")
    ap.add_argument("--out", type=str, default="data/samples")
    args = ap.parse_args()

    out_dir = ROOT / args.out
    total = 0
    try:
        print("Fetching SEC EDGAR 10-K filings…")
        total += len(fetch_sec_edgar(args.docs, out_dir))
    except ImportError:
        print("!! `datasets` package not installed: pip install datasets")
    except Exception as exc:  # noqa: BLE001
        print(f"!! SEC EDGAR fetch failed: {exc}")

    try:
        print("Fetching DocVQA scanned pages…")
        total += len(fetch_docvqa(args.scans, out_dir))
    except ImportError:
        print("!! `datasets` package not installed: pip install datasets")
    except Exception as exc:  # noqa: BLE001
        print(f"!! DocVQA fetch failed: {exc}")

    if total == 0:
        print(
            "\nNo datasets downloaded. Run instead:\n"
            "  python scripts/generate_samples.py\n"
            "to create offline synthetic multi-page PDFs (tables, charts, scans)."
        )
        return 1
    print(f"\nDone: {total} documents in {out_dir}")
    print(f"Upload them via the web UI, or seed with: python scripts/seed.py {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
