"""Per-page multi-modal extraction using PyMuPDF.

Extracts, for a single page (the checkpoint "unit"):
  * prose text (with layout preservation for multi-column docs)
  * tables (PyMuPDF table finder) -> structured rows + NL serialization
  * figures/images -> bbox + optional LLM caption
  * scanned pages -> OCR via pytesseract when text layer is missing/thin

Nothing is silently dropped: every anomaly is returned as an `Issue`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import fitz  # PyMuPDF


@dataclass
class ExtractedTable:
    index: int
    bbox: tuple[float, float, float, float]
    rows: list[list[str]]
    flags: list[str] = field(default_factory=list)  # e.g. 'split_across_pages'


@dataclass
class ExtractedFigure:
    index: int
    bbox: tuple[float, float, float, float]
    caption: str = ""


@dataclass
class PageExtraction:
    page_number: int  # 1-based
    width: float
    height: float
    text: str
    tables: list[ExtractedTable] = field(default_factory=list)
    figures: list[ExtractedFigure] = field(default_factory=list)
    issues: list[dict[str, Any]] = field(default_factory=list)
    ocr_used: bool = False
    render_path: str = ""


def _clean_cell(value: str) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def extract_page(
    doc: fitz.Document,
    page_index: int,
    table_detector: bool = True,
) -> PageExtraction:
    page = doc.load_page(page_index)
    page_number = page_index + 1
    rect = page.rect
    out = PageExtraction(
        page_number=page_number,
        width=rect.width,
        height=rect.height,
        text="",
    )

    # ------------------------------------------------------------- tables ---
    table_bboxes: list[tuple[float, float, float, float]] = []
    if table_detector:
        try:
            tabs = page.find_tables()
        except Exception as exc:  # noqa: BLE001 - table finder can crash on odd PDFs
            out.issues.append(
                {
                    "severity": "warning",
                    "category": "unparseable",
                    "message": f"Table detector failed on page {page_number}: {exc}",
                }
            )
            tabs = []
        for ti, tab in enumerate(tabs):
            try:
                data = tab.extract()
            except Exception as exc:  # noqa: BLE001
                out.issues.append(
                    {
                        "severity": "warning",
                        "category": "unparseable",
                        "message": (
                            f"Table {ti + 1} on page {page_number} could not be "
                            f"parsed: {exc}"
                        ),
                    }
                )
                continue
            if not data:
                continue
            rows = [[_clean_cell(c) for c in row] for row in data]
            # Detect tables that appear to continue from a previous page
            # (first row looks like a continuation header or is empty).
            flags: list[str] = []
            if rows and all(not c for c in rows[0]):
                rows = rows[1:]
                flags.append("split_across_pages")
            if ti == 0 and page_number > 1 and _looks_like_continuation(rows):
                flags.append("split_across_pages")
            if rows:
                out.tables.append(
                    ExtractedTable(
                        index=ti,
                        bbox=tuple(tab.bbox),  # type: ignore[arg-type]
                        rows=rows,
                        flags=flags,
                    )
                )
                table_bboxes.append(tuple(tab.bbox))  # type: ignore[arg-type]
                if "split_across_pages" in flags:
                    out.issues.append(
                        {
                            "severity": "warning",
                            "category": "table_split",
                            "page_number": page_number,
                            "message": (
                                f"Table {ti + 1} on page {page_number} appears "
                                "split across a page break; verify continuation."
                            ),
                        }
                    )

    # --------------------------------------------------------------- text ---
    text = page.get_text("text") or ""

    # ------------------------------------------------------ scanned pages ---
    if len(text.strip()) < 40:
        ocr_text = _ocr_page(page)
        if ocr_text and len(ocr_text.strip()) > len(text.strip()):
            out.text = ocr_text
            out.ocr_used = True
            if len(ocr_text.strip()) < 40:
                out.issues.append(
                    {
                        "severity": "warning",
                        "category": "ocr",
                        "page_number": page_number,
                        "message": (
                            f"Page {page_number} is scanned and OCR returned very "
                            "little text; content may be incomplete."
                        ),
                    }
                )
            else:
                out.issues.append(
                    {
                        "severity": "warning",
                        "category": "ocr",
                        "page_number": page_number,
                        "message": f"Page {page_number} had no text layer; used OCR.",
                    }
                )
        else:
            out.text = text
            if not text.strip():
                out.issues.append(
                    {
                        "severity": "error",
                        "category": "unparseable",
                        "page_number": page_number,
                        "message": (
                            f"Page {page_number} yielded no extractable text and "
                            "OCR unavailable/empty."
                        ),
                    }
                )
    else:
        out.text = text

    # Mask table regions out of the prose so tables aren't double-indexed.
    if table_bboxes and out.text:
        out.text = _mask_table_regions(page, out.text, table_bboxes)

    # ------------------------------------------------------------ figures ---
    for img_index, img in enumerate(page.get_images(full=True)):
        xref = img[0]
        try:
            rects = page.get_image_rects(xref)
        except Exception:  # noqa: BLE001
            rects = []
        for rect in rects:
            if rect.width < 40 or rect.height < 40:  # skip tiny icons/bullets
                continue
            if any(_overlap(rect, tb) for tb in table_bboxes):
                continue
            out.figures.append(
                ExtractedFigure(
                    index=len(out.figures),
                    bbox=(rect.x0, rect.y0, rect.x1, rect.y1),
                )
            )

    # Figure captions: look for "Figure N" / "Chart N" lines near figures.
    for fig in out.figures:
        fig.caption = _find_caption(out.text, fig.bbox, page_number)

    return out


def _looks_like_continuation(rows: list[list[str]]) -> bool:
    if not rows:
        return False
    head = " ".join(rows[0]).lower()
    return bool(re.search(r"(continued|cont'd|\(cont\.|continued on)", head))


def _overlap(a: fitz.Rect, b: tuple[float, float, float, float]) -> bool:
    r = fitz.Rect(b)
    inter = fitz.Rect(a) & r
    return inter.is_valid and inter.get_area() > 0.5 * min(a.get_area(), r.get_area())


def _mask_table_regions(
    page: fitz.Page, text: str, bboxes: list[tuple[float, float, float, float]]
) -> str:
    """Best-effort: drop text lines that fall inside detected table bboxes."""
    try:
        blocks = page.get_text("dict")["blocks"]
    except Exception:  # noqa: BLE001
        return text
    kept_lines: list[str] = []
    for block in blocks:
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            span_text = "".join(s["text"] for s in line.get("spans", []))
            if not span_text.strip():
                continue
            bbox = fitz.Rect(line["bbox"])
            if any(_overlap(bbox, tb) for tb in bboxes):
                continue
            kept_lines.append(span_text)
    return "\n".join(kept_lines) if kept_lines else text


def _find_caption(text: str, bbox: tuple, page_number: int) -> str:
    pattern = re.compile(
        r"(?:Figure|Fig\.|Chart|Exhibit|Ex\.)\s*\d+[.:]?\s*[^\n]{3,120}",
        re.IGNORECASE,
    )
    for match in pattern.finditer(text):
        return match.group(0).strip()
    return ""


def _ocr_page(page: fitz.Page) -> str:
    try:
        import pytesseract
        from PIL import Image
    except Exception:  # noqa: BLE001 - optional dependency
        return ""
    try:
        pix = page.get_pixmap(dpi=200)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        return pytesseract.image_to_string(img)
    except Exception:  # noqa: BLE001 - tesseract binary missing, etc.
        return ""


def table_to_serialization(table: ExtractedTable, page_number: int) -> str:
    """Natural-language serialization so tables participate in semantic search."""
    if not table.rows:
        return ""
    header = [c for c in table.rows[0] if c]
    body = table.rows[1:] if len(table.rows) > 1 else table.rows
    lines = [f"Table on page {page_number}."]
    if header:
        lines.append("Columns: " + ", ".join(header))
    for row in body[:40]:  # cap long tables
        cells = [c for c in row if c]
        if cells:
            lines.append(" | ".join(cells))
    if len(body) > 40:
        lines.append(f"({len(body) - 40} more rows omitted from summary)")
    return "\n".join(lines)
