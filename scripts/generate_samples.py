"""Generate offline sample documents (no network required).

Creates 6 multi-page PDFs that exercise every ingestion path:
  * multi-column prose pages
  * dense financial tables (incl. one deliberately split across a page break)
  * simple drawn charts/figures
  * one page rendered as a raster "scan" (exercises the OCR path)

Two fictional companies' annual reports + one compliance report give the
evaluation suite deterministic numbers for quantitative and cross-document
questions, plus genuinely absent facts for "trap" questions.

Usage:  python scripts/generate_samples.py [--out data/samples]
"""
from __future__ import annotations

import argparse
import io
import math
import random
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parent.parent

# ----------------------------------------------------------------- helpers ---
def _insert_text(page, x, y, text, size=10, font="helv", color=(0, 0, 0)):
    page.insert_text((x, y), text, fontsize=size, fontname=font, color=color)


def _wrap(text, width_chars=92):
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width_chars:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return lines


def _paragraph(page, x, y, text, size=9.5, width_chars=92, leading=12.5):
    for line in _wrap(text, width_chars):
        _insert_text(page, x, y, line, size=size)
        y += leading
    return y + 6


def _draw_table(page, x, y, headers, rows, col_w=78, row_h=15, font_size=8.5):
    """Draw a ruled table; returns bottom y."""
    total_w = col_w * len(headers)
    # header background
    page.draw_rect(
        fitz.Rect(x, y, x + total_w, y + row_h),
        color=(0.2, 0.3, 0.5), fill=(0.85, 0.89, 0.95), width=0.6,
    )
    for ci, h in enumerate(headers):
        _insert_text(page, x + ci * col_w + 3, y + row_h - 4, str(h),
                     size=font_size, font="hebo")
    y += row_h
    for ri, row in enumerate(rows):
        if ri % 2 == 1:
            page.draw_rect(
                fitz.Rect(x, y, x + total_w, y + row_h),
                color=None, fill=(0.96, 0.97, 0.99), width=0,
            )
        for ci, cell in enumerate(row):
            _insert_text(page, x + ci * col_w + 3, y + row_h - 4, str(cell),
                         size=font_size)
        page.draw_line(fitz.Point(x, y + row_h),
                       fitz.Point(x + total_w, y + row_h),
                       color=(0.75, 0.78, 0.83), width=0.4)
        y += row_h
    # vertical rules
    for ci in range(len(headers) + 1):
        page.draw_line(fitz.Point(x + ci * col_w, y - row_h * (len(rows) + 1)),
                       fitz.Point(x + ci * col_w, y),
                       color=(0.75, 0.78, 0.83), width=0.4)
    page.draw_rect(fitz.Rect(x, y - row_h * (len(rows) + 1), x + total_w, y),
                   color=(0.45, 0.5, 0.6), width=0.6)
    return y + 10


def _draw_chart(page, x, y, w, h, series, title, labels):
    """Simple bar chart drawn with PDF primitives (exercises figure extraction)."""
    page.draw_rect(fitz.Rect(x, y, x + w, y + h), color=(0.6, 0.6, 0.6), width=0.7)
    _insert_text(page, x + 4, y - 5, title, size=9, font="hebo")
    max_v = max(max(s) for s in series) or 1
    n_groups = len(series[0])
    group_w = (w - 20) / n_colors_groups(n_groups) if False else (w - 20) / n_groups
    bar_w = group_w / len(series) * 0.8
    colors = [(0.25, 0.45, 0.8), (0.9, 0.55, 0.2), (0.3, 0.7, 0.45)]
    for gi in range(n_groups):
        for si, s in enumerate(series):
            v = s[gi]
            bh = (v / max_v) * (h - 34)
            bx = x + 12 + gi * group_w + si * bar_w
            page.draw_rect(
                fitz.Rect(bx, y + h - 16 - bh, bx + bar_w - 2, y + h - 16),
                color=colors[si % 3], fill=colors[si % 3], width=0.3,
            )
        _insert_text(page, x + 12 + gi * group_w, y + h - 5, labels[gi], size=7)
    return y + h + 14


def n_colors_groups(n):  # helper kept for readability of expression above
    return n


def _footer(page, text, page_no):
    _insert_text(page, 54, 770, text, size=8, color=(0.45, 0.45, 0.45))
    _insert_text(page, 500, 770, f"Page {page_no}", size=8, color=(0.45, 0.45, 0.45))


def _new_page(doc, title=None):
    page = doc.new_page(width=612, height=792)
    if title:
        _insert_text(page, 54, 52, title, size=14, font="hebo")
        page.draw_line(fitz.Point(54, 60), fitz.Point(558, 60),
                       color=(0.3, 0.4, 0.6), width=1)
    return page


# ------------------------------------------------------------- the reports ---
NORTHWIND = {
    "name": "Northwind Robotics Inc.",
    "ticker": "NWRB",
    "rnd": {2020: 210.5, 2021: 268.4, 2022: 341.7},
    "revenue": {2020: 1840.2, 2021: 2115.8, 2022: 2462.9},
    "net_income": {2020: 122.3, 2021: 154.9, 2022: 187.6},
    "employees": {2021: 8400, 2022: 9750},
    "risk": (
        "Our supply chain depends on a limited number of semiconductor "
        "suppliers located in East Asia. Disruptions at any single supplier "
        "could delay production of our autonomous mobile robots by two to "
        "three quarters. We experienced such a delay in Q3 2022 when a "
        "customs hold affected $14.2 million of inbound components."
    ),
}

HELIOSTAT = {
    "name": "Heliostat Energy Corp.",
    "ticker": "HLST",
    "rnd": {2020: 145.0, 2021: 176.2, 2022: 203.8},
    "revenue": {2020: 1320.6, 2021: 1489.4, 2022: 1611.7},
    "net_income": {2020: 61.4, 2021: 88.2, 2022: 74.9},
    "employees": {2021: 5200, 2022: 5610},
    "risk": (
        "Our logistics network relies on third-party freight carriers. "
        "Fuel price volatility and port congestion increased our distribution "
        "costs by $9.6 million in 2022. A prolonged trucker shortage could "
        "further raise costs and delay deliveries to utility-scale customers."
    ),
}


def build_annual_report(company: dict, out_path: Path) -> None:
    doc = fitz.open()
    name = company["name"]

    # --- page 1: letter to shareholders (multi-column feel) --------------
    page = _new_page(doc, f"{name} — Annual Report 2022")
    y = 78
    y = _paragraph(page, 54, y,
        f"To our shareholders: {name} delivered another year of disciplined "
        f"growth in 2022. Total revenue reached "
        f"${company['revenue'][2022]:,.1f} million, up from "
        f"${company['revenue'][2021]:,.1f} million in 2021.")
    y = _paragraph(page, 54, y,
        f"Research and development investment grew to "
        f"${company['rnd'][2022]:,.1f} million in 2022 "
        f"(2021: ${company['rnd'][2021]:,.1f} million) as we expanded our "
        f"platform roadmap. Net income for 2022 was "
        f"${company['net_income'][2022]:,.1f} million.")
    y = _paragraph(page, 54, y,
        f"We employed approximately {company['employees'][2022]:,} people "
        f"worldwide at year end, compared with "
        f"{company['employees'][2021]:,} in 2021.")
    y = _paragraph(page, 54, y, "Forward-looking statements involve known and "
        "unknown risks. See Item 1A for a discussion of risks including "
        "supply chain and cyber security risks.")
    _footer(page, name, 1)

    # --- page 2: MD&A prose with numbers ---------------------------------
    page = _new_page(doc, "Management's Discussion & Analysis")
    y = 78
    y = _paragraph(page, 54, y,
        f"Results of Operations. Revenue increased "
        f"${company['revenue'][2022] - company['revenue'][2021]:,.1f} million "
        f"or {((company['revenue'][2022] / company['revenue'][2021] - 1) * 100):.1f}% "
        f"year over year, driven by higher unit volumes and pricing.")
    y = _paragraph(page, 54, y,
        f"R&D expense of ${company['rnd'][2022]:,.1f} million represented "
        f"{(company['rnd'][2022] / company['revenue'][2022] * 100):.1f}% of "
        f"revenue in 2022, compared with "
        f"{(company['rnd'][2021] / company['revenue'][2021] * 100):.1f}% in 2021.")
    y = _paragraph(page, 54, y,
        "Gross margin improved to 41.2% in 2022 from 39.8% in 2021, reflecting "
        "automation gains offsetting input cost inflation. Operating cash flow "
        "was $312.4 million.")
    _footer(page, name, 2)

    # --- page 3: financial tables ----------------------------------------
    page = _new_page(doc, "Consolidated Statements of Operations (in millions)")
    headers = ["Line item", "2020", "2021", "2022"]
    rows = [
        ["Revenue", f"{company['revenue'][2020]:,.1f}",
         f"{company['revenue'][2021]:,.1f}", f"{company['revenue'][2022]:,.1f}"],
        ["Cost of revenue", "1,121.4", "1,273.5", "1,448.2"],
        ["Gross profit", "718.8", "842.3", "1,014.7"],
        ["R&D expense", f"{company['rnd'][2020]:,.1f}",
         f"{company['rnd'][2021]:,.1f}", f"{company['rnd'][2022]:,.1f}"],
        ["Selling, general & admin", "402.7", "448.1", "501.3"],
        ["Operating income", "113.4", "164.9", "218.6"],
        ["Net income", f"{company['net_income'][2020]:,.1f}",
         f"{company['net_income'][2021]:,.1f}", f"{company['net_income'][2022]:,.1f}"],
        ["Diluted EPS (USD)", "0.84", "1.06", "1.27"],
    ]
    y = _draw_table(page, 54, 78, headers, rows, col_w=120, row_h=16)
    _footer(page, name, 3)

    # --- page 4: continued table (deliberately split across pages) -------
    page = _new_page(doc, "Consolidated Balance Sheets (in millions) — continued")
    y = _paragraph(page, 54, 78,
        "The following table continues the financial data presented on the "
        "previous page.", size=9)
    headers2 = ["Balance sheet item", "2021", "2022"]
    rows2 = [
        ["Cash & equivalents", "842.1", "1,004.5"],
        ["Total current assets", "1,612.9", "1,884.2"],
        ["Property, plant & equipment", "964.3", "1,041.8"],
        ["Total assets", "4,218.5", "4,766.1"],
        ["Total current liabilities", "712.4", "801.9"],
        ["Long-term debt", "1,050.0", "980.0"],
        ["Total liabilities", "2,408.9", "2,559.3"],
        ["Shareholders' equity", "1,809.6", "2,206.8"],
    ]
    y = _draw_table(page, 54, y, headers2, rows2, col_w=150, row_h=16)
    _footer(page, name, 4)

    # --- page 5: chart ----------------------------------------------------
    page = _new_page(doc, "Operating Highlights")
    y = 78
    years = ["2020", "2021", "2022"]
    _draw_chart(page, 70, 90, 300, 180,
                [[company["revenue"][2020], company["revenue"][2021], company["revenue"][2022]],
                 [company["rnd"][2020], company["rnd"][2021], company["rnd"][2022]]],
                "Revenue vs R&D expense ($M)", years)
    _draw_chart(page, 70, 320, 300, 180,
                [[company["net_income"][2020], company["net_income"][2021], company["net_income"][2022]],
                 [company["net_income"][2020] * 1.4, company["net_income"][2021] * 1.4,
                  company["net_income"][2022] * 1.4]],
                "Net income vs operating cash flow ($M)", years)
    y = _paragraph(page, 400, 110,
        "Figure 1: Revenue and R&D expense grew in each of the last three "
        "fiscal years. Figure 2: Net income tracked operating cash flow, with "
        "cash conversion above 100%.", size=8.5, width_chars=30)
    _footer(page, name, 5)

    # --- page 6: risk factors (qualitative) ------------------------------
    page = _new_page(doc, "Item 1A. Risk Factors")
    y = 78
    y = _paragraph(page, 54, y, f"Supply Chain. {company['risk']}")
    y = _paragraph(page, 54, y,
        "Cyber Security. We face increasingly sophisticated cyber attacks "
        "targeting our manufacturing systems. A material breach could disrupt "
        "operations and result in regulatory penalties; we have not yet "
        "experienced a breach that materially affected our results.")
    y = _paragraph(page, 54, y,
        "Foreign exchange. Approximately 28% of revenue is denominated in "
        "euros and yen. A 10% adverse move would reduce revenue by roughly "
        "$47 million on an annualized basis.")
    y = _paragraph(page, 54, y,
        "Human capital. Competition for engineering talent remains intense; "
        "our voluntary attrition rate was 11.3% in 2022.")
    _footer(page, name, 6)

    # --- page 7: scanned appendix (rasterized -> OCR path) ---------------
    page = doc.new_page(width=612, height=792)
    appendix_text = (
        f"APPENDIX A — CERTIFICATION OF CHIEF FINANCIAL OFFICER\n\n"
        f"I, the undersigned Chief Financial Officer of {name}, certify that "
        f"the consolidated financial statements for the fiscal year ended "
        f"December 31, 2022 fairly present the financial condition of the "
        f"company in all material respects. Total assets of "
        f"${company['revenue'][2022] + 2303.2:,.1f} million and shareholders' "
        f"equity of $2,206.8 million were reviewed under our internal controls.\n\n"
        f"Signature: A. Rivera, CFO    Date: February 14, 2023"
    )
    # Render text into a temporary page pixmap, then embed it as an image so
    # the page has NO text layer (simulates a scanned document).
    tmp = fitz.open()
    tp = tmp.new_page(width=612, height=792)
    ty = 72
    for line in appendix_text.split("\n"):
        if line:
            _insert_text(tp, 54, ty, line, size=11)
            ty += 16
        else:
            ty += 8
    pix = tp.get_pixmap(dpi=150)
    page.insert_image(fitz.Rect(0, 0, 612, 792), stream=pix.tobytes("png"))
    tmp.close()
    _footer(page, name, 7)

    doc.save(out_path)
    doc.close()


def build_compliance_report(out_path: Path) -> None:
    """A third document: vendor compliance report (for cross-document queries)."""
    doc = fitz.open()
    page = _new_page(doc, "Global Logistics Compliance Review 2022")
    y = 78
    y = _paragraph(page, 54, y,
        "This report reviews logistics and supplier compliance across the "
        "Northwind Robotics and Heliostat Energy vendor networks. Suppliers "
        "were assessed on delivery reliability, documentation accuracy, and "
        "regulatory adherence.")
    y = _paragraph(page, 54, y,
        "Key findings: Northwind Robotics incurred $14.2 million in delayed "
        "component costs due to a customs hold in Q3 2022. Heliostat Energy "
        "reported $9.6 million of incremental distribution costs from fuel "
        "volatility and port congestion.")
    headers = ["Vendor", "On-time delivery", "Audit score", "Flagged incidents"]
    rows = [
        ["Northwind Robotics", "91.4%", "88 / 100", "2"],
        ["Heliostat Energy", "94.8%", "92 / 100", "1"],
        ["Meridian Freight", "87.2%", "79 / 100", "5"],
        ["Atlas Components", "96.1%", "95 / 100", "0"],
    ]
    y = _draw_table(page, 54, y, headers, rows, col_w=120, row_h=16)
    y = _paragraph(page, 54, y + 6,
        "Remediation: Meridian Freight must submit a corrective action plan by "
        "March 31, 2023 covering its five flagged incidents, including two "
        "damaged pallet shipments and three late customs filings.")
    y = _paragraph(page, 54, y,
        "Data privacy: no personal data breaches were reported by any vendor "
        "during the review period.")
    _footer(page, "Compliance Review", 1)

    page = _new_page(doc, "Appendix — Cost impact detail")
    headers = ["Company", "Category", "2021 impact ($M)", "2022 impact ($M)"]
    rows = [
        ["Northwind Robotics", "Customs / duties", "3.1", "14.2"],
        ["Northwind Robotics", "Expedite freight", "5.8", "7.4"],
        ["Heliostat Energy", "Fuel surcharge", "6.2", "9.6"],
        ["Heliostat Energy", "Port demurrage", "1.9", "4.1"],
    ]
    y = _draw_table(page, 54, 78, headers, rows, col_w=130, row_h=16)
    _footer(page, "Compliance Review", 2)
    doc.save(out_path)
    doc.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "samples"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    random.seed(42)
    files = []
    for company in (NORTHWIND, HELIOSTAT):
        path = out / f"{company['ticker']}_annual_report_2022.pdf"
        build_annual_report(company, path)
        files.append(path)
        print(f"  generated {path.name}")
    path = out / "vendor_compliance_review_2022.pdf"
    build_compliance_report(path)
    files.append(path)
    print(f"  generated {path.name}")

    print(f"\n{len(files)} sample documents written to {out}")
    print("Upload them in the web UI, or run: python scripts/seed.py", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
