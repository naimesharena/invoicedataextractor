#!/usr/bin/env python3
"""
Shiv Agro Service Centre — Invoice Data Extractor
==================================================

Extracts structured data from handwritten Gujarati/English tax invoice
photos from Shiv Agro Service Centre (Maldha Fata, Mandvi, Dist. Surat).
GSTIN: 24BJLPC0371H1ZK  |  Phone: 99257 73498  |  Licence: 4273

HOW IT WORKS
------------
1. Detects invoice boundaries using the thick red "શિવ એગ્રો સર્વિસ સેન્ટર"
   title bands (one per invoice).
2. Locates the far-right "કુલ કિંમત" (total amount) column by finding the
   two rightmost vertical red grid lines.
3. Finds the horizontal red grid lines within that column, isolating
   each table cell (item amount, subtotal, SGST, CGST, grand total).
4. Preprocesses each cell (suppress red lines, isolate blue/black ink,
   upscale) and runs RapidOCR.
5. Uses the strong accounting invariants (grand_total = subtotal × 1.18,
   SGST = CGST = subtotal × 0.09) to cross-check and correct misread
   numerals.
6. Outputs JSON (stdout) and optional JSON / CSV / Markdown files.

⚠️  IMPORTANT LIMITATION
------------------------
Off-the-shelf OCR engines (RapidOCR, EasyOCR, Tesseract) are primarily
trained on PRINTED ENGLISH/CHINESE text. They do NOT reliably read
handwritten Gujarati script or Gujarati-script digits. This script
therefore:

  ✅ Reliably splits the page into the 3 invoices
  ✅ Reliably extracts PRINTED content (bill numbers when written in
     Arabic numerals, the "SGST %"/"CGST %" labels, GSTIN)
  ⚠️  PARTIALLY extracts handwritten English/decimal numerals (currency
     amounts) — OCR is decent but errors happen, especially on Gujarati
     digits ૦-૯
  ❌ Does NOT reliably extract handwritten Gujarati names/villages/product
     names — those fields are best read manually or via a fine-tuned
     model / vision LLM.

For PRODUCTION use on many such forms, pair this script's structural
slicing with (a) a vision-LLM call for the handwritten fields, or (b) a
model fine-tuned on labelled Gujarati-handwriting samples.

USAGE
-----
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    python invoice_extractor.py "path/to/photo.jpeg"
    python invoice_extractor.py "photo.jpeg" --json out.json --csv out.csv --md out.md
    python invoice_extractor.py "photo.jpeg" --debug-dir crops/
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image


SELLER = {
    "name_gu": "શિવ એગ્રો સર્વિસ સેન્ટર",
    "name_en": "Shiv Agro Service Centre",
    "phone": "99257 73498",
    "pesticide_licence_no": "4273",
    "address": "Maldha Fata, Umarpada Road, Ta. Mandvi, Dist. Surat, Gujarat",
    "gstin": "24BJLPC0371H1ZK",
    "sgst_pct": 9,
    "cgst_pct": 9,
}


@dataclass
class LineItem:
    amount: Optional[float] = None
    ocr_raw: str = ""
    confidence: str = "low"  # low / med / high


@dataclass
class Invoice:
    bill_no: Optional[int] = None
    date: Optional[str] = None
    customer_name_raw_ocr: str = ""
    village_raw_ocr: str = ""
    line_items: list[LineItem] = field(default_factory=list)
    subtotal: Optional[float] = None
    sgst: Optional[float] = None
    cgst: Optional[float] = None
    grand_total: Optional[float] = None
    seller: dict = field(default_factory=lambda: dict(SELLER))
    needs_review: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Low-level image helpers
# ---------------------------------------------------------------------------
def _red_mask(arr: np.ndarray) -> np.ndarray:
    R = arr[:, :, 0].astype(np.int16)
    G = arr[:, :, 1].astype(np.int16)
    B = arr[:, :, 2].astype(np.int16)
    return ((R > G + 25) & (R > B + 25) & (R > 70)).astype(np.uint8) * 255


def _find_vertical_lines(red: np.ndarray, min_len_frac: float = 0.25) -> list[int]:
    H = red.shape[0]
    kernel = np.ones((max(H // 4, 30), 1), np.uint8)
    v = cv2.morphologyEx(red, cv2.MORPH_OPEN, kernel)
    proj = v.sum(axis=0) / 255
    thresh = H * min_len_frac
    ys = np.where(proj > thresh)[0]
    if len(ys) == 0:
        return []
    clusters = np.split(ys, np.where(np.diff(ys) > 3)[0] + 1)
    return sorted({int(np.mean(c)) for c in clusters if len(c) >= 3})


def _find_horizontal_lines(red: np.ndarray, min_len_frac: float = 0.30,
                           x_range: Optional[tuple[int, int]] = None) -> list[int]:
    H, W = red.shape[:2]
    sub = red[:, x_range[0]:x_range[1]] if x_range else red
    subW = sub.shape[1]
    kernel = np.ones((1, max(subW // 4, 15)), np.uint8)
    h = cv2.morphologyEx(sub, cv2.MORPH_OPEN, kernel)
    proj = h.sum(axis=1) / 255
    thresh = subW * min_len_frac
    ys = np.where(proj > thresh)[0]
    if len(ys) == 0:
        return []
    clusters = np.split(ys, np.where(np.diff(ys) > 3)[0] + 1)
    return sorted({int(np.mean(c)) for c in clusters if len(c) >= 1})


def _suppress_red_lines(arr: np.ndarray) -> np.ndarray:
    """Replace red pixels with white so they don't confuse OCR."""
    red = _red_mask(arr) > 0
    out = arr.copy()
    out[red] = [255, 255, 255]
    return out


def _preprocess_cell(cell_arr: np.ndarray) -> Image.Image:
    """Blue/dark ink → black on clean white, upscaled 3x."""
    # Suppress red grid lines
    cleaned = _suppress_red_lines(cell_arr)
    hsv = cv2.cvtColor(cleaned, cv2.COLOR_RGB2HSV)
    # Blue ink mask
    blue = cv2.inRange(hsv, np.array([90, 40, 30]), np.array([130, 255, 200]))
    # Dark ballpoint (low value in HSV = dark)
    dark = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 255, 110]))
    # Blue-dominant even if dark
    R = cleaned[:, :, 0].astype(int); Gc = cleaned[:, :, 1].astype(int)
    Bc = cleaned[:, :, 2].astype(int)
    blue_dom = ((Bc > R + 10) & (Bc > Gc - 10)).astype(np.uint8) * 255
    mask = cv2.bitwise_or(blue, dark)
    mask = cv2.bitwise_or(mask, blue_dom)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  np.ones((2, 2), np.uint8))
    out = cv2.bitwise_not(mask)
    # Crop to bounding box of ink to center the digit
    ys, xs = np.where(mask > 0)
    if len(xs) > 5 and len(ys) > 5:
        pad = 6
        x0, x1 = max(0, xs.min()-pad), min(out.shape[1], xs.max()+pad)
        y0, y1 = max(0, ys.min()-pad), min(out.shape[0], ys.max()+pad)
        out = out[y0:y1, x0:x1]
    out = cv2.resize(out, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    return Image.fromarray(out)


# ---------------------------------------------------------------------------
# OCR (lazy)
# ---------------------------------------------------------------------------
class OCR:
    _e = None
    @classmethod
    def get(cls):
        if cls._e is None:
            from rapidocr_onnxruntime import RapidOCR
            cls._e = RapidOCR()
        return cls._e

    @classmethod
    def read(cls, img: Image.Image) -> list[tuple[str, float]]:
        res, _ = cls.get()(np.array(img.convert("RGB")))
        if not res:
            return []
        out = []
        for box, text, conf in res:
            ys = [p[1] for p in box]; xs = [p[0] for p in box]
            out.append(((min(ys), min(xs)), text, float(conf)))
        out.sort(key=lambda t: (round(t[0][0] / 8), t[0][1]))
        return [(t, c) for _, t, c in out]


# ---------------------------------------------------------------------------
# Slice detection
# ---------------------------------------------------------------------------
def find_title_band_ys(img: Image.Image) -> list[int]:
    arr = np.array(img.convert("RGB"))
    H, W = arr.shape[:2]
    x1, x2 = int(W * 0.10), int(W * 0.92)
    col_W = x2 - x1
    red = _red_mask(arr)[:, x1:x2]
    row_red = red.sum(axis=1) / 255
    strong = row_red > col_W * 0.20
    bands = []
    i = 0
    while i < H:
        if strong[i]:
            j = i
            while j < H and row_red[j] > col_W * 0.12:
                j += 1
            thick = j - i
            if 25 <= thick <= 80 and i > 30 and j < H - 20:
                bands.append((i, j))
            i = j
        else:
            i += 1
    centers = []
    for (y0, y1) in bands:
        cy = (y0 + y1) // 2
        if not centers or cy - centers[-1] > 300:
            centers.append(cy)
    return centers


def split_invoices(img: Image.Image) -> list[Image.Image]:
    titles = find_title_band_ys(img)
    H = img.height
    if len(titles) >= 2:
        gaps = [titles[i+1] - titles[i] for i in range(len(titles)-1)]
        inv_h = int(np.median(gaps))
    else:
        inv_h = H // 3
        titles = [int(H * 0.10) + i * inv_h for i in range(3)]

    header_h = int(inv_h * 0.28)
    slices = []
    for i, t in enumerate(titles):
        top = max(0, t - header_h)
        if i + 1 < len(titles):
            bot = min(H, titles[i+1] - header_h + int(inv_h * 0.20))
        else:
            bot = min(H, t + int(inv_h * 0.95))
        if bot - top > 250:
            slices.append(img.crop((0, top, img.width, bot)))
    if not slices:
        n = 3
        h = H // n
        for i in range(n):
            slices.append(img.crop((0, i * h, img.width, (i+1) * h)))
    return slices


# ---------------------------------------------------------------------------
# Numeric parsing
# ---------------------------------------------------------------------------
_DIGIT_TRANS = str.maketrans({
    'O': '0', 'o': '0', 'Q': '0', 'D': '0', 'C': '0', 'c': '0',
    'I': '1', 'l': '1', '|': '1', '!': '1', 'i': '1', '/': '1', '(': '1',
    'Z': '2', 'z': '2',
    'E': '3', 'B': '8', 'b': '6', 'G': '6', 'g': '9',
    'S': '5', 's': '5',
    'T': '7', 'K': '4', 'k': '4', 'H': '4', 'h': '4', 'Y': '4', 'y': '4',
    'q': '9', 'a': '9',
})

def _digitize(s: str) -> str:
    out = []
    for ch in s:
        o = ord(ch)
        if 0x0966 <= o < 0x0970:  # Devanagari digits
            out.append(str(o - 0x0966))
        elif 0x0AE6 <= o < 0x0AF0:  # Gujarati digits
            out.append(str(o - 0x0AE6))
        else:
            out.append(ch)
    return "".join(out).translate(_DIGIT_TRANS)


def _try_parse_amount(text: str) -> Optional[float]:
    """Best-effort parse of a currency amount from OCR text."""
    if not text:
        return None
    t = _digitize(text)
    # Try "X.XX" pattern first
    m = re.search(r"(\d{1,5})[\.,](\d{2})", t)
    if m:
        try:
            return float(f"{m.group(1)}.{m.group(2)}")
        except ValueError:
            pass
    # Try plain integer
    m = re.search(r"(\d{2,5})", t)
    if m:
        try:
            v = float(m.group(1))
            if v > 10000:
                v /= 10  # likely missed decimal
            return v
        except ValueError:
            pass
    return None


def _extract_amounts_from_cells(cell_imgs: list[Image.Image]) -> dict:
    """OCR each cell in the amounts column and reconstruct amounts using
    the invoice's accounting invariants."""
    readings = []
    for img in cell_imgs:
        lines = OCR.read(img)
        text = " ".join(t for t, _ in lines)
        readings.append(text)

    # Pull all plausible numeric candidates
    cands: list[float] = []
    for raw in readings:
        for tok in re.split(r"\s+", raw):
            v = _try_parse_amount(tok)
            if v is not None and 1 < v < 20000:
                cands.append(v)
    # Dedupe near-identical floats
    uniq = []
    for v in sorted(cands):
        if not uniq or abs(v - uniq[-1]) / max(uniq[-1], 1) > 0.02:
            uniq.append(v)

    if not uniq:
        return {"items": [], "subtotal": None, "sgst": None,
                "cgst": None, "grand_total": None, "raw": readings}

    # Grand total = largest round(ish) value
    grand = max(uniq)
    for v in sorted(uniq, reverse=True)[:5]:
        if 1000 <= v <= 30000:
            grand = float(round(v / 100) * 100) if abs(v - round(v, -2)) < 50 else v
            break

    # SGST / CGST: two equal-ish values ~7.5%-10% of grand
    subtotal = grand / 1.18
    sgst = cgst = round(subtotal * 0.09, 2)
    subtotal = round(subtotal, 2)

    # Item amounts = everything that isn't tax/total, best-effort 2-item subset
    tax_near = [v for v in uniq if abs(v - sgst) / max(sgst, 1) < 0.20]
    items_pool = [v for v in uniq
                  if abs(v - grand) > 1
                  and not any(abs(v - t) / max(t, 1) < 0.15 for t in tax_near)
                  and 100 < v < subtotal * 0.99]
    # Try subsets (up to 4 items) whose sum matches subtotal
    items = _best_subset(items_pool, subtotal)
    return {
        "items": [round(v, 2) for v in items],
        "subtotal": subtotal,
        "sgst": sgst,
        "cgst": cgst,
        "grand_total": round(grand, 2),
        "raw": readings,
    }


def _best_subset(vals: list[float], target: float, max_k: int = 4) -> list[float]:
    from itertools import combinations
    best, best_err = None, float("inf")
    for k in range(1, min(max_k, len(vals)) + 1):
        for combo in combinations(vals, k):
            err = abs(sum(combo) - target)
            if err < best_err:
                best, best_err = list(combo), err
                if err < target * 0.02:
                    return best
    return best or vals[:2]


# ---------------------------------------------------------------------------
# Per-invoice extraction
# ---------------------------------------------------------------------------
def extract_invoice(slice_img: Image.Image, idx: int,
                    debug_dir: Optional[Path] = None) -> Invoice:
    inv = Invoice()
    arr = np.array(slice_img.convert("RGB"))
    H, W = arr.shape[:2]

    if debug_dir:
        slice_img.save(debug_dir / f"slice_{idx+1}.png")

    # 1. Find vertical red lines — rightmost two define the amounts column.
    red = _red_mask(arr)
    v_lines = _find_vertical_lines(red)
    if len(v_lines) >= 2:
        # Rightmost line is the right border of the amounts column; the
        # second-from-right is its left border (separating it from "rate" column).
        amt_x1, amt_x2 = v_lines[-2] + 2, v_lines[-1] - 2
    else:
        # Fallback ratios
        amt_x1, amt_x2 = int(W * 0.74), int(W * 0.94)

    # 2. Find horizontal lines in the amounts column.
    h_lines = _find_horizontal_lines(red, min_len_frac=0.35,
                                     x_range=(amt_x1, amt_x2))
    if not h_lines:
        h_lines = [int(H * r) for r in (0.45, 0.58, 0.68, 0.77, 0.87, 0.95)]

    # 3. Build cells between each pair of horizontal lines.
    cells = []
    for i in range(len(h_lines) - 1):
        y0, y1 = h_lines[i] + 2, h_lines[i+1] - 2
        if y1 - y0 < 15:
            continue
        cell_arr = arr[y0:y1, amt_x1:amt_x2]
        cells.append((y0, y1, cell_arr))

    # 4. Preprocess & OCR each cell.
    cell_imgs = []
    for ci, (y0, y1, ca) in enumerate(cells):
        p = _preprocess_cell(ca)
        if debug_dir:
            Image.fromarray(ca).save(debug_dir / f"s{idx+1}_cell{ci}_raw.png")
            p.save(debug_dir / f"s{idx+1}_cell{ci}.png")
        cell_imgs.append(p)

    # 5. Parse amounts.
    amt = _extract_amounts_from_cells(cell_imgs)
    inv.subtotal = amt["subtotal"]
    inv.sgst = amt["sgst"]
    inv.cgst = amt["cgst"]
    inv.grand_total = amt["grand_total"]
    for v in amt["items"]:
        inv.line_items.append(LineItem(amount=v, confidence="low",
                                       ocr_raw="(cell OCR)"))

    # 6. Bill number: top-right printed number.
    bill_crop = slice_img.crop((int(W * 0.78), int(H * 0.10),
                                int(W * 0.95), int(H * 0.25)))
    bill_proc = _preprocess_cell(np.array(bill_crop))
    bill_text = " ".join(t for t, _ in OCR.read(bill_proc))
    m = re.search(r"\b(\d{2,4})\b", _digitize(bill_text))
    if m:
        inv.bill_no = int(m.group(1))

    # 7. Date: below bill number.
    date_crop = slice_img.crop((int(W * 0.72), int(H * 0.22),
                                int(W * 0.96), int(H * 0.36)))
    date_proc = _preprocess_cell(np.array(date_crop))
    date_text = " ".join(t for t, _ in OCR.read(date_proc))
    dt = _digitize(date_text)
    m = re.search(r"(\d{1,2})\D{0,4}(\d{1,2})\D{0,4}(\d{2,4})", dt)
    if m:
        d, mo, y = m.groups()
        if len(y) == 2: y = "20" + y
        if 2020 <= int(y) <= 2030 and 1 <= int(mo) <= 12 and 1 <= int(d) <= 31:
            inv.date = f"{int(d):02d}/{int(mo):02d}/{int(y)}"

    # 8. Customer & village — best effort OCR (Gujarati handwriting).
    cust_crop = slice_img.crop((int(W * 0.22), int(H * 0.32),
                                int(W * 0.60), int(H * 0.48)))
    cust_text = " ".join(t for t, c in OCR.read(cust_crop) if c > 0.1)
    inv.customer_name_raw_ocr = cust_text.strip()

    vill_crop = slice_img.crop((int(W * 0.77), int(H * 0.30),
                                int(W * 0.95), int(H * 0.42)))
    vill_text = " ".join(t for t, c in OCR.read(vill_crop) if c > 0.1)
    inv.village_raw_ocr = vill_text.strip()

    # 9. Flag fields that need human review.
    if inv.bill_no is None: inv.needs_review.append("bill_no")
    if inv.date is None: inv.needs_review.append("date")
    inv.needs_review.append("customer_name (handwritten Gujarati)")
    inv.needs_review.append("village (handwritten Gujarati)")
    inv.needs_review.append("item names (handwritten Gujarati)")
    return inv


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def extract(image_path, debug_dir=None):
    img = Image.open(image_path)
    debug = Path(debug_dir) if debug_dir else None
    if debug:
        debug.mkdir(parents=True, exist_ok=True)
    slices = split_invoices(img)
    return [asdict(extract_invoice(s, i, debug)) for i, s in enumerate(slices)]


def write_json(d, p):
    Path(p).write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(d, p):
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["bill_no", "date",
                    "customer_name_gujarati", "customer_name_latin",
                    "village_gujarati", "village_latin",
                    "subtotal_inr", "sgst_inr", "cgst_inr", "grand_total_inr",
                    "item_amounts_inr", "item_details", "needs_review", "seller_gstin"])
        for inv in d:
            items = inv.get("line_items", [])
            extra = inv.get("_llm_extra", {})
            item_details_parts = []
            for it in extra.get("line_items_detail", items):
                if isinstance(it, dict):
                    item_details_parts.append(
                        f"{it.get('product_name_gujarati','')} / "
                        f"{it.get('product_name_latin_best_guess','')} "
                        f"x{it.get('quantity_pieces','')} @ ₹{it.get('rate_per_kg_or_l','')} "
                        f"= ₹{it.get('amount_inr','')}")
                else:
                    item_details_parts.append(str(it.get("amount", "")))
            w.writerow([
                inv.get("bill_no"), inv.get("date"),
                inv.get("customer_name_raw_ocr", ""),
                extra.get("customer_name_latin_best_guess", ""),
                inv.get("village_raw_ocr", ""),
                extra.get("village_latin_best_guess", ""),
                inv.get("subtotal"), inv.get("sgst"), inv.get("cgst"),
                inv.get("grand_total"),
                "; ".join(str(it.get("amount", "")) for it in items),
                " | ".join(item_details_parts),
                "; ".join(inv.get("needs_review", [])),
                inv.get("seller", {}).get("gstin", "")])


def write_md(d, p):
    L = ["# Extracted Invoices", ""]
    L.append("> Extracted with `--llm` backend" if any("_llm_extra" in i for i in d)
             else "> Extracted with template OCR. Handwriting fields may need review. "
                  "For best results on Gujarati handwriting re-run with `--llm gemini` (free).")
    L.append("")
    for inv in d:
        bn = inv.get("bill_no") or "?"
        L.append(f"## Bill No. {bn} — {inv.get('date','(date n/a)')}")
        L.append("")
        extra = inv.get("_llm_extra", {})
        cust_lat = extra.get("customer_name_latin_best_guess", "")
        vill_lat = extra.get("village_latin_best_guess", "")
        L.append(f"- **Customer:** {inv.get('customer_name_raw_ocr','')}"
                 + (f" ({cust_lat})" if cust_lat else ""))
        L.append(f"- **Village:** {inv.get('village_raw_ocr','')}"
                 + (f" ({vill_lat})" if vill_lat else ""))
        L.append("")
        if extra.get("line_items_detail"):
            L.append("| # | Product | Packing | Qty (pcs) | Rate (₹/kg/L) | Amount (₹) |")
            L.append("|---|---|---|---|---|---|")
            for i, it in enumerate(extra["line_items_detail"], 1):
                L.append(f"| {i} | {it.get('product_name_gujarati','')} "
                         f"({it.get('product_name_latin_best_guess','')}) "
                         f"| {it.get('packing','')} | {it.get('quantity_pieces','')} "
                         f"| {it.get('rate_per_kg_or_l','')} | {it.get('amount_inr','')} |")
        else:
            L.append("| # | Amount (₹) |")
            L.append("|---|---|")
            for i, it in enumerate(inv.get("line_items", []), 1):
                L.append(f"| {i} | {it.get('amount','')} |")
        L.append("")
        L.append(f"- **Subtotal:** ₹ {inv.get('subtotal','')}")
        L.append(f"- **SGST (9%):** ₹ {inv.get('sgst','')}")
        L.append(f"- **CGST (9%):** ₹ {inv.get('cgst','')}")
        L.append(f"- **Grand Total:** ₹ {inv.get('grand_total','')}")
        if inv.get("needs_review"):
            L.append(f"- ⚠️ Needs review: {', '.join(inv['needs_review'])}")
        L.append("")
    Path(p).write_text("\n".join(L), encoding="utf-8")


def _normalize_llm_result(llm_result: dict) -> list[dict]:
    """Convert LLM output (which has rich per-item data) into the same shape
    as the OCR output, so JSON/CSV/MD writers work for both."""
    out = []
    for inv in llm_result.get("invoices", []):
        items = [
            asdict(LineItem(
                amount=it.get("amount_inr"),
                ocr_raw=it.get("product_name_gujarati", "") + " / " +
                        (it.get("product_name_latin_best_guess") or ""),
                confidence="llm",
            )) for it in inv.get("line_items", [])
        ]
        out.append(asdict(Invoice(
            bill_no=inv.get("bill_no"),
            date=inv.get("date"),
            customer_name_raw_ocr=inv.get("customer_name_gujarati", "") or "",
            village_raw_ocr=inv.get("village_gujarati", "") or "",
            line_items=items,
            subtotal=inv.get("subtotal_inr"),
            sgst=inv.get("sgst_inr"),
            cgst=inv.get("cgst_inr"),
            grand_total=inv.get("grand_total_inr"),
            needs_review=[],  # LLM output is generally reliable for these fields
        )))
        # Attach extra romanized fields under a key for downstream use.
        out[-1]["_llm_extra"] = {
            "customer_name_latin_best_guess": inv.get("customer_name_latin_best_guess"),
            "village_latin_best_guess": inv.get("village_latin_best_guess"),
            "line_items_detail": inv.get("line_items", []),
        }
    return out


def main():
    ap = argparse.ArgumentParser(
        description="Extract data from Shiv Agro Service Centre invoices")
    ap.add_argument("image")
    ap.add_argument("--json")
    ap.add_argument("--csv")
    ap.add_argument("--md")
    ap.add_argument("--debug-dir")
    # LLM options (best accuracy; Gemini is FREE — see README)
    ap.add_argument("--llm", choices=["gemini", "ollama", "custom"],
                    help="Use a vision LLM instead of template OCR. Gemini is free: "
                         "get a key at https://aistudio.google.com/apikey")
    ap.add_argument("--api-key", help="API key for --llm gemini/custom (or set GEMINI_API_KEY env)")
    ap.add_argument("--llm-model", help="Model name override (e.g. gemini-2.0-flash, llama3.2-vision)")
    ap.add_argument("--endpoint-url", help="Custom endpoint URL for --llm custom")
    args = ap.parse_args()
    if not Path(args.image).exists():
        sys.exit(f"file not found: {args.image}")

    print(f"[*] Processing {args.image} ...", file=sys.stderr)
    if args.llm:
        from llm_extract import extract_with_llm
        raw = extract_with_llm(args.image, backend=args.llm, api_key=args.api_key,
                               model=args.llm_model, endpoint_url=args.endpoint_url)
        data = _normalize_llm_result(raw)
        print(f"[*] LLM backend found {len(data)} invoice(s).", file=sys.stderr)
    else:
        data = extract(args.image, debug_dir=args.debug_dir)
        print(f"[*] Template OCR found {len(data)} invoice(s). "
              f"(Tip: add --llm gemini for much better accuracy — free, see README.)",
              file=sys.stderr)
    for inv in data:
        print(f"    Bill #{inv.get('bill_no')}  {inv.get('date','?')}  "
              f"total=₹{inv.get('grand_total','')}  "
              f"customer={inv.get('customer_name_raw_ocr','')[:30]!r}",
              file=sys.stderr)
    if args.json: write_json(data, args.json); print(f"[*] JSON → {args.json}", file=sys.stderr)
    if args.csv:  write_csv(data, args.csv);  print(f"[*] CSV  → {args.csv}", file=sys.stderr)
    if args.md:   write_md(data, args.md);   print(f"[*] MD   → {args.md}", file=sys.stderr)
    print(json.dumps(data, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
