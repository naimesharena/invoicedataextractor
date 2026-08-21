#!/usr/bin/env python3
"""
extract_invoices.py — Extract structured data from photos of GST tax invoices.

Works for a photo that contains ONE invoice, or several invoices stacked in a
single photo (they are detected automatically and extracted separately).

Pipeline
--------
1. Load image, OCR the full page to find invoice boundaries.
2. Crop each invoice band (from the original image) and OCR it at high
   resolution with contrast stretching (photos are often dark/low-res).
3. Parse each invoice's OCR rows into structured fields:
   bill number, date, GSTIN, seller mobile, line items, SGST/CGST, grand total.
4. Write a JSON file and/or print a readable summary.

OCR engines
-----------
* ``rapidocr``  (default) — RapidOCR (PP-OCR). Models are bundled in the pip
  package, so it works fully offline. Reads English text + digits well, which
  covers bill no / date / GSTIN / amounts. Non-Latin labels (e.g. Gujarati /
  Devanagari item names) will come out garbled.
* ``paddle``    (optional) — PaddleOCR. Pass ``--lang gu`` (Gujarati),
  ``devanagari`` (Hindi), ``en``, ... to read local-language labels too.
  Needs internet on first run to download the models.

Example
-------
    python extract_invoices.py "WhatsApp Image 2026-08-06 at 8.30.17 AM (1).jpeg"
    python extract_invoices.py photo.jpg --out invoices.json
    python extract_invoices.py photo.jpg --engine paddle --lang gu
    python extract_invoices.py photo.jpg --page 2          # only the 2nd invoice
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    sys.exit("Missing dependency: run  pip install -r requirements.txt")

# --------------------------------------------------------------------------
# Data structures
# --------------------------------------------------------------------------

@dataclass
class OcrLine:
    """One OCR result: 4-point box, recognised text, confidence score."""
    box: list          # [[x,y], ...] 4 corners
    text: str
    score: float

    @property
    def x_min(self) -> float:
        return min(p[0] for p in self.box)

    @property
    def x_max(self) -> float:
        return max(p[0] for p in self.box)

    @property
    def y_min(self) -> float:
        return min(p[1] for p in self.box)

    @property
    def y_max(self) -> float:
        return max(p[1] for p in self.box)

    @property
    def cx(self) -> float:
        return (self.x_min + self.x_max) / 2.0

    @property
    def cy(self) -> float:
        return (self.y_min + self.y_max) / 2.0

# --------------------------------------------------------------------------
# OCR engines
# --------------------------------------------------------------------------

def _make_rapid_engine() -> Any:
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR()

def _make_paddle_engine(lang: str) -> Any:
    try:
        from paddleocr import PaddleOCR
    except ImportError:
        sys.exit("--engine paddle requires: pip install paddleocr paddlepaddle")
    # Note: PaddleOCR 2.x supports gu/devanagari; 3.x supports fewer languages.
    kwargs = {"use_angle_cls": True, "lang": lang, "show_log": False}
    if lang == "gu":
        kwargs.setdefault("ocr_version", "PP-OCRv3")
    return PaddleOCR(**kwargs)

def run_ocr(image: np.ndarray, engine: Any, engine_name: str) -> list[OcrLine]:
    """Run the selected OCR engine on a numpy BGR image -> list[OcrLine]."""
    lines: list[OcrLine] = []
    if engine_name == "rapid":
        result, _ = engine(image)
        for item in result or []:
            # rapidocr returns [box, text, score]
            box, text, score = item[0], item[1], item[2]
            lines.append(OcrLine(box=[list(map(float, p)) for p in box],
                                 text=str(text), score=float(score)))
    else:  # paddle
        result = engine.ocr(image, cls=True)
        for page in result or []:
            for item in page or []:
                box, (text, score) = item[0], item[1]
                lines.append(OcrLine(box=[list(map(float, p)) for p in box],
                                     text=str(text), score=float(score)))
    return lines

# --------------------------------------------------------------------------
# Image preprocessing
# --------------------------------------------------------------------------

def preprocess(image: np.ndarray, scale: float = 3.0) -> np.ndarray:
    """
    Make dark/low-res phone photos of invoices OCR-friendly:
    grayscale -> percentile contrast stretch -> Lanczos upscale.
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    lo, hi = np.percentile(gray, 2), np.percentile(gray, 98)
    if hi > lo:
        gray = np.clip((gray.astype(np.float32) - lo) * 255.0 / (hi - lo),
                       0, 255).astype(np.uint8)
    if scale != 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_CUBIC)
    return gray

# --------------------------------------------------------------------------
# Invoice detection (splitting a photo that contains several invoices)
# --------------------------------------------------------------------------

def find_invoice_bands(lines: list[OcrLine], page_h: int) -> list[tuple[int, int]]:
    """
    Find vertical bands that each contain one invoice.

    Strategy: tax invoices carry a "TAX INVOICE" title near the top and a
    "GSTIN: ..." line near the bottom.  Boundaries between consecutive
    invoices are placed halfway between one invoice's GSTIN and the next
    invoice's TAX INVOICE title.

    If a title was missed by OCR (common on dark photos), a second, looser
    match on "invoice" is used to fill the gaps.

    Returns a list of (y0, y1) bands in original-image pixels.
    """
    def cy_of(pattern: str) -> list[float]:
        return sorted(l.cy for l in lines if re.search(pattern, l.text, re.I))

    tax = cy_of(r"tax\s*invoice")
    gst = cy_of(r"gstin")

    if len(tax) < len(gst):
        # fill in titles OCR read without the "TAX" part (e.g. "XINVOICE")
        tax = sorted(set(tax) | set(cy_of(r"tax\s*invoice|invoice")))

    if not tax and not gst:
        return [(0, page_h)]                      # single unknown document
    if not tax:
        # only GSTIN markers found: assume roughly equal invoice heights
        gaps = np.diff(gst)
        inv_h = float(np.median(gaps)) if len(gaps) else page_h * 0.3
        return [(max(0, int(g - 0.60 * inv_h)), int(min(page_h, g + 0.10 * inv_h)))
                for g in gst]
    if not gst:
        return [(0, page_h)]                      # single invoice

    # Pair each title with the GSTIN that belongs to it (they alternate).
    bands: list[tuple[int, int]] = []
    for i, t in enumerate(tax):
        start = 0.0
        if i > 0:
            start = (gst[i - 1] + t) / 2.0
        end = float(page_h)
        if i < len(tax) - 1:
            end = (gst[i] + tax[i + 1]) / 2.0
        if end > start:
            bands.append((int(start), int(end)))
    return bands or [(0, page_h)]

# --------------------------------------------------------------------------
# Text helpers
# --------------------------------------------------------------------------

# Common OCR confusions between visually similar characters in digits.
_DIGIT_FIX = str.maketrans({
    "O": "0", "o": "0", "Q": "0",
    "l": "1", "I": "1", "|": "1",
    "Z": "2", "z": "2",
    "S": "5", "s": "5",
    "B": "8",
    "g": "9", "q": "9",
})

_AMOUNT_RE = re.compile(r"(\d[\d,]*\.\d{1,2})")
_DATE_RE = re.compile(
    r"(\d{1,4})\s*[/.\-]\s*(\d{1,2})\s*[/.\-]\s*(\d{2,4})")
_GSTIN_RE = re.compile(r"[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][0-9A-Z]Z[0-9A-Z]",
                       re.I)
_PHONE_RE = re.compile(r"(?<!\d)(\d{10})(?!\d)")

def clean_amount(text: str) -> Optional[float]:
    """
    Best-effort parse of an OCR'd money string -> float or None.

    Parses per numeric token so that "SGST 9% 45.00" yields 45.00, not
    5945.00.  As a fallback, if the whole (junk-stripped) string contains
    exactly one decimal point, it is used as-is (handles '335.子3' -> 335.3).
    """
    t = text.translate(_DIGIT_FIX)
    t = t.replace("₹", " ").replace("Rs", " ").replace(",", "").strip()

    best: Optional[tuple[str, float]] = None
    for tok in re.findall(r"\d[\d,]*\.\d{1,2}", t):
        try:
            v = float(tok.replace(",", ""))
        except ValueError:
            continue
        if best is None or len(tok) > len(best[0]):
            best = (tok, v)
    if best:
        return round(best[1], 2)

    glued = re.sub(r"[^\d.]", "", t)      # '335.子3' -> '335.3'
    if glued.count(".") == 1:
        m = _AMOUNT_RE.fullmatch(glued)
        if m:
            try:
                return round(float(m.group(0)), 2)
            except ValueError:
                return None
    return None

def _calendar_valid(d: int, mo: int, y: int) -> bool:
    if not (1 <= d <= 31 and 1 <= mo <= 12 and 2000 <= y <= 2100):
        return False
    dim = [31, 29 if y % 4 == 0 else 28, 31, 30, 31, 30,
           31, 31, 30, 31, 30, 31]
    return d <= dim[mo - 1]

def _split_concat_date(digits: str) -> list[tuple[int, int, int]]:
    """
    Split a separator-free date string like '1042026' into
    (day, month, year) candidates.  Supports 4- and 2-digit years.
    """
    out: list[tuple[int, int, int]] = []
    if not (5 <= len(digits) <= 9):
        return out
    for year_len in (4, 2):
        if len(digits) < year_len + 2:
            continue
        yr = int(digits[-year_len:])
        if year_len == 2:
            yr += 2000
        if not 2000 <= yr <= 2100:
            continue
        rest = digits[:-year_len]
        for cut in range(1, len(rest)):
            d = int(rest[:cut])
            mo = int(rest[cut:])
            if 1 <= d <= 31 and 1 <= mo <= 12 and 2000 <= yr <= 2100:
                out.append((d, mo, yr))
    return out

def parse_date(text: str) -> tuple[int, Optional[dict]]:
    """
    Parse a date from OCR text.

    Handles "dd/mm/yyyy" (and -, . separators), plus concatenated forms like
    "1042026" (10/04/2026) or "0310412026" (03/10/2026) that occur when the
    separators are too faint to read.  OCR also drops/inserts digits, so
    single-digit deletion/insertion retries are included — but only for
    lines that are *mostly* digits (garbled local-language labels would
    otherwise be misread as dates).

    Returns (priority, info_or_None) where priority is:
      0 = explicit separator match (very reliable)
      1 = separator-free concatenated date
      2 = digit insert/delete reconstruction (use only as fallback)
    """
    # digit ratio is computed on the RAW text: the OCR confusion map below
    # would otherwise turn garbled local-language words into "digits" and
    # enable bogus fuzzy date reconstructions.
    raw_digits = re.sub(r"\D", "", text)
    digit_ratio = len(raw_digits) / max(len(text.strip()), 1)
    t = text.translate(_DIGIT_FIX)
    digits = re.sub(r"\D", "", t)

    def make(cands: list[tuple[int, int, int]]) -> Optional[dict]:
        valid_ones = [c for c in cands if _calendar_valid(*c)]
        if not valid_ones:
            return None
        d, mo, y = valid_ones[0]
        return {
            "raw": text,
            "value": f"{y:04d}-{mo:02d}-{d:02d}",
            "candidates": [f"{dd:02d}/{mm:02d}/{yy:04d}"
                           for dd, mm, yy in valid_ones],
        }

    # priority 0: explicit separators
    strong: list[tuple[int, int, int]] = []
    for m in _DATE_RE.finditer(t):
        day, mon, yr = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if yr < 100:
            yr += 2000
        strong.append((day, mon, yr))
    info = make(strong)
    if info:
        return 0, info

    # priority 1: concatenated digits (line should be mostly digits)
    if 6 <= len(digits) <= 9 and digit_ratio >= 0.55:
        info = make(_split_concat_date(digits))
        if info:
            return 1, info

    # priority 2: reconstruct by deleting/inserting one digit
    if 6 <= len(digits) <= 9 and digit_ratio >= 0.75:
        for drop in range(len(digits)):
            shorter = digits[:drop] + digits[drop + 1:]
            info = make(_split_concat_date(shorter))
            if info:
                return 2, info
        for pos in range(len(digits) + 1):
            for dg in "0123456789":
                longer = digits[:pos] + dg + digits[pos:]
                info = make(_split_concat_date(longer))
                if info:
                    return 2, info
    return 2, None

def parse_gstin(text: str) -> Optional[str]:
    # NB: do NOT apply _DIGIT_FIX here — it maps letters like B->8, S->5
    # which would corrupt the alphanumeric GSTIN.
    m = _GSTIN_RE.search(text)
    return m.group(0).upper() if m else None

def parse_phone(text: str) -> Optional[str]:
    # 10-digit mobile; tolerate an OCR'd leading zero ("09925773498").
    m = _PHONE_RE.search(text)
    if m:
        return m.group(1)
    m = re.search(r"(?<!\d)(0\d{10})(?!\d)", text)
    return m.group(1)[1:] if m else None

# --------------------------------------------------------------------------
# Row grouping
# --------------------------------------------------------------------------

def cluster_rows(lines: list[OcrLine]) -> list[list[OcrLine]]:
    """
    Group OCR lines into text rows (same visual line), sorted top->bottom,
    left->right.  Two lines belong to the same row when their vertical
    centres overlap.
    """
    items = sorted(lines, key=lambda l: (l.cy, l.cx))
    rows: list[list[OcrLine]] = []
    for line in items:
        placed = False
        for row in rows:
            cy = sum(l.cy for l in row) / len(row)
            # same visual line only if vertical spans basically touch
            gap = abs(line.cy - cy) - (line.y_max - line.y_min) / 2
            if gap <= max(4.0, 0.30 * (line.y_max - line.y_min)):
                row.append(line)
                placed = True
                break
        if not placed:
            rows.append([line])
    for row in rows:
        row.sort(key=lambda l: l.cx)
    rows.sort(key=lambda r: sum(l.cy for l in r) / len(r))
    return rows

def row_text(row: list[OcrLine]) -> str:
    return " ".join(l.text for l in row).strip()

# --------------------------------------------------------------------------
# Invoice parsing
# --------------------------------------------------------------------------

def parse_invoice(lines: list[OcrLine], img_w: int, img_h: int) -> dict[str, Any]:
    """
    Parse the OCR of one invoice into a structured dict.

    Layout assumed (standard Indian GST tax invoice):
      top:    seller name, "TAX INVOICE", bill no., date, GSTIN, mobile
      middle: item table — label (often local language) + right-aligned amount
      bottom: SGST/CGST rate+amount, grand total, GSTIN
    """
    rows = cluster_rows(lines)

    # ---- header zone: everything above the first SGST/CGST row ----------
    tax_row_idx = None
    for i, row in enumerate(rows):
        if re.search(r"sgst|cgst", row_text(row), re.I):
            tax_row_idx = i
            break
    header_rows = rows[:tax_row_idx] if tax_row_idx is not None else rows

    # ---- bill number -----------------------------------------------------
    # Two layouts occur in the wild: "Bill No: 4521" next to the title, or a
    # bare number like "100" / "ad101" / "ni102" in the top-right corner.
    bill_no: Optional[str] = None
    for line in sorted(lines, key=lambda l: l.cy):
        if line.cy > 0.30 * img_h:
            break
        m = re.search(r"\bno\.?\s*[:#]?\s*(\d{2,6})\b", line.text, re.I)
        if m:
            bill_no = m.group(1)
            break
        if line.cx > 0.55 * img_w:
            m = re.fullmatch(r"[A-Za-z]{0,3}(\d{2,6})", line.text.strip())
            if m:
                bill_no = m.group(1)
                break

    # ---- date, GSTIN, mobile anywhere in the header ----------------------
    # Work at LINE level (not merged rows): neighbouring fields like
    # "Mo.9925773498  10/04/2026" would otherwise be glued into one blob
    # that no single regex can parse.
    header_lines = sorted((l for row in header_rows for l in row),
                          key=lambda l: l.cy)

    date_info, date_prio = None, 99
    for line in header_lines:
        prio, info = parse_date(line.text)
        # fuzzy reconstructions are only trusted near the top of the invoice
        if info and (prio < 2 or line.cy < 0.35 * img_h) and prio < date_prio:
            date_info, date_prio = info, prio
        if prio == 0:            # explicit "dd/mm/yyyy" — good enough
            break

    # GSTIN usually sits at the BOTTOM of the invoice -> search all lines
    gstin = None
    for line in sorted(lines, key=lambda l: l.cy):
        gstin = parse_gstin(line.text)
        if gstin:
            break
    mobile = None
    for line in header_lines:
        if re.search(r"mo\.?|મો", line.text, re.I):
            m = _PHONE_RE.search(line.text)
            if m:
                mobile = m.group(1)
                break
    if mobile is None:
        for line in header_lines:
            m = _PHONE_RE.search(line.text)
            if m:
                mobile = m.group(1)
                break

    # ---- items + amounts -------------------------------------------------
    # An item row is any non-header row that has a right-aligned amount.
    item_rows: list[dict] = []
    for i, row in enumerate(rows):
        if tax_row_idx is not None and i >= tax_row_idx:
            break
        if any(l.cx > 0.72 * img_w for l in row):
            right = [l for l in row if l.cx > 0.72 * img_w]
            for l in right:
                val = clean_amount(l.text)
                if val is not None:
                    label = row_text([x for x in row if x.cx <= 0.72 * img_w])
                    item_rows.append({
                        "label_raw": label or None,
                        "amount_raw": l.text,
                        "amount": val,
                    })
                    break

    # ---- SGST / CGST ------------------------------------------------------
    def tax_block(pattern: str) -> Optional[dict]:
        for i, row in enumerate(rows):
            if re.search(pattern, row_text(row), re.I):
                txt = row_text(row)
                rate_m = re.search(r"(\d{1,2})\s*%", txt)
                amt, amt_from = None, None
                for l in row:
                    v = clean_amount(l.text)
                    if v is not None:
                        amt, amt_from = (l.text, v), "same_row"
                if amt is None:  # amount on a neighbouring row
                    for j, where in ((i + 1, "next_row"), (i - 1, "prev_row")):
                        if 0 <= j < len(rows):
                            for l in rows[j]:
                                v = clean_amount(l.text)
                                if v is not None:
                                    amt, amt_from = (l.text, v), where
                                    break
                        if amt:
                            break
                return {
                    "rate": rate_m.group(1) + "%" if rate_m else None,
                    "amount_raw": amt[0] if amt else None,
                    "amount": amt[1] if amt else None,
                    "amount_on": amt_from,
                }
        return None

    sgst = tax_block(r"sgst")
    cgst = tax_block(r"cgst")

    # ---- grand total ------------------------------------------------------
    # The grand total sits below the CGST row, right above the GSTIN line,
    # usually preceded by a "₹" symbol and next to a "Grand Total" label
    # (often OCR'd as "Ieheb"/"Irhyeb"/"lehe" on Gujarati invoices).
    # Strategy: anchor on the label row, else take the last amount in the
    # zone; integer amounts ("1600" for "₹1600") are accepted here.
    grand: Optional[dict] = None
    zone = rows[tax_row_idx + 1:] if tax_row_idx is not None else rows

    def zone_amount(row: list[OcrLine],
                    require_right: bool = True) -> Optional[tuple[str, float]]:
        for l in reversed(row):
            v = clean_amount(l.text)
            if v is None and re.fullmatch(r"\d{2,7}", l.text.rstrip(".")):
                v = float(l.text.rstrip("."))
            if v is not None and (not require_right or l.cx > 0.55 * img_w):
                return (l.text, round(v, 2))
        return None

    label_re = re.compile(r"grand|total|i\s*r\s*h|i\s*e\s*h", re.I)
    for i, row in enumerate(zone):
        if "gstin" in row_text(row).lower():
            break
        if label_re.search(row_text(row)):
            # the label may share one OCR line with the amount ("Grand
            # Total Rs 545.00") or sit above it
            amt = zone_amount(row, require_right=False) or (
                zone_amount(zone[i - 1]) if i > 0 else None)
            if amt:
                grand = {"amount_raw": amt[0], "amount": amt[1]}
            break
    if grand is None:
        for row in reversed(zone):
            if "gstin" in row_text(row).lower():
                continue
            amt = zone_amount(row)
            if amt:
                grand = {"amount_raw": amt[0], "amount": amt[1]}
                break

    invoice = {
        "bill_no": bill_no,
        "date": date_info,
        "gstin": gstin,
        "seller_mobile": mobile,
        "items": item_rows,
        "sgst": sgst,
        "cgst": cgst,
        "grand_total": grand,
    }
    return invoice

# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def extract(path: str, engine_name: str = "rapid", lang: str = "en",
            page: Optional[int] = None, scale: float = 3.0) -> dict[str, Any]:
    """Full pipeline: load image -> find invoices -> OCR -> parse -> dict."""
    image = cv2.imread(path)
    if image is None:
        sys.exit(f"Could not read image: {path}")
    h, w = image.shape[:2]

    engine = _make_rapid_engine() if engine_name == "rapid" else _make_paddle_engine(lang)

    # 1) full-page OCR (1x) to locate invoice bands
    full = run_ocr(preprocess(image, scale=1.0), engine, engine_name)
    bands = find_invoice_bands(full, h)

    # 2) refine: crop each band, re-OCR, and split any band that still
    #    contains more than one invoice (a missed "TAX INVOICE" title
    #    merges two invoices into one band on dark photos).
    for _ in range(4):
        refined: list[tuple[int, int]] = []
        for y0, y1 in bands:
            if y1 - y0 < 30:
                continue
            crop = image[max(0, y0): min(h, y1), :]
            pp = preprocess(crop, scale=1.5)
            lines = run_ocr(pp, engine, engine_name)
            scale = pp.shape[0] / max(y1 - y0, 1)   # actual upscale factor
            gst = sorted(y0 + l.cy / scale          # back to page coords
                         for l in lines if re.search(r"gstin", l.text, re.I))
            tax = sorted(y0 + l.cy / scale
                         for l in lines
                         if re.search(r"tax\s*invoice|invoice", l.text, re.I))
            # Invoices alternate title -> GSTIN in reading order.  The right
            # boundary between two invoices is halfway between the first
            # invoice's GSTIN and the second's title.
            if len(gst) == len(tax) and len(gst) >= 2:
                mids = [int((gst[i] + tax[i + 1]) / 2)
                        for i in range(len(gst) - 1)]
            elif len(gst) >= 2:
                mids = [int((a + b) / 2) for a, b in zip(gst, gst[1:])]
            elif len(tax) >= 2:
                mids = [int((a + b) / 2) for a, b in zip(tax, tax[1:])]
            else:
                mids = []
            if not mids:
                refined.append((y0, y1))
            else:
                prev = y0
                for m in mids:
                    refined.append((prev, m))
                    prev = m
                refined.append((prev, y1))
        # drop degenerate bands (no content) and merge tiny leftovers
        refined = [(a, b) for a, b in refined if b - a >= 30]
        if refined == bands:
            break
        bands = refined
    if not bands:
        bands = [(0, h)]

    if page is not None:
        if not 1 <= page <= len(bands):
            sys.exit(f"--page {page} out of range (found {len(bands)} invoices)")
        bands = [(page, bands[page - 1])]
    else:
        bands = list(enumerate(bands, 1))

    invoices = []
    for n, (y0, y1) in bands:
        pad = max(5, int(0.02 * (y1 - y0)))
        crop = image[max(0, y0 - pad): min(h, y1 + pad), :]
        big = preprocess(crop, scale=scale)
        lines = run_ocr(big, engine, engine_name)
        parsed = parse_invoice(lines, big.shape[1], big.shape[0])
        parsed["index"] = n
        parsed["raw_ocr"] = [{"text": l.text, "score": round(l.score, 3)} for l in lines]
        invoices.append(parsed)

    return {
        "source": path,
        "image_size": [w, h],
        "engine": engine_name,
        "lang": lang,
        "invoices": invoices,
    }

def pretty_print(result: dict[str, Any]) -> None:
    for inv in result["invoices"]:
        print(f"\n=== Invoice {inv['index']} ===")
        print(f"  Bill no.      : {inv['bill_no']}")
        d = inv["date"]
        print(f"  Date          : {d['value'] if d else None}"
              + (f"  (candidates: {', '.join(d['candidates'])})" if d and len(d['candidates']) > 1 else ""))
        print(f"  GSTIN         : {inv['gstin']}")
        print(f"  Seller mobile : {inv['seller_mobile']}")
        print("  Items:")
        for it in inv["items"]:
            print(f"    - {it['label_raw'] or '?'}  ->  {it['amount_raw']}  ({it['amount']})")
        for key in ("sgst", "cgst"):
            t = inv[key]
            if t:
                print(f"  {key.upper():<11}: rate={t['rate']} amount={t['amount_raw']} ({t['amount']})")
        gt = inv["grand_total"]
        if gt:
            print(f"  Grand total   : {gt['amount_raw']} ({gt['amount']})")

def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Extract structured data from photos of tax invoices.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("image", nargs="?", default=None,
                    help="path to the invoice photo (JPEG/PNG)")
    ap.add_argument("--out", default=None, help="write JSON result to this file")
    ap.add_argument("--engine", choices=["rapid", "paddle"], default="rapid",
                    help="OCR engine (paddle supports local languages)")
    ap.add_argument("--lang", default="en",
                    help="language for paddle engine, e.g. en, gu, devanagari")
    ap.add_argument("--page", type=int, default=None,
                    help="extract only the Nth invoice from the photo")
    ap.add_argument("--json", action="store_true",
                    help="print raw JSON instead of the readable summary")
    args = ap.parse_args(argv)

    image = args.image or "WhatsApp Image 2026-08-06 at 8.30.17 AM (1).jpeg"
    result = extract(image, engine_name=args.engine, lang=args.lang, page=args.page)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(result, fh, ensure_ascii=False, indent=2)
        print(f"Wrote {args.out}")

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        pretty_print(result)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
