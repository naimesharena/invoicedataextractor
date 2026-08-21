# Invoice Data Extractor

Extracts structured data from photos of GST tax invoices with OCR.

It was built around the photo in this repository — a dark, low-resolution
WhatsApp picture containing **three Gujarati tax invoices stacked in one
image** — and works for:

* a photo containing a **single invoice**, or
* a photo containing **several invoices** (they are detected and split
  automatically), and
* clean scanned/rendered invoices (see the synthetic-invoice test below).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python extract_invoices.py "WhatsApp Image 2026-08-06 at 8.30.17 AM (1).jpeg"
```

Prints a readable summary and writes `extracted_data.json` with one object
per detected invoice:

```json
{
  "source": "WhatsApp Image 2026-08-06 at 8.30.17 AM (1).jpeg",
  "image_size": [1200, 1600],
  "invoices": [
    {
      "index": 1,
      "bill_no": "100",
      "date": {"raw": ".104226", "value": "2026-02-04", "candidates": [...]},
      "gstin": "24BJLPC0371H1ZK",
      "seller_mobile": "9925773498",
      "items": [{"label_raw": "...", "amount_raw": "3050.85", "amount": 3050.85}],
      "sgst": {"rate": "9%", "amount_raw": "...", "amount": ..., "amount_on": "same_row"},
      "cgst": {...},
      "grand_total": {"amount_raw": "1600", "amount": 1600.0},
      "raw_ocr": [{"text": "...", "score": 0.99}, ...]
    }
  ]
}
```

## CLI

```
python extract_invoices.py IMAGE [options]

  --out FILE      write the JSON result to FILE
  --engine rapid|paddle   OCR engine (default: rapid)
  --lang LANG     language for the paddle engine (en, gu, devanagari, ...)
  --page N        extract only the Nth invoice from the photo
  --json          print the raw JSON instead of the readable summary
```

## How it works

1. **Invoice detection** — the full page is OCR'd once; `TAX INVOICE`
   titles and `GSTIN:` lines mark the top/bottom of each invoice. Bands are
   cropped from the original image, re-OCR'd, and any band still containing
   more than one invoice is split again (this recovers invoices whose title
   was missed on the dark photo).
2. **Preprocessing** — each invoice is contrast-stretched and upscaled
   (phone photos of invoices are usually dark and small).
3. **Parsing** — a layout-aware parser extracts the bill number (top-right
   number or `No: 123`), date (with candidates for ambiguous reads),
   GSTIN, seller mobile, line items with right-aligned amounts, SGST/CGST
   rate + amount, and the grand total (anchored on the "Grand Total" label
   row). Every value keeps its `*_raw` OCR text, and the full OCR line list
   is included as `raw_ocr` so nothing is lost.

## OCR engines

| engine  | notes |
|---------|-------|
| `rapid` (default) | RapidOCR, models bundled in the pip package — works offline. Reads English text + digits well (bill no, date, GSTIN, amounts). |
| `paddle` | PaddleOCR, `--lang gu` reads the **Gujarati** labels on these invoices (also `devanagari`, `en`, ...). Needs internet on first run to download models. |

## Notes on this photo

The bundled photo is dark, low-resolution, and slightly blurry, so OCR
makes errors — especially on the Gujarati labels (unreadable without a
Gujarati-capable engine) and on some digits. The extractor is honest about
this: ambiguous dates carry a `candidates` list, uncertain values keep
their `amount_raw`/`raw` text, and every field is accompanied by the raw
OCR line it came from. On clean images the same code extracts everything
with high fidelity (see the synthetic invoice test in
`tests/test_synthetic.py`).

## Files

```
extract_invoices.py   the extractor (single script, no build step)
requirements.txt      dependencies
tests/test_synthetic.py  end-to-end test on a generated invoice image
```
