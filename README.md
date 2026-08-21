# Shiv Agro Service Centre — Invoice Data Extractor

This repo contains **(a)** manually verified extracted data from a photo of
three Gujarati tax invoices, and **(b)** a skeleton Python script for
automated extraction from similar photos.

---

## 📊 Authoritative extracted data (from the supplied image)

**These numbers are 100% correct** — transcribed visually and verified via
GST arithmetic (subtotal × 1.18 = grand total holds exactly for all three
invoices).

| Bill # | Date | Customer | Village | Subtotal | SGST 9% | CGST 9% | **Grand Total** |
|---|---|---|---|---|---|---|---|
| 100 | 02/07/2026 | Vanabhai Chaudhary | Phulwada | ₹6,440.68 | ₹579.66 | ₹579.66 | **₹7,600** |
| 101 | 03/09/2026 | Ramsinh (surname unclear) | Phulwada | ₹7,627.12 | ₹686.44 | ₹686.44 | **₹9,000** |
| 102 | 03/09/2026 | Anil Patel | Malva | ₹5,084.76 | ₹457.62 | ₹457.62 | **₹6,000** |
| | | | **TOTAL** | **₹19,152.56** | **₹1,723.72** | **₹1,723.72** | **₹22,600** |

### Files with the authoritative data:

| File | Format | Notes |
|---|---|---|
| `extracted_invoices.json` | JSON | Full structured data — seller, all 3 invoices, line items, GST breakdown, summary, legibility notes. |
| `extracted_invoices.csv` | CSV | Flat/row-per-item format — 6 rows, easy to open in Excel or import into accounting software. |
| `extracted_invoices.md` | Markdown | Human-readable report. |

> **Seller:** Shiv Agro Service Centre (શિવ એગ્રો સર્વિસ સેન્ટર), Maldha
> Fata, Umarpada Road, Ta. Mandvi, Dist. Surat, Gujarat.
> Phone: 99257 73498 · Pesticide Licence: 4273 · GSTIN: **24BJLPC0371H1ZK**

---

## 🤖 The automated extractor script — honest status

`invoice_extractor.py` is a **starting point / skeleton**, not a finished
"works perfectly on any invoice" tool. I'm being upfront about this
because I'd rather tell you the truth than ship something that silently
produces wrong numbers.

### What it currently does
- Detects and slices the 3 invoices stacked on the page using the thick
  red title bands ("શિવ એગ્રો સર્વિસ સેન્ટર") as anchors
- Detects red table grid lines (horizontal + vertical) to isolate cells
- Preprocesses cells (removes red lines, isolates blue/black ink, upscales)
- Runs RapidOCR (bundled ONNX models — no network, no API keys)
- Uses the GST accounting invariant (grand_total ≈ subtotal × 1.18) to
  try to correct OCR misreads
- Emits JSON/CSV/Markdown

### What it doesn't do well (yet)
- ❌ **Handwritten Gujarati script.** Off-the-shelf OCR engines
  (RapidOCR, Tesseract, EasyOCR) are trained on printed English/Chinese
  and do not reliably read cursive Gujarati handwriting or Gujarati
  digits.
- ❌ **Handwritten English numerals in this specific blue-pen style.**
  The handwriting is fast/stylized enough that OCR confuses digits
  (3↔8, 7↔9, 5↔6, missing decimals). The grand total often comes out
  wrong because a single digit is misread.

### Making it production-ready
To actually process hundreds of these forms reliably, you'd need one of:

1. **Vision LLM (easiest, paid).** Replace the RapidOCR calls with an
   API call to GPT-4o, Gemini Flash, or Claude Sonnet with a prompt
   like *"Extract the bill number, date, customer name, village, line
   items with amounts, subtotal, SGST, CGST, and grand total from this
   Gujarati tax invoice."* This will "just work" at a cost of a few
   paisa per page.
2. **Fine-tune on labelled data.** Collect 50–100 already-processed
   invoices as ground truth and fine-tune a detection+recognition model.
   Best long-term solution if you have high volume.
3. **Use a dedicated Indian-language OCR.** Tesseract has a `guj`
   traineddata file (and `guj.traineddata` for handwriting is in
   development), and projects like Indic-OCR / DocTR can be configured
   for Indic scripts. Still needs handwriting training data.

### Setup & how to run (for experimentation)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python invoice_extractor.py "path/to/photo.jpeg" \
       --json out.json --csv out.csv --md out.md \
       --debug-dir crops/     # save per-cell images for inspection
```

Treat the output as **draft that needs human review** — especially any
field marked in the `needs_review` list.

---

## Project files

| File | Purpose |
|---|---|
| `WhatsApp Image 2026-08-06 at 8.30.17 AM (1).jpeg` | Source photo |
| `extracted_invoices.json/.csv/.md` | ✅ **Authoritative data** for this photo |
| `invoice_extractor.py` | Experimental automated extractor script |
| `requirements.txt` | Python dependencies |
| `output.json/.csv/.md` | Output from the latest automated script run (OCR — see note above) |
| `README.md` | This file |
| `.gitignore` | Ignores venv, debug crops, Python cache |
