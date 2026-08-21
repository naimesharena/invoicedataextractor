# Shiv Agro Service Centre — Invoice Data Extractor

Extracts structured data from photos of the Gujarati *Tax Invoice / Cash-Credit Memo* book used by **Shiv Agro Service Centre** (Maldha Fata, Umarpada Road, Ta. Mandvi, Dist. Surat, Gujarat · GSTIN **24BJLPC0371H1ZK** · Phone 99257 73498 · Licence 4273).

---

## 📊 Already-extracted data (from the provided photo)

The file `WhatsApp Image 2026-08-06 at 8.30.17 AM (1).jpeg` has been
visually transcribed and verified. All three GST totals reconcile
exactly (subtotal × 1.18 = grand total):

| Bill # | Date       | Customer           | Village  | Subtotal   | SGST 9% | CGST 9% | **Grand Total** |
|--------|------------|--------------------|----------|------------|---------|---------|-----------------|
| 100    | 02/07/2026 | Vanabhai Chaudhary | Phulwada | ₹ 6,440.68 | 579.66  | 579.66  | **₹ 7,600**     |
| 101    | 03/09/2026 | Ramsinh            | Phulwada | ₹ 7,627.12 | 686.44  | 686.44  | **₹ 9,000**     |
| 102    | 03/09/2026 | Anil Patel         | Malva    | ₹ 5,084.76 | 457.62  | 457.62  | **₹ 6,000**     |
|        |            |                    | **TOTAL** | **₹ 19,152.56** | **₹ 1,723.72** | **₹ 1,723.72** | **₹ 22,600** |

These are in:

| File | Format |
|---|---|
| `extracted_invoices.json` | Full structured data (seller, all 3 invoices, line items, GST breakdown, notes) |
| `extracted_invoices.csv`  | Flat row-per-line-item CSV, Excel/accounting-friendly |
| `extracted_invoices.md`   | Human-readable Markdown report |

---

## 🤖 Extracting *new* invoice photos — free LLM (recommended)

Off-the-shelf OCR engines (Tesseract, EasyOCR, RapidOCR) do **not**
reliably read cursive Gujarati handwriting. The most practical
"just works" free solution today is **Google's Gemini 2.0 Flash**
via its public API — it understands multilingual handwriting (including
Gujarati), supports image input natively, and has a permanently free
tier that is more than enough for this use case.

### 🆓 Option 1: Gemini 2.0 Flash (free, cloud, best accuracy)

1. Get a **free** API key from https://aistudio.google.com/apikey
   (Google account required, no credit card, no billing). The free
   tier allows **15 requests/minute, 1,000,000 tokens/month** — enough
   to process hundreds of invoice pages per month.
2. Install dependencies:
   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Run:
   ```bash
   export GEMINI_API_KEY="your-key-here"
   python invoice_extractor.py "photo.jpeg" --llm gemini \
          --json out.json --csv out.csv --md out.md
   ```
   Or pass the key directly: `--api-key YOUR_KEY`.

That's it. Gemini 2.0 Flash will read the Gujarati handwriting, parse
line items, enforce the GST arithmetic check, and return clean
structured JSON.

### 🆓 Option 2: Ollama (free, 100% local, no internet)

1. Install Ollama from https://ollama.com (Windows / macOS / Linux).
2. Pull a vision-capable model:
   ```bash
   ollama pull llama3.2-vision     # 2B params, fast, decent
   # or
   ollama pull moondream            # tiny, very fast, less accurate
   ```
3. Make sure the Ollama service is running (`http://localhost:11434`).
4. Run:
   ```bash
   python invoice_extractor.py "photo.jpeg" --llm ollama \
          --model llama3.2-vision \
          --json out.json --csv out.csv --md out.md
   ```
Caveat: Gujarati-handwriting accuracy of local vision models is
hit-or-miss today. Llama 3.2-Vision will often get the numbers right
but may hallucinate names; for production use, Gemini's free tier is
more reliable.

### 🆓 Option 3: Bring your own endpoint

```bash
python invoice_extractor.py "photo.jpeg" --llm custom \
       --endpoint-url https://your-server/extract \
       --api-key YOUR_TOKEN
```
The endpoint should accept `{"prompt": ..., "image_b64": ..., "format": "json"}`
and return the same JSON schema shown in `llm_extract.py`.

### ⚙️ Option 4: Template + OCR only (no LLM, no network)

```bash
python invoice_extractor.py "photo.jpeg" \
       --json out.json --csv out.csv --md out.md \
       --debug-dir crops/
```
This slices the page into individual invoices, detects the red table
grid, isolates blue-ink cells, runs RapidOCR, and uses the GST
invariant to guess totals. Treat output as **draft that needs human
review** — numbers and names are frequently wrong with Gujarati
handwriting.

---

## Files in this repo

| File | Purpose |
|---|---|
| `WhatsApp Image 2026-08-06 at 8.30.17 AM (1).jpeg` | Original photo |
| `extracted_invoices.{json,csv,md}` | ✅ Verified data for the supplied photo |
| `invoice_extractor.py` | CLI tool: slices pages → extracts via LLM or OCR → writes JSON/CSV/MD |
| `llm_extract.py` | Vision-LLM backends (Gemini free, Ollama local, custom endpoint) |
| `requirements.txt` | Python dependencies |
| `README.md` | This file |
| `.gitignore` | Ignores `.venv`, debug crops, `__pycache__`, run outputs |

## CLI reference

```
python invoice_extractor.py IMAGE [--json PATH] [--csv PATH] [--md PATH]
                              [--debug-dir DIR]
                              [--llm {gemini,ollama,custom}]
                              [--api-key KEY]
                              [--llm-model MODEL]
                              [--endpoint-url URL]
```

Run `python llm_extract.py --help` for the standalone LLM-only tool.

## JSON output schema

```jsonc
{
  "invoices": [
    {
      "bill_no": 100,
      "date": "02/07/2026",
      "customer_name_gujarati": "વનાભાઈ ચૌધરી",
      "customer_name_latin_best_guess": "Vanabhai Chaudhary",
      "village_gujarati": "ફુલવાડા",
      "village_latin_best_guess": "Phulwada",
      "line_items": [
        {
          "product_name_gujarati": "જોરી",
          "product_name_latin_best_guess": "Jori (pesticide)",
          "packing": "250ml",
          "quantity_pieces": 7,
          "rate_per_kg_or_l": 400,
          "amount_inr": 3050.85
        }
      ],
      "subtotal_inr": 6440.68,
      "sgst_inr": 579.66,
      "cgst_inr": 579.66,
      "grand_total_inr": 7600.00
    }
  ]
}
```
