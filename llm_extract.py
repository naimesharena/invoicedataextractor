#!/usr/bin/env python3
"""
Vision-LLM based invoice extraction (free options).

Supported backends:
  1. "gemini"  — Google Gemini 2.0 Flash (FREE tier, 15 req/min, 1M tokens/mo).
                 Get an API key from https://aistudio.google.com/apikey
                 (no credit card required; free for non-commercial use).
                 Best multilingual+handwriting quality of the free options.
  2. "ollama"  — Local models via Ollama (100% free, runs on your machine).
                 Install from https://ollama.com then run:
                    ollama pull llama3.2-vision   (2B, fast)
                    ollama pull moondream          (tiny, fastest)
                 Gujarati handwriting support varies by model.
  3. "custom"  — Bring-your-own endpoint that accepts image+prompt and
                 returns JSON. Set EXTRACTOR_LLM_URL and (optionally)
                 EXTRACTOR_LLM_KEY.

Usage (standalone):
    python llm_extract.py "invoice.jpeg" --backend gemini --api-key YOUR_KEY
    python llm_extract.py "invoice.jpeg" --backend ollama --model llama3.2-vision

Or from within invoice_extractor.py:
    python invoice_extractor.py "invoice.jpeg" --llm gemini --api-key YOUR_KEY
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from pathlib import Path
from typing import Optional


PROMPT = """You are a data-entry assistant for an Indian agro-inputs shop called
Shiv Agro Service Centre (GSTIN: 24BJLPC0371H1ZK). The shop uses pre-printed
Gujarati "Tax Invoice / Cash-Credit Memo" books where the shopkeeper writes
values in blue ballpoint. The image may contain ONE OR MORE invoices stacked
vertically (3 per page in the standard book).

For EVERY invoice visible in the image, extract exactly the following JSON:
{
  "invoices": [
    {
      "bill_no": <integer, e.g. 100>,
      "date": "DD/MM/YYYY",
      "customer_name_gujarati": "<original Gujarati script>",
      "customer_name_latin_best_guess": "<your best romanization>",
      "village_gujarati": "<original Gujarati script>",
      "village_latin_best_guess": "<romanized>",
      "line_items": [
        {
          "product_name_gujarati": "...",
          "product_name_latin_best_guess": "...",
          "packing": "<package size e.g. 50ml, 100gm, 250ml, 1kg>",
          "quantity_pieces": <integer>,
          "rate_per_kg_or_l": <number printed in the rate column, may be 100/200/400>,
          "amount_inr": <number from the far-right total column>
        }
      ],
      "subtotal_inr": <number — sum of item amounts, above the SGST line>,
      "sgst_inr": <number — the SGST value, 9% of subtotal>,
      "cgst_inr": <number — the CGST value, 9% of subtotal>,
      "grand_total_inr": <number — the large bottom total, usually a whole rupee amount>
    }
  ]
}

Rules:
- Read the FAR-RIGHT column (કુલ કિંમત રા. = total amount) very carefully for
  each item. The digits are in Gujarati-style handwriting but are Arabic
  numerals (0-9) with a decimal point for the paise.
- The shopkeeper sometimes underlines totals with a horizontal pen stroke;
  do NOT confuse the line with a digit "1" or "7".
- Always verify arithmetic: sum(line_items.amount_inr) should equal
  subtotal_inr, and subtotal_inr * 1.18 should equal grand_total_inr
  (allowing ±1 rupee rounding). If they disagree, re-read carefully and
  correct.
- If a field is completely unreadable, use null.
- Return ONLY the JSON object. No markdown, no commentary, no code fences.
"""


def _encode_image_b64(path: str | Path) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


# ---------------------------------------------------------------------------
# Backend: Gemini (free)
# ---------------------------------------------------------------------------
def extract_with_gemini(image_path: str | Path, api_key: str,
                        model: str = "gemini-2.0-flash") -> dict:
    import google.generativeai as genai
    genai.configure(api_key=api_key)
    model_obj = genai.GenerativeModel(
        model,
        generation_config={
            "response_mime_type": "application/json",
            "temperature": 0.0,
        },
    )
    import PIL.Image
    img = PIL.Image.open(image_path)
    resp = model_obj.generate_content([PROMPT, img])
    # Gemini returns a JSON string when response_mime_type is set
    txt = resp.text
    # Sometimes it still wraps in ```json ... ``` fences; strip them
    txt = txt.strip()
    if txt.startswith("```"):
        txt = txt.strip("`")
        if txt.lower().startswith("json"):
            txt = txt[4:].strip()
    return json.loads(txt)


# ---------------------------------------------------------------------------
# Backend: Ollama (local, free)
# ---------------------------------------------------------------------------
def extract_with_ollama(image_path: str | Path,
                        model: str = "llama3.2-vision",
                        ollama_host: Optional[str] = None) -> dict:
    import requests
    host = ollama_host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    b64 = _encode_image_b64(image_path)
    payload = {
        "model": model,
        "messages": [
            {"role": "user", "content": PROMPT, "images": [b64]},
        ],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.0},
    }
    r = requests.post(f"{host}/api/chat", json=payload, timeout=180)
    r.raise_for_status()
    data = r.json()
    content = data.get("message", {}).get("content", "")
    content = content.strip()
    if content.startswith("```"):
        content = content.strip("`")
        if content.lower().startswith("json"):
            content = content[4:].strip()
    return json.loads(content)


# ---------------------------------------------------------------------------
# Backend: custom endpoint
# ---------------------------------------------------------------------------
def extract_with_custom(image_path: str | Path, url: str,
                        api_key: Optional[str] = None) -> dict:
    import requests
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    b64 = _encode_image_b64(image_path)
    payload = {
        "prompt": PROMPT,
        "image_b64": b64,
        "temperature": 0.0,
        "format": "json",
    }
    r = requests.post(url, headers=headers, json=payload, timeout=180)
    r.raise_for_status()
    return r.json()


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------
def extract_with_llm(image_path: str | Path, backend: str = "gemini",
                     api_key: Optional[str] = None,
                     model: Optional[str] = None,
                     endpoint_url: Optional[str] = None) -> dict:
    if backend == "gemini":
        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            sys.exit("ERROR: Gemini backend needs --api-key or GEMINI_API_KEY env var. "
                     "Get a free key at https://aistudio.google.com/apikey")
        return extract_with_gemini(image_path, key, model or "gemini-2.0-flash")
    if backend == "ollama":
        return extract_with_ollama(image_path, model or "llama3.2-vision")
    if backend == "custom":
        if not endpoint_url:
            sys.exit("ERROR: custom backend needs --endpoint-url")
        return extract_with_custom(image_path, endpoint_url, api_key)
    sys.exit(f"ERROR: unknown backend '{backend}'. Use gemini|ollama|custom.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Extract Shiv Agro invoice data using a vision LLM (free options)")
    ap.add_argument("image", help="Path to invoice photo (jpg/png)")
    ap.add_argument("--backend", default="gemini", choices=["gemini", "ollama", "custom"],
                    help="LLM backend (default: gemini — free tier)")
    ap.add_argument("--api-key", help="API key (for gemini or custom endpoint). "
                    "Can also set GEMINI_API_KEY env var.")
    ap.add_argument("--model", help="Model name override (e.g. gemini-2.0-flash, llama3.2-vision)")
    ap.add_argument("--endpoint-url", help="URL for custom backend")
    ap.add_argument("--json-out", help="Save JSON result to this path")
    args = ap.parse_args()

    print(f"[*] Extracting with backend={args.backend} ...", file=sys.stderr)
    result = extract_with_llm(args.image, backend=args.backend, api_key=args.api_key,
                              model=args.model, endpoint_url=args.endpoint_url)
    invs = result.get("invoices", [])
    print(f"[*] Found {len(invs)} invoice(s).", file=sys.stderr)
    for inv in invs:
        print(f"    Bill #{inv.get('bill_no')}  {inv.get('date','')}  "
              f"total=₹{inv.get('grand_total_inr','')}  "
              f"customer={inv.get('customer_name_latin_best_guess','')}",
              file=sys.stderr)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result, indent=2, ensure_ascii=False),
                                        encoding="utf-8")
        print(f"[*] Wrote {args.json_out}", file=sys.stderr)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
