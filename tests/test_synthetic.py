#!/usr/bin/env python3
"""
End-to-end sanity test: generate a clean invoice image, run the extractor
on it, and check that every field is parsed correctly.  Run from the repo
root:

    .venv/bin/python tests/test_synthetic.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import extract_invoices as ei  # noqa: E402


def make_invoice_image(path: str) -> None:
    """Render a simple English tax invoice with PIL (if available)."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        print("Pillow not installed; skipping image generation")
        sys.exit(0)

    img = Image.new("RGB", (900, 600), "white")
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
        big = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26)
    except Exception:
        font = big = ImageFont.load_default()

    lines = [
        ("Shree Trading Co.", big),
        ("TAX INVOICE", big),
        ("Bill No: 4521", font),
        ("Date: 15/03/2026", font),
        ("GSTIN: 24ABCDE1234F1Z5", font),
        ("Mob: 9876543210", font),
        ("", font),
        ("Item A", font),
        ("Item B", font),
        ("Item C", font),
        ("", font),
        ("SGST 9%  45.00", font),
        ("CGST 9%  45.00", font),
        ("Grand Total  Rs 545.00", font),
    ]
    y = 20
    for text, f in lines:
        d.text((40, y), text, fill="black", font=f)
        y += 34
    img.save(path)


def main() -> int:
    path = "/tmp/synth_invoice_test.png"
    make_invoice_image(path)

    result = ei.extract(path)
    invs = result["invoices"]
    assert len(invs) == 1, f"expected 1 invoice, got {len(invs)}"

    inv = invs[0]
    checks = [
        ("bill_no", inv["bill_no"], "4521"),
        ("date", inv["date"]["value"] if inv["date"] else None, "2026-03-15"),
        ("gstin", inv["gstin"], "24ABCDE1234F1Z5"),
        ("seller_mobile", inv["seller_mobile"], "9876543210"),
        ("sgst amount", inv["sgst"]["amount"] if inv["sgst"] else None, 45.0),
        ("cgst amount", inv["cgst"]["amount"] if inv["cgst"] else None, 45.0),
        ("grand total", inv["grand_total"]["amount"] if inv["grand_total"] else None, 545.0),
    ]
    failed = False
    for name, got, want in checks:
        ok = got == want
        failed |= not ok
        print(f"{'OK ' if ok else 'FAIL'}  {name:<14} got={got!r} want={want!r}")

    # item amounts appear only for rows with right-aligned amounts; a clean
    # single-column layout has none, which is fine — but items must exist
    # as rows in raw_ocr
    assert any(l["text"] == "Item A" for l in inv["raw_ocr"])

    print("\nPASS" if not failed else "\nFAIL")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
