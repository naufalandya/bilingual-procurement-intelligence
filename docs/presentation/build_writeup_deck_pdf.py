"""
Build BUYAMIA Write-Up Aligned Presentation PDF (9 Slides, A4 Landscape)
from `buyamia-writeup-deck.html` and export PNG previews for visual QA.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import fitz
from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parents[2]
HTML_PATH = Path(__file__).resolve().parent / "buyamia-writeup-deck.html"
PDF_OUT = ROOT / "BUYAMIA-WriteUp-Presentation.pdf"
PREVIEW_DIR = Path(__file__).resolve().parent / "previews"


async def build() -> None:
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page(viewport={"width": 1123, "height": 794})
        await page.goto(HTML_PATH.as_uri(), wait_until="networkidle")
        await page.wait_for_function("window.__CHARTS_READY__ === true", timeout=15000)
        await page.evaluate("document.fonts.ready")
        await asyncio.sleep(0.8)

        tmp_pdf = ROOT / ".BUYAMIA-WriteUp-Presentation.tmp.pdf"
        await page.pdf(
            path=str(tmp_pdf),
            width="297mm",
            height="210mm",
            print_background=True,
            prefer_css_page_size=True,
            margin={"top": "0mm", "right": "0mm", "bottom": "0mm", "left": "0mm"},
        )
        await browser.close()

    tmp_pdf.replace(PDF_OUT)
    doc = fitz.open(PDF_OUT)
    print(f"Built PDF: {PDF_OUT} ({len(doc)} pages, {PDF_OUT.stat().st_size / 1024:.1f} KB)")
    for i, page_obj in enumerate(doc):
        pix = page_obj.get_pixmap(dpi=130)
        out_png = PREVIEW_DIR / f"writeup_slide_{i+1:02d}.png"
        pix.save(str(out_png))
    doc.close()
    print(f"Rendered {len(doc) if False else i+1} preview PNGs -> {PREVIEW_DIR}")


if __name__ == "__main__":
    asyncio.run(build())
