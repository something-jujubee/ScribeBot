import os
import base64
import asyncio
import logging
import tempfile
import subprocess
import shutil
import requests

logger = logging.getLogger(__name__)

from utils.ollama_client import MODEL_NAME

OLLAMA_URL = "http://172.17.0.1:11434/api/generate"
# OCR is a vision call — must use the same model as all other ScribeBot vision
# (gemma4:31b-cloud). Imported from ollama_client so it can never drift.
OCR_MODEL = MODEL_NAME
OCR_PROMPT = (
    "Extract ALL text from this image. Preserve the original language — "
    "do not translate. Output only the text content, no commentary or analysis."
)


# ── Sync helpers (run via asyncio.to_thread) ──────────────────────────

def _ocr_single_image(image_path: str) -> str:
    """OCR one image via Ollama vision. Called in a thread."""
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()

    payload = {
        "model": OCR_MODEL,
        "prompt": OCR_PROMPT,
        "images": [b64],
        "stream": False,
    }

    size_mb = os.path.getsize(image_path) / (1024 * 1024)
    if size_mb > 5:
        logger.warning(f"Large image ({size_mb:.1f} MB) — OCR may be slow")

    r = requests.post(OLLAMA_URL, json=payload, timeout=180)
    r.raise_for_status()
    return r.json().get("response", "").strip()


def _ocr_pdf_sync(pdf_path: str) -> str:
    """Convert PDF pages to PNG, OCR each, return combined text."""
    temp_dir = tempfile.mkdtemp()
    try:
        # Convert each page to a PNG at 200 DPI
        logger.info(f"Converting PDF to images: {pdf_path}")
        result = subprocess.run(
            ["pdftoppm", "-png", "-r", "200", pdf_path,
             os.path.join(temp_dir, "page")],
            capture_output=True, text=True, timeout=120,
        )
        if result.returncode != 0:
            logger.error(f"pdftoppm failed: {result.stderr}")
            return f"[PDF conversion failed: {result.stderr[:300]}]"

        pages = sorted(
            os.path.join(temp_dir, f)
            for f in os.listdir(temp_dir)
            if f.endswith(".png")
        )
        if not pages:
            return "[PDF appears to have no pages]"

        texts = []
        for i, page_path in enumerate(pages, 1):
            logger.info(f"OCR-ing page {i}/{len(pages)}")
            text = _ocr_single_image(page_path)
            texts.append(f"--- Page {i} ---\n{text}")

        return "\n\n".join(texts)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


# ── Public async API ──────────────────────────────────────────────────

async def ocr_image(image_path: str) -> str:
    """OCR a single image. Returns extracted text."""
    return await asyncio.to_thread(_ocr_single_image, image_path)


async def ocr_pdf(pdf_path: str) -> str:
    """Convert PDF to images and OCR each page. Returns combined text."""
    return await asyncio.to_thread(_ocr_pdf_sync, pdf_path)