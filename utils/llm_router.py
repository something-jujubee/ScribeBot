"""
LLM provider — OpenRouter only (Ollama deprecated 2026-11-17).

All functions proxy to utils.openrouter_client.
"""
import os
import logging
from dotenv import load_dotenv

load_dotenv("config.env")  # idempotent

logger = logging.getLogger(__name__)

_PROVIDER_MODULE = None


def _resolve_provider():
    """Return openrouter module — cached after first call."""
    global _PROVIDER_MODULE
    if _PROVIDER_MODULE is not None:
        return _PROVIDER_MODULE

    import utils.openrouter_client as mod
    _PROVIDER_MODULE = mod
    logger.info("LLM provider initialised: openrouter")
    return mod


def get_provider() -> str:
    """Return the currently active provider name."""
    return "openrouter"


# ── Re-exported functions ──────────────────────────────────────────────

async def summarize_text(text: str, frame_paths=None) -> str:
    return await _resolve_provider().summarize_text(text, frame_paths)


async def summarize_article(text: str, source_type: str = "article", title: str = "") -> str:
    return await _resolve_provider().summarize_article(text, source_type, title)


async def generate_title(summary: str) -> str:
    return await _resolve_provider().generate_title(summary)


async def extract_tags(title: str, summary: str) -> str:
    return await _resolve_provider().extract_tags(title, summary)


async def select_key_frames(frame_paths: list, max_select: int = 3) -> list:
    return await _resolve_provider().select_key_frames(frame_paths, max_select)


async def summarize_chunk(transcript: str, chunk_label: str, frame_path=None) -> dict:
    return await _resolve_provider().summarize_chunk(transcript, chunk_label, frame_path)


async def consolidate_summaries(chunk_summaries: list, source_name: str) -> dict:
    return await _resolve_provider().consolidate_summaries(chunk_summaries, source_name)


async def classify_category(title: str, content: str) -> str:
    return await _resolve_provider().classify_category(title, content)


async def describe_image(image_path: str) -> str:
    return await _resolve_provider().describe_image(image_path)
