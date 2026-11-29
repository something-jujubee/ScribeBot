"""
DEPRECATED — Ollama was removed from ScribeBot on 2026-11-17
(Ollama cloud credits exhausted + free OpenRouter tier rate-limiting).

This shim keeps old imports working; everything now lives in
utils/openrouter_client.py. Delete this file once no importers remain.
"""
import warnings

from utils.openrouter_client import (  # noqa: F401
    MODEL_NAME,
    MODEL_CHAIN,
    summarize_text,
    summarize_article,
    summarize_chunk,
    consolidate_summaries,
    extract_tags,
    generate_title,
    select_key_frames,
    describe_image,
    classify_category,
    generate_sync,
)

warnings.warn(
    "utils.ollama_client is deprecated — import utils.openrouter_client instead",
    DeprecationWarning,
    stacklevel=2,
)
