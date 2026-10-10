import asyncio
import requests
import json
import base64
import logging
import os
import re

logger = logging.getLogger(__name__)

OLLAMA_HOST = "http://172.17.0.1:11434"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL_NAME = "gemma4:31b-cloud"


def _env_chain(name: str, default: str) -> list:
    return [m.strip() for m in os.getenv(name, default).split(",") if m.strip()]


MODEL_CHAIN = _env_chain("LLM_MODEL_CHAIN", "gemma4:31b-cloud,gpt-oss:20b-cloud")
VISION_MODEL_CHAIN = _env_chain("VISION_MODEL_CHAIN", "gemma4:31b-cloud")
OPENROUTER_MODEL_CHAIN = _env_chain(
    "OPENROUTER_MODEL_CHAIN",
    "google/gemma-4-31b-it:free,google/gemma-4-26b-a4b-it:free",
)

CHARS_PER_TOKEN = 3
CHUNK_MAX_TOKENS = 64_000
CONSOLIDATE_MAX_TOKENS = 128_000


def _count_tokens_approx(text: str) -> int:
    """Conservative token estimate."""
    return len(text) // CHARS_PER_TOKEN


def _batch_text(text: str, max_tokens: int) -> list:
    """Split text into chunks each under max_tokens."""
    max_chars = max_tokens * CHARS_PER_TOKEN
    if len(text) <= max_chars:
        return [text]

    paragraphs = text.split("\n\n")
    batches = []
    current = ""

    def _flush():
        nonlocal current
        if current:
            batches.append(current.strip())
            current = ""

    for para in paragraphs:
        if len(para) > max_chars:
            _flush()
            sentences = re.split(r'(?<=[.!?])\s+', para)
            for sent in sentences:
                if len(sent) > max_chars:
                    _flush()
                    for i in range(0, len(sent), max_chars):
                        batches.append(sent[i:i + max_chars])
                elif len(current) + len(sent) + 1 > max_chars:
                    _flush()
                    current = sent
                else:
                    current = (current + " " + sent).strip() if current else sent
            continue

        test = (current + "\n\n" + para).strip() if current else para
        if len(test) <= max_chars:
            current = test
        else:
            _flush()
            current = para

    _flush()
    return batches


def _ollama_generate_sync(model: str, payload: dict, timeout: int) -> str:
    body = dict(payload)
    body["model"] = model
    resp = requests.post(f"{OLLAMA_HOST}/api/generate", json=body, timeout=timeout, stream=False)
    resp.raise_for_status()
    text = resp.json().get("response", "").strip()
    if not text:
        raise RuntimeError(f"empty response from {model}")
    return text


def _openrouter_generate_sync(payload: dict, timeout: int) -> str:
    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY not set")

    content = [{"type": "text", "text": payload.get("prompt", "")}]
    for img_b64 in payload.get("images") or []:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
        })

    last_err = None
    for model in OPENROUTER_MODEL_CHAIN:
        try:
            resp = requests.post(
                OPENROUTER_URL,
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": content}],
                    "max_tokens": 4096,
                    "temperature": 0.3,
                },
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                timeout=timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            if data.get("error"):
                raise RuntimeError(str(data["error"]))
            text = (data["choices"][0]["message"]["content"] or "").strip()
            if not text:
                raise RuntimeError(f"empty response from {model}")
            return text
        except Exception as e:  # includes OpenRouter 429 upstream rate limits
            last_err = e
            logger.warning(f"OpenRouter {model} failed: {e}")
    raise RuntimeError(f"OpenRouter fallback failed: {last_err}")


CATEGORIES = ["fitness", "ai", "recipe", "dining", "tech", "misc"]
CATEGORY_FALLBACK = "misc"


def _call_generate_sync(payload: dict, timeout: int = 120) -> str:
    """Try each Ollama model in the chain, then OpenRouter. Raises if all fail."""
    images = payload.get("images") or []
    chain = VISION_MODEL_CHAIN if images else MODEL_CHAIN
    last_err = None
    for model in chain:
        try:
            return _ollama_generate_sync(model, payload, timeout)
        except Exception as e:
            last_err = e
            logger.warning(f"Ollama {model} failed: {e}")
    if os.getenv("OPENROUTER_API_KEY", "").strip():
        try:
            return _openrouter_generate_sync(payload, timeout)
        except Exception as e:
            last_err = e
    raise RuntimeError(f"all LLM providers failed: {last_err}")


async def _call_generate(payload: dict, timeout: int = 120) -> str:
    """Non-blocking wrapper for Ollama /api/generate."""
    return await asyncio.to_thread(_call_generate_sync, payload, timeout)


async def _summarize_text(text: str, instructions: str, frame_paths=None, timeout: int = 180) -> str:
    """Base summarization call with optional vision frames."""
    payload = {
        "model": MODEL_NAME,
        "prompt": instructions + f"\n\n{text}",
        "stream": False,
    }

    if frame_paths:
        images_b64 = []
        for path in frame_paths:
            with open(path, "rb") as f:
                images_b64.append(base64.b64encode(f.read()).decode())
        payload["images"] = images_b64

    return await _call_generate(payload, timeout=timeout)


async def summarize_text(text: str, frame_paths=None) -> str:
    """Token-aware summary of a transcript."""
    instructions = (
        "You are a helpful assistant that summarizes video content. "
        "Below is a transcript. Provide a detailed, well-organized summary. "
        "Include key points, timestamps if mentioned, notable quotes, and important context. "
        "Do not add a generic persona. Summarize the actual content.\n\nTranscript:"
    )

    tok = _count_tokens_approx(text)
    if tok <= CHUNK_MAX_TOKENS:
        return await _summarize_text(text, instructions, frame_paths=frame_paths)

    batches = _batch_text(text, CHUNK_MAX_TOKENS)
    batch_summaries = []
    for i, batch in enumerate(batches, 1):
        logger.info(f"summarize_text batch {i}/{len(batches)}: ~{_count_tokens_approx(batch)} tokens")
        bs = await _summarize_text(
            batch,
            f"You are summarizing part {i}/{len(batches)} of a longer transcript. "
            "Provide a detailed summary of this section only.\n\nTranscript:",
            frame_paths=None,
        )
        batch_summaries.append(bs)

    consolidated = "\n\n".join(
        f"--- Part {i} ---\n{s}" for i, s in enumerate(batch_summaries, 1)
    )
    return await _summarize_text(
        consolidated,
        "You are a senior editor. Below are summaries of parts of a longer transcript. "
        "Produce ONE final, coherent, well-organized summary. Do not reference 'parts'. "
        "Make it read like a single cohesive article.\n\nSummaries:",
        frame_paths=frame_paths,
    )


async def extract_tags(title: str, summary: str) -> str:
    """Ask Ollama for content-aware hashtags."""
    safe_summary = summary[:9000]
    prompt = (
        "You are a helpful tagging assistant. Based on the following video title and summary, "
        "suggest 3 to 5 relevant content-aware hashtags. Use broad categories like #travel, #self-help, "
        "#food, #tech, #finance, #health, #productivity, #history, #science, etc. "
        "Return ONLY a space-separated list of hashtags prefixed with #. "
        "No extra explanatory text.\n\n"
        f"Title: {title}\n\nSummary:\n{safe_summary}"
    )
    response = await _call_generate({"model": MODEL_NAME, "prompt": prompt, "stream": False})
    raw = response.strip()
    tags = re.findall(r'#\w+(?:[-]\w+)*', raw)
    if not tags:
        return "#video-note #scribe"
    return " ".join(tags)


async def generate_title(summary: str) -> str:
    """Ask Ollama for a concise 5-8 word title."""
    safe_summary = summary[:16000]
    prompt = (
        "You are a helpful title-generation assistant. Based on the following video summary, "
        "create a concise, descriptive title in 5 to 8 words. Capture the main topic. "
        "Return ONLY the title text. No quotes, no explanations, no markdown formatting.\n\n"
        f"Summary:\n{safe_summary}"
    )
    response = await _call_generate({"model": MODEL_NAME, "prompt": prompt, "stream": False})
    return response.strip().strip('"').strip("'")


async def summarize_article(text: str, source_type: str = "article", title: str = "") -> str:
    """Token-aware article summarization."""
    if source_type == "reddit":
        instructions = (
            "You are a helpful assistant that summarizes Reddit threads. "
            "Below is a Reddit post plus top comments. Provide a concise but detailed summary:\n"
            "1. What is the main topic/question being discussed?\n"
            "2. What are the key points from the original post?\n"
            "3. What are the most insightful or upvoted community responses?\n"
            "4. Any notable quotes, data, or references mentioned?\n"
            "Do not add a generic persona. Summarize the actual content.\n\n"
        )
    else:
        instructions = (
            "You are a helpful assistant that summarizes web articles. "
            "Below is the article text. Provide a detailed, well-organized summary:\n"
            "1. Main topic / headline takeaway\n"
            "2. Key arguments, facts, or data points\n"
            "3. Notable quotes or specific details\n"
            "4. Conclusions or calls to action\n"
            "Do not add a generic persona. Summarize the actual content.\n\n"
        )

    if title:
        instructions += f"Title: {title}\n\n"

    tok = _count_tokens_approx(text)
    if tok <= CHUNK_MAX_TOKENS:
        payload = {
            "model": MODEL_NAME,
            "prompt": instructions + f"Content:\n{text}",
            "stream": False,
        }
        return await _call_generate(payload)

    batches = _batch_text(text, CHUNK_MAX_TOKENS)
    batch_summaries = []
    for i, batch in enumerate(batches, 1):
        logger.info(f"summarize_article batch {i}/{len(batches)}: ~{_count_tokens_approx(batch)} tokens")
        payload = {
            "model": MODEL_NAME,
            "prompt": instructions + f"Content (part {i}/{len(batches)}):\n{batch}",
            "stream": False,
        }
        batch_summaries.append(await _call_generate(payload))

    consolidated = "\n\n".join(
        f"--- Part {i} ---\n{s}" for i, s in enumerate(batch_summaries, 1)
    )
    final_payload = {
        "model": MODEL_NAME,
        "prompt": (
            "You are a senior editor. Below are summaries of parts of a longer article. "
            "Produce ONE final, coherent, well-organized summary.\n\n" + consolidated
        ),
        "stream": False,
    }
    return await _call_generate(final_payload)


async def select_key_frames(frame_paths: list, max_select: int = 3) -> list:
    """Use Ollama vision to pick the most informative frames."""
    if len(frame_paths) <= max_select:
        return frame_paths

    prompt_parts = [
        "You are analyzing frames extracted from a short video.",
        f"There are {len(frame_paths)} frames. Select up to {max_select} most informative frames.",
        "Prioritize frames with:",
        "1. Text/slides/UI on screen (NOT subtitles)",
        "2. Demonstrations of tangible objects, screens, locations",
        "3. Charts, maps, diagrams, infographics",
        "Avoid plain talking-head shots.",
        "Return ONLY the frame numbers as a comma-separated list (1-indexed). "
        "Example: '1, 5, 8'. If none are informative, return 'NONE'."
    ]

    images_b64 = []
    for path in frame_paths:
        with open(path, "rb") as f:
            images_b64.append(base64.b64encode(f.read()).decode())

    payload = {
        "model": MODEL_NAME,
        "prompt": "\n".join(prompt_parts),
        "images": images_b64,
        "stream": False,
    }

    try:
        resp = await _call_generate(payload, timeout=120)
        raw = resp.strip()
    except Exception as e:
        logger.warning(f"Ollama vision selection failed: {e}. Returning all frames.")
        return frame_paths[:max_select]

    if raw.upper() == "NONE":
        return []

    numbers = re.findall(r'\b(\d+)\b', raw)
    selected = []
    for n in numbers:
        idx = int(n) - 1
        if 0 <= idx < len(frame_paths):
            selected.append(frame_paths[idx])
    return selected if selected else frame_paths[:max_select]


async def summarize_chunk(transcript: str, chunk_label: str, frame_path=None) -> dict:
    """Summarize a 5-minute chunk. Returns {'summary': str, 'title': str}."""
    instructions = (
        f"You are analyzing a segment of a longer video/audio. "
        f"Provide a detailed, well-organized summary of ONLY this segment. "
        f"Include key points, timestamps if mentioned, notable quotes, and important context. "
        f"Do not add a generic persona. Summarize the actual content.\n\n"
        f"Segment: {chunk_label}\n\nTranscript:"
    )

    tok = _count_tokens_approx(transcript)

    if tok <= CHUNK_MAX_TOKENS:
        summary = await _summarize_text(transcript, instructions, frame_paths=[frame_path] if frame_path else None)
    else:
        logger.info(f"summarize_chunk '{chunk_label}' exceeds limit ({tok} tokens). Batching...")
        batches = _batch_text(transcript, CHUNK_MAX_TOKENS)
        batch_summaries = []
        for i, batch in enumerate(batches, 1):
            batch_label = f"{chunk_label} part {i}/{len(batches)}"
            logger.info(f"  -> batch {i}/{len(batches)}: ~{_count_tokens_approx(batch)} tokens")
            bs = await _summarize_text(
                batch,
                f"You are summarizing {batch_label} of a longer segment. "
                f"Provide a detailed summary of this part only.\n\nTranscript:",
                frame_paths=None,
            )
            batch_summaries.append(bs)

        consolidated_batches = "\n\n".join(
            f"--- Part {i} ---\n{s}" for i, s in enumerate(batch_summaries, 1)
        )
        summary = await _summarize_text(
            consolidated_batches,
            f"You are a senior editor. Below are part-summaries of segment '{chunk_label}'. "
            f"Produce ONE final, coherent summary of this segment.\n\nSummaries:",
            frame_paths=[frame_path] if frame_path else None,
        )

    title_prompt = (
        "Create a concise 3-6 word title for this segment. Capture the main topic. "
        "Return ONLY the title text. No quotes, no explanations.\n\n"
        f"{summary[:4000]}"
    )
    mini_title = await _call_generate({"model": MODEL_NAME, "prompt": title_prompt, "stream": False})
    mini_title = mini_title.strip().strip('"').strip("'")

    return {"summary": summary, "title": mini_title}


async def consolidate_summaries(chunk_summaries: list, source_name: str) -> dict:
    """Token-aware consolidation of all chunk summaries."""
    parts = []
    for i, chunk in enumerate(chunk_summaries, 1):
        parts.append(f"--- CHUNK {i}: {chunk['title']} ---\n{chunk['summary']}\n")
    all_notes = "\n".join(parts)

    tok = _count_tokens_approx(all_notes)

    async def _do_consolidate(notes: str, label: str) -> str:
        consolidate_prompt = (
            "You are a senior editor consolidating notes from multiple segments of a longer video/audio. "
            "Below are segment-by-segment summaries. Produce ONE final, coherent, well-organized summary. "
            "Structure it with:\n"
            "1. Overall topic/theme\n"
            "2. Key points in logical order (chronological or thematic)\n"
            "3. Notable quotes, facts, or data\n"
            "4. Conclusions or takeaways\n"
            "Do not reference 'chunks' or 'segments' in the final output. "
            "Make it read like a single cohesive article.\n\n" + notes
        )
        return await _call_generate({"model": MODEL_NAME, "prompt": consolidate_prompt, "stream": False}, timeout=180)

    if tok <= CONSOLIDATE_MAX_TOKENS:
        final_summary = await _do_consolidate(all_notes, source_name)
    else:
        logger.info(f"consolidate_summaries exceeds limit ({tok} tokens). Tiered consolidation...")

        groups = []
        current_group = []
        current_chars = 0
        header_overhead = 60

        for part_text in parts:
            if current_chars + len(part_text) + header_overhead > CONSOLIDATE_MAX_TOKENS * CHARS_PER_TOKEN:
                if current_group:
                    groups.append("\n".join(current_group))
                current_group = [part_text]
                current_chars = len(part_text)
            else:
                current_group.append(part_text)
                current_chars += len(part_text) + header_overhead

        if current_group:
            groups.append("\n".join(current_group))

        logger.info(f"  -> Split into {len(groups)} groups for tiered consolidation")

        group_summaries = []
        for i, group in enumerate(groups, 1):
            group_label = f"{source_name} — Group {i}/{len(groups)}"
            logger.info(f"  -> Consolidating group {i}/{len(groups)}")
            gs = await _do_consolidate(group, group_label)
            group_summaries.append(gs)

        if len(group_summaries) > 1:
            second_parts = []
            for i, gs in enumerate(group_summaries, 1):
                second_parts.append(f"--- GROUP {i} ---\n{gs}\n")
            second_notes = "\n".join(second_parts)

            second_tok = _count_tokens_approx(second_notes)
            if second_tok <= CONSOLIDATE_MAX_TOKENS:
                final_summary = await _do_consolidate(second_notes, source_name)
            else:
                logger.warning(f"Even tier-2 notes exceed limit ({second_tok} tokens). Truncating.")
                truncated = second_notes[:CONSOLIDATE_MAX_TOKENS * CHARS_PER_TOKEN - 200]
                final_summary = await _do_consolidate(truncated, source_name)
        else:
            final_summary = group_summaries[0]

    title_prompt = (
        "Based on the following consolidated summary, create a concise, descriptive title in 5-8 words. "
        "Return ONLY the title text. No quotes, no explanations.\n\n"
        f"{final_summary[:16000]}"
    )
    final_title = await _call_generate({"model": MODEL_NAME, "prompt": title_prompt, "stream": False})
    final_title = final_title.strip().strip('"').strip("'")

    tags_prompt = (
        "Based on the following summary, suggest 3-5 relevant hashtags. "
        "Use broad categories like #travel, #self-help, #tech, #finance, etc. "
        "Return ONLY a space-separated list prefixed with #. No extra text.\n\n"
        f"{final_summary[:8000]}"
    )
    tags_raw = await _call_generate({"model": MODEL_NAME, "prompt": tags_prompt, "stream": False})
    tags_raw = tags_raw.strip()
    tags = re.findall(r'#\w+(?:[-]\w+)*', tags_raw)
    if not tags:
        tags = ["#video-note", "#scribe"]

    return {
        "summary": final_summary,
        "title": final_title,
        "tags": " ".join(tags),
    }


async def describe_image(image_path: str) -> str:
    """Vision-describe one image and extract visible text (Instagram photo/carousel posts)."""
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    prompt = (
        "Describe this Instagram image and extract ALL visible text verbatim "
        "(captions, on-screen text, labels, ingredients, product names, UI). "
        "Be concise but complete. Output plain text only, no markdown."
    )
    return await _call_generate(
        {"model": MODEL_NAME, "prompt": prompt, "images": [b64], "stream": False},
        timeout=180,
    )


async def classify_category(title: str, content: str) -> str:
    """Classify content into exactly one top-level category. Returns CATEGORY_FALLBACK on any failure."""
    prompt = (
        "Classify the following social-media content into exactly ONE category.\n"
        "Categories:\n"
        "- fitness: workouts, exercise, training, mobility, sports, health/nutrition advice\n"
        "- ai: AI, LLMs, machine learning, agents, prompts, model releases\n"
        "- recipe: cooking or baking instructions, ingredients, food preparation\n"
        "- dining: restaurants, cafes, food venues, stall/food reviews, places to eat\n"
        "- tech: gadgets, software, hardware, engineering, code, dev tools\n"
        "- misc: anything else\n"
        "Reply with ONLY the category word, lowercase, no punctuation.\n\n"
        f"Title: {title}\n\nContent:\n{content[:6000]}"
    )
    try:
        raw = await _call_generate(
            {"model": MODEL_NAME, "prompt": prompt, "stream": False}, timeout=90
        )
    except Exception as e:
        logger.warning(f"classify_category failed: {e}")
        return CATEGORY_FALLBACK
    word = re.sub(r"[^a-z]", "", raw.strip().lower().split()[0]) if raw.strip() else ""
    return word if word in CATEGORIES else CATEGORY_FALLBACK
