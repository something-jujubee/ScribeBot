import os
import shutil
import contextlib
import hashlib
import logging
import asyncio
import tempfile
import time
from functools import partial
from dotenv import load_dotenv
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup, BotCommand
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters, ContextTypes, CallbackQueryHandler

from utils.downloader import download_audio, download_video_lowres, download_video_original, download_mp3, fetch_instagram
from utils.frame_extractor import extract_frames
from utils.ai_agent import is_generic_title
from utils.llm_router import (
    summarize_text,
    summarize_article,
    generate_title,
    extract_tags,
    select_key_frames,
    summarize_chunk,
    consolidate_summaries,
    get_provider,
    classify_category,
    describe_image,
)
from utils.transcriber import async_transcribe as transcribe_audio
from utils.obsidian import save_as_html, save_webpage_as_html, save_uploaded_as_html, save_consolidated_chunks_html
from utils.rate_limiter import PROCESSING_LOCK, PROCESSING_STATUS, COOLDOWN_SECONDS, CURRENT_JOB, reset_job, start_job, update_job_step
from utils.job_queue import get_job_queue, JobSpec
from utils.scraper import is_media_url, is_instagram_url, scrape_url
from utils.framex import is_framex_url, build_plan as framex_build_plan, download as framex_download
from utils.segmenter import (
    get_media_duration,
    split_media_into_chunks,
    extract_chunk_frame,
    cleanup_chunks,
)
from utils.ocr import ocr_image, ocr_pdf
from aiohttp import web

# ── Load environment ───────────────────────────────────────────────
load_dotenv("config.env")

TG_TOKEN = os.getenv("TG_BOT_TOKEN")
OBSIDIAN_PATH = os.getenv("OBSIDIAN_PATH")
DOWNLOADS_PATH = os.getenv("DOWNLOADS_PATH")
COOKIES_FILE = os.getenv("COOKIES_FILE")
FRAMES_PATH = os.getenv("FRAMES_PATH", "/app/frames")
INBOX_PATH = os.getenv("INBOX_PATH", "/app/inbox")
RESEARCH_PATH = os.getenv("RESEARCH_PATH", "/app/obsidian/10_Personal/Research/")

job_queue = get_job_queue()

logger = logging.getLogger(__name__)

logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', level=logging.INFO
)
logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════════════
# Bot commands
# ════════════════════════════════════════════════════════════════════

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    provider = get_provider()
    await update.message.reply_text(
        "Hi! I'm ScribeBot 🎙️. Send me a YouTube, TikTok, IG link and "
        "I'll turn it into a rich HTML note with screenshots and transcription. ✍️\n\n"
        "You can also send me video, audio, or voice messages directly. "
        "Long files (\u003e5 min) are auto-split into segments for full context preservation.\n\n"
        "I can also scrape Reddit posts and news articles — send me any link!\n\n"
        f"Backend: OpenRouter / {provider} + faster-whisper (local transcription)"
    )


async def models_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    active = get_provider()
    msg = (
        f"🧠 Currently: Ollama / {active}\n"
        f"• ★ Mistral (local Ollama) — default\n"
    )


# ════════════════════════════════════════════════════════════════════
# Message / URL handler
# ════════════════════════════════════════════════════════════════════

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    url = update.message.text
    if not url.startswith("http"):
        await update.message.reply_text("Please send a valid URL.")
        return

    if is_framex_url(url):
        # Resolve in the background so more links can be pasted meanwhile.
        context.application.create_task(framex_offer(update.message, context, url))
        return

    h = _url_hash(url)
    is_media = is_media_url(url)
    is_ig = is_instagram_url(url)
    context.bot_data[h] = {"url": url, "is_media": is_media, "is_ig": is_ig}

    if is_ig:
        keyboard = InlineKeyboardMarkup([
            [InlineKeyboardButton("🎙️ Audio Summary", callback_data=f"mode_igaudio_{h}")],
            [InlineKeyboardButton("🖼️ Audio + Screenshot Summary", callback_data=f"mode_igshots_{h}")],
            [InlineKeyboardButton("📝 Transcript Only (raw)", callback_data=f"mode_igraw_{h}")],
            [InlineKeyboardButton("⬇️ Download Video (as-is)", callback_data=f"mode_dl_{h}")],
        ])
        msg = "📥 ScribeBot got the Instagram link! Choose processing mode:"
    elif is_media:
        keyboard = InlineKeyboardMarkup([
            [InlineKeyboardButton("🖼️ Full Note (audio + screenshots)", callback_data=f"mode_full_{h}")],
            [InlineKeyboardButton("🎙️ Audio Only (no screenshots)", callback_data=f"mode_audio_{h}")],
            [InlineKeyboardButton("📝 Transcript Only (raw)", callback_data=f"mode_raw_{h}")],
            [InlineKeyboardButton("⬇️ Download Video (as-is)", callback_data=f"mode_dl_{h}")],
        ])
        msg = "📥 ScribeBot received the link! Choose processing mode:"
    else:
        keyboard = InlineKeyboardMarkup([
            [InlineKeyboardButton("📄 Scrape & Summarize", callback_data=f"mode_scrape_{h}")],
        ])
        msg = "📥 ScribeBot received the link! I'll scrape, summarize, and save it as HTML."

    await update.message.reply_text(msg, reply_markup=keyboard)


async def mode_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    data = query.data

    if not data.startswith("mode_"):
        return

    parts = data.split("_")
    mode = parts[1]
    h = "_".join(parts[2:])
    stored = context.bot_data.get(h)
    if not stored:
        await query.edit_message_text("❌ URL not found. Please send the link again.")
        return

    url = stored["url"]
    is_media = stored.get("is_media", True)
    status_msg = query.message

    if stored.get("is_ig"):
        labels = {"igaudio": "Audio Summary", "igshots": "Audio + Screenshot Summary",
                  "igraw": "Transcript Only", "dl": "Video Download"}
        label = labels.get(mode, mode)
        await query.edit_message_text(f"⏳ Processing with {label}...")
        job = JobSpec(
            source_type="url_media",
            chat_id=update.effective_chat.id,
            url=url,
            mode=mode,
            status_msg=status_msg,
        )
        pos = job_queue.enqueue(job)
        await status_msg.reply_text(f"⚖️ Queued. Position: {pos}", parse_mode=None)
        return

    if is_media:
        label = {"full": "Full Note", "audio": "Audio Only", "raw": "Transcript Only",
                 "dl": "Video Download"}.get(mode, mode)
        await query.edit_message_text(f"⏳ Processing with {label} mode...")
        job = JobSpec(
            source_type="url_media",
            chat_id=update.effective_chat.id,
            url=url,
            mode=mode,
            status_msg=status_msg,
        )
    else:
        await query.edit_message_text("⏳ Scraping and summarizing webpage...")
        job = JobSpec(
            source_type="webpage",
            chat_id=update.effective_chat.id,
            url=url,
            status_msg=status_msg,
        )
    pos = job_queue.enqueue(job)
    await status_msg.reply_text(f"⚖️ Queued. Position: {pos}", parse_mode=None)


# ════════════════════════════════════════════════════════════════════
# Core video pipeline (unchanged logic, minor cleanup)
# ════════════════════════════════════════════════════════════════════

STATUS_LOGS = {}  # msg_id → {"msg": Message, "lines": []}

def _progress_bar(pct: float, width: int = 20) -> str:
    """Render a simple ASCII progress bar."""
    filled = int(width * pct / 100)
    bar = "█" * filled + "░" * (width - filled)
    return f"[{bar}] {pct:.0f}%"


async def update_status(msg, text, progress=None):
    """Append a status line to a single message with optional progress bar."""
    msg_id = id(msg) if msg else None
    if msg_id not in STATUS_LOGS:
        STATUS_LOGS[msg_id] = {"msg": msg, "lines": []}
    line = f"{_progress_bar(progress)}  {text}" if progress is not None else text
    STATUS_LOGS[msg_id]["lines"].append(line)
    MAX_LOG = 30
    lines = STATUS_LOGS[msg_id]["lines"][-MAX_LOG:]
    body = "\n".join(lines)
    try:
        await msg.edit_text(body, parse_mode=None)
    except Exception:
        pass


class CancelledError(Exception):
    """Raised when the user requests /stop during processing."""
    pass


CANCEL_FLAGS = {}  # chat_id -> True/False

def _cancelled(chat_id):
    return chat_id and CANCEL_FLAGS.get(chat_id, False)

def _url_hash(url):
    return hashlib.sha256(url.encode()).hexdigest()[:16]


async def _process_video(update, context, url, status_msg, is_retry=False, mode="full"):
    """
    mode: 'full'  -> audio + frames + summary
          'audio' -> audio only (no video download, no frames)
          'raw'   -> audio only, return transcript without summarizing

    For videos > 5 minutes, automatically routes to process_chunked_media
    to avoid context loss.
    """
    # ── Pre-lock: download audio and check duration ─────────────────
    await update_status(status_msg, "🎵 Downloading audio...")
    audio_file, title = download_audio(url, DOWNLOADS_PATH, COOKIES_FILE)
    duration = await get_media_duration(audio_file)

    # Route long videos (>5 min) to chunked pipeline (unless raw mode)
    if duration > 300 and mode != "raw":
        video_file = None
        if mode == "full":
            try:
                await update_status(status_msg, "🎬 Downloading video for chunked processing...")
                video_file, _ = download_video_lowres(url, DOWNLOADS_PATH, COOKIES_FILE)
            except Exception as e:
                logger.warning(f"Video download for chunked mode failed: {e}")
        media_path = video_file if video_file else audio_file
        is_video = video_file is not None
        await update_status(status_msg, f"⏱ Detected {duration/60:.0f} min video. Switching to chunked processing...")
        # Audio file is consumed by chunked pipeline; if we also downloaded video,
        # cleanup audio since chunked will use video (which contains audio)
        if video_file and audio_file and os.path.exists(audio_file):
            os.remove(audio_file)
        return await _process_chunked_media(status_msg, media_path, url, is_video=is_video)

    # ── Normal short-video pipeline ─────────────────────────────────

    PROCESSING_STATUS["active"] = True
    start_job(url)
    video_file = None
    all_frames = []
    selected_frames = []
    transcript = ""

    try:
        # ── 1. Download video for frames (full mode only) ───────────
        if mode == "full":
            try:
                await update_status(status_msg, "🎬 Downloading video for screenshots...")
                video_file, _ = download_video_lowres(url, DOWNLOADS_PATH, COOKIES_FILE)
            except Exception as e:
                logger.warning(f"Video download failed: {e}")
                video_file = None

            # ── 2. Extract frames with dynamic interval ──────────────
            if video_file:
                try:
                    await update_status(status_msg, "🖼 Extracting frames from video...")
                    all_frames = await extract_frames(video_file, FRAMES_PATH)
                    logger.info(f"Extracted {len(all_frames)} frames")
                except Exception as e:
                    logger.warning(f"Frame extraction failed: {e}")
                    all_frames = []

        # ── 3. Transcribe audio with faster-whisper ─────────────────
        await update_status(status_msg, "🎙 Transcribing audio with faster-whisper...")
        try:
            transcript = await transcribe_audio(audio_file)
            logger.info(f"Transcribed {len(transcript)} chars")
        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            await update_status(status_msg, "⚠️ Transcription failed. Returning raw audio note.")
            transcript = f"[Transcription failed: {e}]\n\n[AUDIO NOT TRANSCRIBED — manually review video.]"

        # RAW mode: return transcript only
        if mode == "raw":
            _cleanup_media(audio_file, video_file, all_frames)
            response_text = f"📝 Transcript:\n\n{transcript[:3500]}"
            await status_msg.reply_text(response_text, parse_mode=None)
            return

        # ── 4. Select key frames with Ollama vision ────────────────
        if all_frames:
            await update_status(status_msg, f"🧠 Analyzing {len(all_frames)} frames with Ollama...")
            try:
                selected_frames = await select_key_frames(all_frames, max_select=3)
                logger.info(f"Selected {len(selected_frames)} key frames")
            except Exception as e:
                logger.warning(f"Frame selection failed: {e}")
                selected_frames = []

        # ── 5. Summarize transcript (+ frames if any) ──────────────
        await update_status(status_msg, "📝 Summarizing with Ollama...")
        if selected_frames:
            summary = await summarize_text(transcript, frame_paths=selected_frames)
        else:
            summary = await summarize_text(transcript)

        # ── 6. Regenerate title if generic ─────────────────────────
        if is_generic_title(title):
            await update_status(status_msg, "🔍 Generating a better title via Ollama...")
            generated = await generate_title(summary)
            if generated and len(generated) > 5:
                title = generated

        # ── 7. Extract tags ─────────────────────────────────────────
        await update_status(status_msg, "🔖 Extracting tags via Ollama...")
        hashtags = await extract_tags(title, summary)

        # ── 8. Save as HTML with embedded screenshots ──────────────
        await update_status(status_msg, "💾 Saving rich HTML note...")
        file_saved_path = save_as_html(title, summary, url, OBSIDIAN_PATH, hashtags, frame_paths=selected_frames)

        # ── 9. Cleanup ──────────────────────────────────────────────
        _cleanup_media(audio_file, video_file, all_frames)

        display_path = file_saved_path.replace("/app/obsidian/", "/home/pbr/obsidian/")
        CURRENT_JOB["saved_path"] = display_path
        response_text = (
            f"✅ ScribeBot Done!\n\n"
            f"Title: {title}\n"
            f"Screenshots: {len(selected_frames)}\n"
            f"Saved to: {display_path}\n\n"
            f"{summary[:1500]}..."
        )
        await status_msg.reply_text(response_text, parse_mode=None)

    except Exception as e:
        logger.error(f"ScribeBot error processing {url}: {e}")
        _cleanup_media(audio_file, video_file, all_frames)

        h = _url_hash(url)
        context.bot_data[h] = {"url": url, "is_media": True}
        retry_keyboard = InlineKeyboardMarkup([[InlineKeyboardButton("🔄 Retry", callback_data=f"retry_{h}")]])
        error_msg = f"❌ ScribeBot error: {str(e)[:200]}"
        await update_status(status_msg, error_msg)
        await status_msg.reply_text(error_msg, parse_mode=None, reply_markup=retry_keyboard)

    finally:
        PROCESSING_STATUS["active"] = False
        reset_job()  # clear current job tracking
        PROCESSING_STATUS["last_complete_time"] = asyncio.get_event_loop().time()
        logger.info(f"⏱️ Cooldown: sleeping {COOLDOWN_SECONDS}s before next request...")
        await asyncio.sleep(COOLDOWN_SECONDS)


def _cleanup_media(audio_file, video_file, frame_list):
    """Delete temp downloaded/processed media files."""
    if audio_file and os.path.exists(audio_file):
        os.remove(audio_file)
    if video_file and os.path.exists(video_file):
        os.remove(video_file)
    for f in frame_list:
        if f and os.path.exists(f):
            os.remove(f)


# ════════════════════════════════════════════════════════════════════
# Instagram pipeline → ~/obsidian/Research/<category>/
# ════════════════════════════════════════════════════════════════════

async def _process_instagram(update, context, url, status_msg, with_shots=True):
    """Instagram reel/post → transcript or vision extraction → categorize → Research/<category>/ note."""
    PROCESSING_STATUS["active"] = True
    start_job(url)
    media = None
    frames = []

    try:
        await update_status(status_msg, "📥 Fetching Instagram post...")
        media = await asyncio.to_thread(fetch_instagram, url, DOWNLOADS_PATH, COOKIES_FILE)
        caption = (media["caption"] or "").strip()
        title = (media["title"] or "").strip()
        video = media["video"]
        images = media["images"]

        selected = []
        if video:
            try:
                await update_status(status_msg, "🎙 Transcribing audio...")
                transcript = await transcribe_audio(video)
            except Exception as e:
                logger.error(f"Instagram transcription failed: {e}")
                transcript = f"[Transcription failed: {e}]"

            if with_shots:
                try:
                    await update_status(status_msg, "🖼 Extracting frames...")
                    frames = await extract_frames(video, FRAMES_PATH)
                    selected = await select_key_frames(frames, max_select=3)
                except Exception as e:
                    logger.warning(f"Instagram frame extraction failed: {e}")
                    selected = []

            content = f"Caption:\n{caption}\n\nTranscript:\n{transcript}".strip()
        else:
            await update_status(status_msg, f"🖼 Reading {len(images)} image(s) with vision...")
            texts = []
            for img_path in images:
                try:
                    texts.append(await describe_image(img_path))
                except Exception as e:
                    logger.warning(f"Vision describe failed for {img_path}: {e}")
            content = f"Caption:\n{caption}\n\nImage content:\n" + "\n\n".join(texts)
            selected = images if with_shots else []

        if not content.strip():
            content = "[No caption, transcript, or image text could be extracted.]"

        await update_status(status_msg, "📝 Summarizing...")
        summary = await summarize_text(content)

        if is_generic_title(title):
            generated = await generate_title(summary)
            if generated and len(generated) > 5:
                title = generated
        if not title:
            title = "Instagram Post"

        await update_status(status_msg, "🔖 Extracting tags...")
        hashtags = await extract_tags(title, summary)

        await update_status(status_msg, "🏷 Categorizing...")
        category = await classify_category(title, summary)

        await update_status(status_msg, f"💾 Saving to Research/{category}/...")
        file_saved_path = save_as_html(
            title, summary, url,
            os.path.join(RESEARCH_PATH, category),
            hashtags, frame_paths=selected,
        )

        display_path = file_saved_path.replace("/app/obsidian/", "/home/pbr/obsidian/")
        CURRENT_JOB["saved_path"] = display_path
        await status_msg.reply_text(
            f"✅ ScribeBot Done!\n\n"
            f"Title: {title}\n"
            f"Category: {category}\n"
            f"Screenshots: {len(selected)}\n"
            f"Saved to: {display_path}\n\n"
            f"{summary[:1500]}...",
            parse_mode=None,
        )

    except Exception as e:
        logger.error(f"ScribeBot error processing Instagram {url}: {e}")
        h = _url_hash(url)
        context.bot_data[h] = {"url": url, "is_media": True, "is_ig": True}
        retry_keyboard = InlineKeyboardMarkup([[InlineKeyboardButton("🔄 Retry", callback_data=f"retry_{h}")]])
        error_msg = f"❌ ScribeBot error: {str(e)[:200]}"
        await update_status(status_msg, error_msg)
        await status_msg.reply_text(error_msg, parse_mode=None, reply_markup=retry_keyboard)

    finally:
        if media:
            _cleanup_media(media.get("video"), None, frames + list(media.get("images") or []))
        PROCESSING_STATUS["active"] = False
        reset_job()  # clear current job tracking
        PROCESSING_STATUS["last_complete_time"] = asyncio.get_event_loop().time()
        logger.info(f"⏱️ Cooldown: sleeping {COOLDOWN_SECONDS}s before next request...")
        await asyncio.sleep(COOLDOWN_SECONDS)


async def _process_instagram_raw(url, status_msg):
    """Instagram post → transcript/vision text inline only (no summary, no HTML note)."""
    PROCESSING_STATUS["active"] = True
    start_job(url)
    media = None

    try:
        await update_status(status_msg, "📥 Fetching Instagram post...")
        media = await asyncio.to_thread(fetch_instagram, url, DOWNLOADS_PATH, COOKIES_FILE)
        caption = (media["caption"] or "").strip()
        video = media["video"]
        images = media["images"]

        if video:
            try:
                await update_status(status_msg, "🎙 Transcribing audio...")
                transcript = await transcribe_audio(video)
            except Exception as e:
                logger.error(f"Instagram transcription failed: {e}")
                transcript = f"[Transcription failed: {e}]"
            body = f"Caption:\n{caption}\n\nTranscript:\n{transcript}".strip()
        elif images:
            await update_status(status_msg, f"🖼 Reading {len(images)} image(s) with vision...")
            texts = []
            for img_path in images:
                try:
                    texts.append(await describe_image(img_path))
                except Exception as e:
                    logger.warning(f"Vision describe failed for {img_path}: {e}")
            body = f"Caption:\n{caption}\n\nImage content:\n" + "\n\n".join(texts)
        else:
            body = caption

        if not body.strip():
            body = "[No caption, transcript, or image text could be extracted.]"

        # Return inline, like media 'raw' mode — 3500 chars cap
        await status_msg.reply_text(f"📝 Transcript:\n\n{body[:3500]}", parse_mode=None)

    except Exception as e:
        logger.error(f"Instagram raw processing failed {url}: {e}")
        await update_status(status_msg, f"❌ ScribeBot error: {str(e)[:200]}")

    finally:
        if media:
            _cleanup_media(media.get("video"), None, list(media.get("images") or []))
        PROCESSING_STATUS["active"] = False
        reset_job()
        PROCESSING_STATUS["last_complete_time"] = asyncio.get_event_loop().time()
        logger.info(f"⏱️ Cooldown: sleeping {COOLDOWN_SECONDS}s before next request...")
        await asyncio.sleep(COOLDOWN_SECONDS)

# ════════════════════════════════════════════════════════════════════
# Webpage / Reddit scraping pipeline
# ════════════════════════════════════════════════════════════════════

async def _process_webpage(update, context, url, status_msg):
    """
    Scrape a webpage or Reddit thread, summarize with Ollama,
    and save as a self-contained HTML note with inline images + referenced links.
    """

    PROCESSING_STATUS["active"] = True
    start_job(url)
    scraped = None

    try:
        # ── 1. Scrape ───────────────────────────────────────────────────
        await update_status(status_msg, "🌐 Scraping webpage...")
        scraped = scrape_url(url)
        logger.info(f"Scraped {scraped.source_type}: {scraped.title} ({len(scraped.images)} images, {len(scraped.links)} links)")

        # ── 2. Summarize ──────────────────────────────────────────────
        await update_status(status_msg, "📝 Summarizing with Ollama...")
        summary = await summarize_article(
            scraped.text,
            source_type=scraped.source_type,
            title=scraped.title,
        )

        # ── 3. Generate title (if generic or empty) ──────────────────
        title = scraped.title
        if not title or is_generic_title(title) or len(title) < 10:
            await update_status(status_msg, "🔍 Generating a better title via Ollama...")
            generated = await generate_title(summary)
            if generated and len(generated) > 5:
                title = generated

        # ── 4. Extract tags ────────────────────────────────────────────
        await update_status(status_msg, "🔖 Extracting tags via Ollama...")
        hashtags = await extract_tags(title, summary)

        # ── 5. Save as HTML ────────────────────────────────────────────
        await update_status(status_msg, "💾 Saving rich HTML note...")
        file_saved_path = save_webpage_as_html(scraped, OBSIDIAN_PATH, hashtags)

        # ── 6. Cleanup temp image dirs ───────────────────────────────
        if scraped.images:
            temp_dir = os.path.dirname(scraped.images[0]["path"])
            if temp_dir and os.path.isdir(temp_dir) and temp_dir.startswith(tempfile.gettempdir()):
                shutil.rmtree(temp_dir, ignore_errors=True)

        display_path = file_saved_path.replace("/app/obsidian/", "/home/pbr/obsidian/")
        CURRENT_JOB["saved_path"] = display_path
        response_text = (
            f"✅ ScribeBot Done!\n\n"
            f"Title: {title}\n"
            f"Type: {scraped.source_type.title()}\n"
            f"Images: {len(scraped.images)}\n"
            f"Links: {len(scraped.links)}\n"
            f"Saved to: {display_path}\n\n"
            f"{summary[:1500]}..."
        )
        await status_msg.reply_text(response_text, parse_mode=None)

    except Exception as e:
        logger.error(f"ScribeBot error scraping {url}: {e}")
        if scraped and scraped.images:
            try:
                temp_dir = os.path.dirname(scraped.images[0]["path"])
                if temp_dir and os.path.isdir(temp_dir):
                    shutil.rmtree(temp_dir, ignore_errors=True)
            except Exception:
                pass

        h = _url_hash(url)
        context.bot_data[h] = {"url": url, "is_media": False}
        retry_keyboard = InlineKeyboardMarkup([[InlineKeyboardButton("🔄 Retry", callback_data=f"retry_{h}")]])
        error_msg = f"❌ ScribeBot error: {str(e)[:200]}"
        await update_status(status_msg, error_msg)
        await status_msg.reply_text(error_msg, parse_mode=None, reply_markup=retry_keyboard)

    finally:
        PROCESSING_STATUS["active"] = False
        reset_job()  # clear current job tracking
        PROCESSING_STATUS["last_complete_time"] = asyncio.get_event_loop().time()
        logger.info(f"⏱️ Cooldown: sleeping {COOLDOWN_SECONDS}s before next request...")
        await asyncio.sleep(COOLDOWN_SECONDS)


# ════════════════════════════════════════════════════════════════════
# Uploaded file handler (video / audio / voice / document)
# ════════════════════════════════════════════════════════════════════

async def handle_upload(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Handle video, audio, voice, and document files sent directly via Telegram.
    Downloads the file immediately, stores local path, then offers processing modes.
    """
    message = update.message
    file_obj = None
    file_name = None

    if message.video:
        file_obj = message.video
        file_name = f"uploaded_video_{message.message_id}.mp4"
    elif message.voice:
        file_obj = message.voice
        file_name = f"uploaded_voice_{message.message_id}.ogg"
    elif message.audio:
        ext = os.path.splitext(message.audio.file_name or "")[1] or ".mp3"
        file_name = f"uploaded_audio_{message.message_id}{ext}"
        file_obj = message.audio
    elif message.document:
        ext = os.path.splitext(message.document.file_name or "")[1] or ""
        file_name = f"uploaded_doc_{message.message_id}{ext}"
        file_obj = message.document
    elif message.photo:
        # Telegram sends photo array (largest = best quality)
        file_obj = message.photo[-1]
        file_name = f"uploaded_photo_{message.message_id}.jpg"
    else:
        await message.reply_text("I can only handle video, audio, voice, and document files.")
        return

    # Telegram Bot API download limit: 20 MB
    TG_FILE_LIMIT_MB = 20
    if file_obj.file_size and file_obj.file_size > TG_FILE_LIMIT_MB * 1024 * 1024:
        await message.reply_text(
            f"❌ File too big ({file_obj.file_size / 1024 / 1024:.1f} MB).\n"
            f"Telegram Bot API limits bot downloads to {TG_FILE_LIMIT_MB} MB.\n"
            f"Try uploading via a web link instead, or compress the file first."
        )
        return

    # Download immediately so we don't lose the file_id
    local_path = os.path.join(DOWNLOADS_PATH, file_name)
    status_msg = await message.reply_text(f"📥 Downloading {file_name}...")
    try:
        tg_file = await file_obj.get_file()
        await tg_file.download_to_drive(local_path)
    except Exception as e:
        logger.error(f"Download failed for {file_name}: {e}")
        await status_msg.edit_text(f"❌ Download failed: {str(e)[:200]}\nPlease try again.")
        return
    logger.info(f"Downloaded uploaded file to {local_path} ({os.path.getsize(local_path)} bytes)")

    is_video = message.video is not None
    h = hashlib.sha256(f"upload_{message.message_id}_{time.time()}".encode()).hexdigest()[:16]
    context.bot_data[h] = {
        "local_path": local_path,
        "file_name": file_name,
        "is_video": is_video,
        "is_photo": message.photo is not None,
        "is_pdf": file_name.lower().endswith(".pdf"),
    }

    # Detect PDF for OCR option
    is_pdf = file_name.lower().endswith(".pdf")
    if is_pdf:
        buttons = [
            [InlineKeyboardButton("🔍 OCR this PDF", callback_data=f"upload_ocr_{h}")],
            [InlineKeyboardButton("📝 Transcript Only", callback_data=f"upload_raw_{h}")],
        ]
    else:
        buttons = [
            [InlineKeyboardButton("🎙️ Transcribe + Summarize", callback_data=f"upload_summary_{h}")],
            [InlineKeyboardButton("📝 Transcript Only", callback_data=f"upload_raw_{h}")],
        ]
    # For video, also offer frame extraction in summary mode (handled automatically)
    keyboard = InlineKeyboardMarkup(buttons)
    await message.reply_text(
        f"✅ Downloaded: {file_name}\nChoose processing mode:",
        reply_markup=keyboard,
    )


async def upload_mode_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Callback for uploaded file processing mode selection."""
    query = update.callback_query
    await query.answer()
    data = query.data

    if not data.startswith("upload_"):
        return

    parts = data.split("_")
    mode = parts[1]  # summary | raw | ocr
    h = "_".join(parts[2:])
    stored = context.bot_data.get(h)
    if not stored:
        await query.edit_message_text("❌ File not found. Please send the file again.")
        return

    local_path = stored["local_path"]
    file_name = stored["file_name"]
    is_video = stored.get("is_video", False)
    is_photo = stored.get("is_photo", False)
    is_pdf = stored.get("is_pdf", False)

    await query.edit_message_text(f"⏳ Processing {file_name}...")
    status_msg = query.message

    if mode == "ocr":
        await _process_ocr(status_msg, local_path, file_name, is_pdf)
        return

    job = JobSpec(
        source_type="upload",
        chat_id=query.message.chat_id,
        local_path=local_path,
        file_name=file_name,
        is_video=is_video,
        do_summary=(mode == "summary"),
        status_msg=status_msg,
    )
    pos = job_queue.enqueue(job)
    await status_msg.reply_text(f"⚖️ Queued. Position: {pos}", parse_mode=None)


async def _process_uploaded_file(status_msg, local_path, file_name, is_video, do_summary=True):
    """
    Process an already-downloaded file: transcribe audio, optionally extract frames,
    summarize, and save as HTML.

    For uploaded files > 5 minutes, automatically routes to process_chunked_media
    to avoid context loss.
    """
    # ── Pre-lock: check duration and route long files ───────────────
    duration = await get_media_duration(local_path)

    if duration > 300 and do_summary:
        await update_status(status_msg, f"⏱ Detected {duration/60:.0f} min file. Switching to chunked processing...")
        return await _process_chunked_media(status_msg, local_path, f"Telegram upload — {file_name}", is_video=is_video)

    # ── Normal short-file pipeline ─────────────────────────────────

    PROCESSING_STATUS["active"] = True
    start_job(file_name)
    all_frames = []
    selected_frames = []
    transcript = ""

    try:
        # ── 1. Extract frames from video (summary mode only) ─────────
        if is_video and do_summary:
            try:
                await update_status(status_msg, "🖼 Extracting frames from video...")
                all_frames = await extract_frames(local_path, FRAMES_PATH)
                logger.info(f"Extracted {len(all_frames)} frames from uploaded video")
            except Exception as e:
                logger.warning(f"Frame extraction failed for uploaded video: {e}")
                all_frames = []

        # ── 2. Transcribe audio with faster-whisper ─────────────────
        await update_status(status_msg, "🎙 Transcribing audio with faster-whisper...")
        try:
            transcript = await transcribe_audio(local_path)
            logger.info(f"Transcribed {len(transcript)} chars")
        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            await update_status(status_msg, "⚠️ Transcription failed.")
            transcript = f"[Transcription failed: {e}]\n\n[AUDIO NOT TRANSCRIBED — manually review file.]"

        # RAW mode: return transcript only
        if not do_summary:
            _cleanup_media(None, None, all_frames)
            response_text = f"📝 Transcript:\n\n{transcript[:3500]}"
            await status_msg.reply_text(response_text, parse_mode=None)
            return

        # ── 3. Select key frames with Ollama vision ────────────────
        if all_frames:
            await update_status(status_msg, f"🧠 Analyzing {len(all_frames)} frames with Ollama...")
            try:
                selected_frames = await select_key_frames(all_frames, max_select=3)
                logger.info(f"Selected {len(selected_frames)} key frames")
            except Exception as e:
                logger.warning(f"Frame selection failed: {e}")
                selected_frames = []

        # ── 4. Summarize transcript (+ frames if any) ──────────────
        await update_status(status_msg, "📝 Summarizing with Ollama...")
        if selected_frames:
            summary = await summarize_text(transcript, frame_paths=selected_frames)
        else:
            summary = await summarize_text(transcript)

        # ── 5. Generate title ─────────────────────────────────────
        title = file_name
        await update_status(status_msg, "🔍 Generating a better title via Ollama...")
        generated = await generate_title(summary)
        if generated and len(generated) > 5:
            title = generated

        # ── 6. Extract tags ─────────────────────────────────────────
        await update_status(status_msg, "🔖 Extracting tags via Ollama...")
        hashtags = await extract_tags(title, summary)

        # ── 7. Save as HTML with embedded screenshots ──────────────
        await update_status(status_msg, "💾 Saving rich HTML note...")
        file_saved_path = save_uploaded_as_html(
            title, summary, file_name, OBSIDIAN_PATH, hashtags,
            frame_paths=selected_frames, transcript=transcript,
        )

        # ── 8. Cleanup ─────────────────────────────────────────────
        _cleanup_media(None, local_path, all_frames)

        display_path = file_saved_path.replace("/app/obsidian/", "/home/pbr/obsidian/")
        CURRENT_JOB["saved_path"] = display_path
        response_text = (
            f"✅ ScribeBot Done!\n\n"
            f"Title: {title}\n"
            f"Screenshots: {len(selected_frames)}\n"
            f"Saved to: {display_path}\n\n"
            f"{summary[:1500]}..."
        )
        await status_msg.reply_text(response_text, parse_mode=None)

    except Exception as e:
        logger.error(f"ScribeBot error processing uploaded file {file_name}: {e}")
        _cleanup_media(None, local_path, all_frames)
        error_msg = f"❌ ScribeBot error: {str(e)[:200]}"
        await update_status(status_msg, error_msg)
        await status_msg.reply_text(error_msg, parse_mode=None)

    finally:
        PROCESSING_STATUS["active"] = False
        reset_job()  # clear current job tracking
        PROCESSING_STATUS["last_complete_time"] = asyncio.get_event_loop().time()
        logger.info(f"⏱️ Cooldown: sleeping {COOLDOWN_SECONDS}s before next request...")
        await asyncio.sleep(COOLDOWN_SECONDS)


# ════════════════════════════════════════════════════════════════════
# Chunked media pipeline (> 5 min)
# ════════════════════════════════════════════════════════════════════

async def _process_chunked_media(status_msg, media_path, source_name, is_video=False):
    """
    For media > 5 minutes: split into 5-min chunks, transcribe each,
    summarize each chunk, then consolidate all into one final note.
    The original media_path is deleted after splitting is done.
    """
    chat_id = status_msg.chat_id if hasattr(status_msg, "chat_id") else None
    if chat_id and CANCEL_FLAGS.get(chat_id):
        CANCEL_FLAGS[chat_id] = False  # reset


    PROCESSING_STATUS["active"] = True
    start_job(source_name, total_chunks=None)  # will set after split
    all_transcript_parts = []
    chunk_summaries = []
    chunk_frames = []
    temp_chunks = []
    temp_frames = []
    original_deleted = False

    try:
        if _cancelled(chat_id):
            raise CancelledError("User requested /stop")

        # ── 1. Split into 5-minute chunks ────────────────────────────────
        update_job_step("Splitting into chunks")
        await update_status(status_msg, "✂️ Splitting into 5-minute chunks...", progress=5)
        temp_chunks = await split_media_into_chunks(media_path, DOWNLOADS_PATH, chunk_seconds=300)
        logger.info(f"Split into {len(temp_chunks)} chunks")
        start_job(source_name, total_chunks=len(temp_chunks))  # update with chunk count

        # Safe to delete original now that chunks exist on disk
        if os.path.exists(media_path):
            os.remove(media_path)
            original_deleted = True
            logger.info(f"Deleted original media: {media_path}")

        # ── 2. Transcribe + summarize each chunk ───────────────────────
        step_size = 90 / len(temp_chunks) if temp_chunks else 90
        for i, chunk_path in enumerate(temp_chunks, 1):
            label = f"Segment {i}/{len(temp_chunks)}"

            if _cancelled(chat_id):
                raise CancelledError("User requested /stop")

            progress = 5 + (i - 1) * step_size
            update_job_step(f"Transcribing {label}", chunk=i)
            await update_status(status_msg, f"🎙 Transcribing {label}...", progress=progress)
            try:
                chunk_transcript = await transcribe_audio(chunk_path)
                all_transcript_parts.append(f"--- {label} ---\n{chunk_transcript}")
            except Exception as e:
                logger.error(f"Chunk {i} transcription failed: {e}")
                all_transcript_parts.append(f"--- {label} ---\n[Transcription failed: {e}]")
                continue

            if _cancelled(chat_id):
                raise CancelledError("User requested /stop")

            # Extract a frame from this chunk for vision context (if video)
            frame_path = None
            if is_video:
                try:
                    frame_path = os.path.join(FRAMES_PATH, f"chunk_{i:03d}.jpg")
                    await extract_chunk_frame(chunk_path, frame_path)
                    temp_frames.append(frame_path)
                except Exception as e:
                    logger.warning(f"Chunk {i} frame extraction failed: {e}")

            progress = 5 + (i - 1) * step_size + step_size * 0.5
            update_job_step(f"Summarizing {label}", chunk=i)
            await update_status(status_msg, f"📝 Summarizing {label}...", progress=progress)
            try:
                result = await summarize_chunk(chunk_transcript, label, frame_path=frame_path)
                chunk_summaries.append(result)
                if frame_path and os.path.exists(frame_path):
                    chunk_frames.append(frame_path)
            except Exception as e:
                logger.error(f"Chunk {i} summary failed: {e}")
                chunk_summaries.append({"title": f"Segment {i}", "summary": f"[Summary failed: {e}]"})

        # ── 3. Consolidate all chunk summaries ────────────────────────
        if _cancelled(chat_id):
            raise CancelledError("User requested /stop")
        update_job_step("Consolidating summaries")
        await update_status(status_msg, "🧠 Consolidating all segment summaries...", progress=95)
        consolidated = await consolidate_summaries(chunk_summaries, source_name)
        final_title = consolidated["title"]
        final_summary = consolidated["summary"]
        hashtags = consolidated["tags"]

        # ── 4. Reassemble full transcript ─────────────────────────────
        full_transcript = "\n\n".join(all_transcript_parts)

        # ── 5. Save consolidated HTML note ────────────────────────────
        if _cancelled(chat_id):
            raise CancelledError("User requested /stop")
        update_job_step("Saving final note")
        await update_status(status_msg, "💾 Saving consolidated note...", progress=98)
        file_saved_path = save_consolidated_chunks_html(
            final_title, final_summary, chunk_summaries, source_name,
            OBSIDIAN_PATH, hashtags,
            frame_paths=chunk_frames[:5],  # max 5 chunk frames
            transcript=full_transcript,
        )

        # ── 6. Cleanup temp chunks & frames ───────────────────────────
        total_segments = len(temp_chunks)  # save before zeroing
        await cleanup_chunks(temp_chunks, temp_frames)
        temp_chunks = []
        temp_frames = []

        display_path = file_saved_path.replace("/app/obsidian/", "/home/pbr/obsidian/")
        CURRENT_JOB["saved_path"] = display_path
        update_job_step("Done!")
        await update_status(status_msg, "✅ Done!", progress=100)
        response_text = (
            f"✅ ScribeBot Done!\n\n"
            f"Title: {final_title}\n"
            f"Segments: {total_segments}\n"
            f"Saved to: {display_path}\n\n"
            f"{final_summary[:1500]}..."
        )
        await status_msg.reply_text(response_text, parse_mode=None)

    except CancelledError:
        logger.info(f"Cancelled processing for {source_name}")
        await status_msg.reply_text("🛑 Processing cancelled by user.", parse_mode=None)
    except Exception as e:
        logger.error(f"ScribeBot error in chunked processing for {source_name}: {e}")
        error_msg = f"❌ ScribeBot error: {str(e)[:200]}"
        await update_status(status_msg, error_msg)
        await status_msg.reply_text(error_msg, parse_mode=None)

    finally:
        # Guaranteed cleanup: chunks, frames, and original if still present
        if chat_id:
            CANCEL_FLAGS.pop(chat_id, None)
        await cleanup_chunks(temp_chunks, temp_frames)
        if not original_deleted and os.path.exists(media_path):
            try:
                os.remove(media_path)
                logger.info(f"Finally cleanup: deleted original media {media_path}")
            except Exception:
                pass
        PROCESSING_STATUS["active"] = False
        reset_job()  # clear current job tracking
        PROCESSING_STATUS["last_complete_time"] = asyncio.get_event_loop().time()
        logger.info(f"⏱️ Cooldown: sleeping {COOLDOWN_SECONDS}s before next request...")
        await asyncio.sleep(COOLDOWN_SECONDS)


# ════════════════════════════════════════════════════════════════════
# OCR pipeline (images & PDFs)
# ════════════════════════════════════════════════════════════════════

async def _process_ocr(status_msg, file_path, file_name, is_pdf=False):
    """OCR an image or PDF and return the extracted text."""
    PROCESSING_STATUS["active"] = True
    start_job(file_name)

    try:
        await update_status(status_msg, "🔍 Running OCR via Ollama vision...")
        if is_pdf:
            text = await ocr_pdf(file_path)
        else:
            text = await ocr_image(file_path)

        # Truncate long output for Telegram
        MAX_REPLY = 4000
        if len(text) > MAX_REPLY:
            # Save full text to inbox for reference
            basename = os.path.splitext(file_name)[0]
            txt_path = os.path.join(INBOX_PATH, f"{basename}_ocr.txt")
            with open(txt_path, "w") as f:
                f.write(text)
            display_path = txt_path
            response = (
                f"✅ OCR complete — {len(text)} chars\n\n"
                f"{text[:MAX_REPLY]}...\n\n"
                f"📄 Full text saved to: {display_path}"
            )
        else:
            response = f"✅ OCR Result:\n\n{text}"

        await status_msg.reply_text(response, parse_mode=None)

    except Exception as e:
        logger.error(f"OCR failed for {file_name}: {e}")
        error_msg = f"❌ OCR error: {str(e)[:200]}"
        await update_status(status_msg, error_msg)
        await status_msg.reply_text(error_msg, parse_mode=None)

    finally:
        PROCESSING_STATUS["active"] = False
        reset_job()
        PROCESSING_STATUS["last_complete_time"] = asyncio.get_event_loop().time()
        await asyncio.sleep(COOLDOWN_SECONDS)


# ════════════════════════════════════════════════════════════════════
# Photo handler
# ════════════════════════════════════════════════════════════════════

async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle photos — download and offer OCR."""
    message = update.message
    file_obj = message.photo[-1]
    file_name = f"photo_{message.message_id}.jpg"

    TG_FILE_LIMIT_MB = 20
    if file_obj.file_size and file_obj.file_size > TG_FILE_LIMIT_MB * 1024 * 1024:
        await message.reply_text(
            f"❌ Photo too big ({file_obj.file_size / 1024 / 1024:.1f} MB). "
            f"Telegram Bot API limits to {TG_FILE_LIMIT_MB} MB."
        )
        return

    local_path = os.path.join(DOWNLOADS_PATH, file_name)
    status_msg = await message.reply_text("📥 Downloading photo...")
    try:
        tg_file = await file_obj.get_file()
        await tg_file.download_to_drive(local_path)
    except Exception as e:
        logger.error(f"Photo download failed: {e}")
        await status_msg.edit_text(f"❌ Download failed: {str(e)[:200]}")
        return

    h = hashlib.sha256(f"photo_{message.message_id}_{time.time()}".encode()).hexdigest()[:16]
    context.bot_data[h] = {
        "local_path": local_path,
        "file_name": file_name,
        "is_photo": True,
        "is_pdf": False,
    }

    keyboard = InlineKeyboardMarkup([
        [InlineKeyboardButton("🔍 OCR this photo", callback_data=f"upload_ocr_{h}")],
    ])
    await message.reply_text("✅ Photo downloaded! Choose:", reply_markup=keyboard)


# Thin wrappers for backward compat / direct callers
async def process_video(update, context, url, status_msg, is_retry=False, mode="full"):
    """Public API: acquires lock then delegates to _process_video"""
    async with PROCESSING_LOCK:
        return await _process_video(update, context, url, status_msg, is_retry, mode)

async def process_chunked_media(status_msg, media_path, source_name, is_video=False):
    """Public API: acquires lock then delegates to _process_chunked_media"""
    async with PROCESSING_LOCK:
        return await _process_chunked_media(status_msg, media_path, source_name, is_video)

async def process_uploaded_file(status_msg, local_path, file_name, is_video, do_summary=True):
    """Public API: acquires lock then delegates to _process_uploaded_file"""
    async with PROCESSING_LOCK:
        return await _process_uploaded_file(status_msg, local_path, file_name, is_video, do_summary)

async def process_webpage(update, context, url, status_msg):
    """Public API: acquires lock then delegates to _process_webpage"""
    async with PROCESSING_LOCK:
        return await _process_webpage(update, context, url, status_msg)

# ─── Background worker ────────────────────────────────────────────────

async def _run_job(app, job):
    """Dispatch a single job to the correct internal pipeline."""
    st = job.status_msg
    try:
        if job.source_type == "url_media":
            if (job.mode or "") == "dl":
                await _process_download_video(app, job.url, st)
            elif is_instagram_url(job.url or ""):
                if (job.mode or "") == "igraw":
                    await _process_instagram_raw(job.url, st)
                else:
                    with_shots = (job.mode or "") not in ("igaudio", "audio")
                    await _process_instagram(None, app, job.url, st, with_shots=with_shots)
            else:
                class DummyUpdate:
                    pass
                du = DummyUpdate()
                du.callback_query = None
                await _process_video(du, app, job.url, st, mode=job.mode or "full")
        elif job.source_type == "webpage":
            await _process_webpage(None, app, job.url, st)
        elif job.source_type in ("upload", "scan"):
            await _process_uploaded_file(st, job.local_path, job.file_name, job.is_video, job.do_summary)
    except Exception as e:
        logger.error(f"Worker job failed {job.job_id}: {e}")
        try:
            await st.reply_text(f"❌ Job failed: {e}", parse_mode=None)
        except Exception:
            pass

async def worker_loop(app):
    """Global FIFO worker that runs one job at a time."""
    logger.info("Worker loop started")
    while True:
        try:
            job = await job_queue.dequeue()
            logger.info(f"Worker starting job {job.job_id} ({job.source_type})")
            async with PROCESSING_LOCK:
                await _run_job(app, job)
            job_queue.mark_done()
            logger.info(f"Worker finished job {job.job_id}")
        except Exception as e:
            logger.error(f"Worker error: {e}")
            with contextlib.suppress(Exception):
                job_queue.mark_done()
            await asyncio.sleep(5)

async def retry_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    h = query.data.replace("retry_", "")
    stored = context.bot_data.get(h)
    if not stored:
        await query.edit_message_text("❌ Retry failed: URL not found in cache.")
        return
    url = stored["url"]
    is_media = stored.get("is_media", True)
    status_msg = await query.message.reply_text("🔄 Retrying with ScribeBot...")
    if (stored.get("mode") or "") == "dl":
        await _process_download_video(context, url, status_msg)
    elif is_instagram_url(url):
        await _process_instagram(query, context, url, status_msg, with_shots=True)
    elif is_media:
        await _process_video(query, context, url, status_msg, is_retry=True, mode="full")
    else:
        await _process_webpage(query, context, url, status_msg)


async def scan_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """List files in the inbox folder and offer to process them."""
    if not os.path.isdir(INBOX_PATH):
        await update.message.reply_text("❌ Inbox folder not found.")
        return

    files = []
    for f in sorted(os.listdir(INBOX_PATH)):
        fp = os.path.join(INBOX_PATH, f)
        if os.path.isfile(fp):
            size = os.path.getsize(fp)
            size_str = f"{size / 1024 / 1024:.1f} MB" if size > 1024 * 1024 else f"{size / 1024:.1f} KB"
            files.append((f, fp, size_str))

    if not files:
        await update.message.reply_text("📭 Inbox is empty. Drop files into the inbox folder and try again.")
        return

    buttons = []
    for f, fp, size_str in files:
        label = f[:40] + "..." if len(f) > 40 else f
        h = hashlib.sha256(f.encode()).hexdigest()[:16]
        context.bot_data[f"inbox_{h}"] = {"path": fp, "name": f}
        is_pdf = f.lower().endswith(".pdf")
        if is_pdf:
            buttons.append([InlineKeyboardButton(f"🔍 {label} — OCR ({size_str})", callback_data=f"inbox_ocr_{h}")])
            buttons.append([InlineKeyboardButton(f"📝 {label} — transcript only", callback_data=f"inbox_raw_{h}")])
        else:
            buttons.append([InlineKeyboardButton(f"🎙️ {label} ({size_str})", callback_data=f"inbox_summary_{h}")])
            buttons.append([InlineKeyboardButton(f"📝 {label} — transcript only", callback_data=f"inbox_raw_{h}")])

    await update.message.reply_text(
        f"📂 Found {len(files)} file(s) in inbox:\n\nPick one to process:",
        reply_markup=InlineKeyboardMarkup(buttons),
    )


async def inbox_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle inbox file selection callbacks."""
    query = update.callback_query
    await query.answer()
    data = query.data

    if not data.startswith("inbox_"):
        return

    parts = data.split("_")
    mode = parts[1]  # summary | raw | ocr
    h = "_".join(parts[2:])
    stored = context.bot_data.get(f"inbox_{h}")
    if not stored:
        await query.edit_message_text("❌ File not found. Run /scan again.")
        return

    file_path = stored["path"]
    file_name = stored["name"]
    is_video = file_name.lower().endswith((".mp4", ".mkv", ".avi", ".mov", ".webm"))
    is_pdf = file_name.lower().endswith(".pdf")

    await query.edit_message_text(f"⏳ Processing {file_name}...")
    status_msg = query.message

    if mode == "ocr":
        await _process_ocr(status_msg, file_path, file_name, is_pdf)
        return

    job = JobSpec(
        source_type="scan",
        chat_id=query.message.chat_id,
        local_path=file_path,
        file_name=file_name,
        is_video=is_video,
        do_summary=(mode == "summary"),
        status_msg=status_msg,
    )
    pos = job_queue.enqueue(job)
    await status_msg.reply_text(f"⚖️ Queued. Position: {pos}", parse_mode=None)


async def stop_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Cancel the current processing job for this chat, or cancel queued jobs.
    """
    chat_id = update.effective_chat.id
    if _cancelled(chat_id):
        await update.message.reply_text("🛑 Stop already requested — waiting for current step to finish...")
        return

    if PROCESSING_STATUS.get("active"):
        CANCEL_FLAGS[chat_id] = True
        await update.message.reply_text("🛑 Stop requested. Cancelling after the current step...")
        return

    cancelled = 0
    for qj in list(job_queue.get_queued()):
        if qj.chat_id == chat_id:
            job_queue.cancel_job(qj.job_id)
            cancelled += 1
    if cancelled:
        await update.message.reply_text(f"✅ Cancelled {cancelled} queued job(s).")
    else:
        await update.message.reply_text("ℹ️ No active or queued jobs to stop.")


async def status_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Show the current processing status — file, step, chunk progress, elapsed time.
    """
    summary = job_queue.get_all_jobs_summary()
    lines = []
    if CURRENT_JOB["active"]:
        elapsed = time.time() - CURRENT_JOB["start_time"]
        minutes, seconds = divmod(int(elapsed), 60)
        hours, minutes = divmod(minutes, 60)
        elapsed_str = f"{hours}h {minutes}m {seconds}s" if hours else f"{minutes}m {seconds}s"
        chunk_info = ""
        if CURRENT_JOB.get("total_chunks"):
            chunk_info = f"\n📊 Chunk: {CURRENT_JOB['chunk'] or 0} / {CURRENT_JOB['total_chunks']}"
        saved_info = ""
        if CURRENT_JOB.get("saved_path"):
            saved_info = f"\n💾 Saved: {CURRENT_JOB['saved_path']}"
        lines.append(
            f"⏳ ScribeBot is working...\n\n"
            f"📁 File: {CURRENT_JOB.get('file_name', 'unknown')}\n"
            f"🔄 Step: {CURRENT_JOB.get('step', '...')}{chunk_info}{saved_info}\n"
            f"⏱️ Elapsed: {elapsed_str}"
        )
    else:
        lines.append("ℹ️ No active job right now.")

    if summary["total_queued"]:
        lines.append(f"\n📬 Queue depth: {summary['total_queued']}")
        for qj in summary["queued"]:
            lines.append(f"  {qj['pos']}. {qj['name']}")
    else:
        lines.append("\nNo queued jobs.")

    last = PROCESSING_STATUS.get('last_complete_time')
    if last:
        lines.append(f"\nLast completed: {time.strftime('%H:%M:%S', time.localtime(last))}")
    await update.message.reply_text("\n".join(lines), parse_mode=None)


async def switch_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Show current provider (Ollama only — no DeepSeek)."""
    current = get_provider()
    await update.message.reply_text(
        f"🧠 Running on Ollama / {current}\n"
        "All processing is local. No API keys needed."
    )


# ════════════════════════════════════════════════════════════════════
# /convert — YouTube → MP3 download
# ════════════════════════════════════════════════════════════════════

MP3_OUTPUT_PATH = os.getenv("MP3_OUTPUT_PATH", "/app/downloads/mp3")

async def convert_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Convert a YouTube URL to MP3 and send the file back."""
    args = context.args
    if not args:
        await update.message.reply_text(
            "Usage: /convert <youtube-url>\n\n"
            "Downloads the audio from a YouTube video and sends it back as an MP3 file."
        )
        return

    url = args[0]
    if not url.startswith("http"):
        await update.message.reply_text("❌ Please send a valid URL.")
        return

    status_msg = await update.message.reply_text("🎵 Downloading and converting to MP3...")

    try:
        mp3_path, title = download_mp3(url, MP3_OUTPUT_PATH, COOKIES_FILE)
        file_size = os.path.getsize(mp3_path)
        size_str = f"{file_size / 1024 / 1024:.1f} MB" if file_size > 1024 * 1024 else f"{file_size / 1024:.1f} KB"

        await status_msg.edit_text(f"✅ Converted: {title} ({size_str})\n📤 Uploading...")

        # Send the MP3 file back to the chat
        with open(mp3_path, "rb") as f:
            await update.message.reply_audio(
                audio=f,
                title=title,
                performer="ScribeBot / yt-dlp",
                parse_mode=None,
            )

        # Cleanup the file after sending
        os.remove(mp3_path)
        logger.info(f"Converted and sent MP3: {title} ({size_str}) — cleaned up")

    except Exception as e:
        logger.error(f"/convert failed for {url}: {e}")
        await status_msg.edit_text(f"❌ Conversion failed: {str(e)[:200]}")


# ════════════════════════════════════════════════════════════════════
# frameXTV — resolve a watch link, let the user pick quality/audio,
#            then download straight into downloads/video/
# ════════════════════════════════════════════════════════════════════

def _fx_label(plan, qkey):
    for q in plan["qualities"]:
        if q["key"] == qkey:
            return q["label"]
    return qkey


def _fx_audio_label(plan, akey):
    if not akey:
        return "default"
    for a in plan["audios"]:
        if a["key"] == akey:
            return a["label"]
    return akey


async def framex_offer(reply_to, context, url):
    """Resolve the link and show quality buttons."""
    status = await reply_to.reply_text("🔎 Resolving frameXTV stream…")
    try:
        plan = await asyncio.to_thread(framex_build_plan, url)
    except Exception as e:
        logger.error(f"frameXTV plan failed for {url}: {e}")
        await status.edit_text(
            f"❌ Couldn't resolve that frameXTV link:\n{str(e)[:600]}", parse_mode=None
        )
        return

    token = hashlib.md5(f"{url}{time.time()}".encode()).hexdigest()[:10]
    context.bot_data[f"fx_{token}"] = plan

    title = plan["title"] + (f" ({plan['year']})" if plan.get("year") else "")
    audios = [a for a in plan["audios"] if a.get("playlist")]
    audio_line = ", ".join(a["label"] for a in audios) or "embedded in the video stream"

    rows = []
    for q in plan["qualities"]:
        rows.append([InlineKeyboardButton(
            f"⬇️ {q['label']}", callback_data=f"fxq_{token}_{q['key']}"
        )])
    rows.append([InlineKeyboardButton("✖️ Cancel", callback_data=f"fxc_{token}")])

    await status.edit_text(
        f"🎬 {title}\n"
        f"🎧 Audio available: {audio_line}\n\n"
        f"Pick a quality — the file is saved to downloads/video/ on the server:",
        parse_mode=None,
        reply_markup=InlineKeyboardMarkup(rows),
    )


def _fx_progress(state: dict, label: str, d: dict) -> None:
    """Fold one yt-dlp progress dict into the status state.

    Runs in the download thread, so it must not touch anything async —
    `state` is a plain dict the poller reads.
    """
    if d.get("status") not in ("downloading", "finished"):
        return
    state["label"] = label
    total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
    got = d.get("downloaded_bytes") or 0
    if d.get("status") == "finished":
        state["pct"] = 100.0
    elif total and got:
        state["pct"] = min(99.0, got * 100 / total)
    if got:
        state["size"] = f"{got / 1e6:.0f}" + (f"/{total / 1e6:.0f}" if total else "") + " MB"


def _fx_status_line(state: dict) -> str:
    if state["pct"] is None:
        return f"⬇️ {state['label']} {state['size']}".strip()
    return f"{_progress_bar(state['pct'])}  {state['label']} {state['size']}".strip()


async def _framex_run(status_msg, context, token, qkey, akey=None):
    """Download the chosen quality and deliver it."""
    plan = context.bot_data.get(f"fx_{token}")
    if not plan:
        await status_msg.edit_text("⌛ That link expired — send it again.", parse_mode=None)
        return

    title = plan["title"] + (f" ({plan['year']})" if plan.get("year") else "")
    qlabel = _fx_label(plan, qkey)
    alabel = _fx_audio_label(plan, akey)
    header = f"⬇️ Downloading {title}\n📺 {qlabel} · 🎧 {alabel}"
    state = {"label": "video", "pct": None, "size": ""}

    def on_progress(label, d):
        _fx_progress(state, label, d)

    try:
        fut = asyncio.ensure_future(asyncio.to_thread(
            framex_download, plan, VIDEO_DL_PATH, qkey, akey, True, on_progress
        ))
        while True:
            done, _ = await asyncio.wait({fut}, timeout=5)
            if done:
                break
            with contextlib.suppress(Exception):
                # rate limit / message deleted — keep downloading
                await status_msg.edit_text(f"{header}\n{_fx_status_line(state)}", parse_mode=None)
        path, size, srt = fut.result()
    except Exception as e:
        logger.error(f"frameXTV download failed ({qkey}/{akey}): {e}")
        await status_msg.edit_text(f"❌ Download failed: {str(e)[:250]}", parse_mode=None)
        return
    finally:
        context.bot_data.pop(f"fx_{token}", None)

    await _deliver_downloaded_video(status_msg, path, f"{title} [{qkey}]", size)
    if srt:
        try:
            with open(srt, "rb") as f:
                await status_msg.reply_document(
                    document=f, filename=os.path.basename(srt),
                    caption=f"📝 Subtitles — {title}",
                )
        except Exception as e:  # noqa: BLE001 - the video is already delivered
            logger.warning(f"frameXTV srt send failed: {e}")
            await status_msg.reply_text(
                f"📝 Subtitles saved on the server: {srt}", parse_mode=None
            )


# One framex download at a time: extra links wait here and report their position.
FX_QUEUE = asyncio.Queue()
_fx_worker_task = None
_fx_busy = False


async def _framex_worker():
    global _fx_busy
    while True:
        job = await FX_QUEUE.get()
        _fx_busy = True
        try:
            await job()
        except Exception as e:  # noqa: BLE001 - never kill the worker
            logger.error(f"frameXTV worker: {e}")
        finally:
            _fx_busy = False
            FX_QUEUE.task_done()


def _framex_enqueue(job) -> int:
    """Queue a download job. Returns how many downloads are ahead of it (0 = starts now)."""
    global _fx_worker_task
    if _fx_worker_task is None or _fx_worker_task.done():
        _fx_worker_task = asyncio.get_running_loop().create_task(_framex_worker())
    ahead = FX_QUEUE.qsize() + (1 if _fx_busy else 0)
    FX_QUEUE.put_nowait(job)
    return ahead


async def _framex_queue_download(status_msg, context, token, qkey, akey):
    """Queue behind the running download and tell the user where they are."""
    ahead = _framex_enqueue(partial(_framex_run, status_msg, context, token, qkey, akey))
    if ahead:
        await status_msg.edit_text(
            f"⚖️ Queued — {ahead} download(s) ahead of you. "
            f"This one starts automatically.",
            parse_mode=None,
        )


async def framex_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Quality → (audio) → download button flow."""
    query = update.callback_query
    await query.answer()
    data = query.data

    if data.startswith("fxc_"):
        context.bot_data.pop(f"fx_{data[4:]}", None)
        await query.edit_message_text("Cancelled.", parse_mode=None)
        return

    if data.startswith("fxq_"):
        _, token, qkey = data.split("_", 2)
        plan = context.bot_data.get(f"fx_{token}")
        if not plan:
            await query.edit_message_text("⌛ That link expired — send it again.", parse_mode=None)
            return
        audios = [a for a in plan["audios"] if a.get("playlist")]
        if len(audios) > 1:
            rows = [[InlineKeyboardButton(
                f"🎧 {a['label']}" + (" (default)" if a["default"] else ""),
                callback_data=f"fxa_{token}_{qkey}_{a['key']}",
            )] for a in audios]
            rows.append([InlineKeyboardButton("✖️ Cancel", callback_data=f"fxc_{token}")])
            await query.edit_message_text(
                "🎧 Which audio track?",
                parse_mode=None,
                reply_markup=InlineKeyboardMarkup(rows),
            )
            return
        akey = audios[0]["key"] if audios else None
        await _framex_queue_download(query.message, context, token, qkey, akey)
        return

    if data.startswith("fxa_"):
        _, token, qkey, akey = data.split("_", 3)
        await _framex_queue_download(query.message, context, token, qkey, akey)


# ════════════════════════════════════════════════════════════════════
# /dl — Download video as-is (no re-encode), any site yt-dlp supports
#       (covers everything Video DownloadHelper does, and more)
# ════════════════════════════════════════════════════════════════════

VIDEO_DL_PATH = os.getenv("VIDEO_DL_PATH", "/app/downloads/video")
# Telegram bots can send documents up to 50 MB
TG_SEND_LIMIT_MB = 50

def _mb(size_bytes: int) -> str:
    return f"{size_bytes / 1024 / 1024:.1f} MB" if size_bytes > 1024 * 1024 else f"{size_bytes / 1024:.1f} KB"

async def _deliver_downloaded_video(status_msg, path, title, size):
    """Send the downloaded file to chat as a document (original bytes, as-is).

    Deletes the server copy after a successful send; keeps it on
    downloads/video/ when the send fails or the file exceeds the 50 MB
    bot-upload limit.
    """
    size_str = _mb(size)
    host_path = os.path.abspath(path).replace("/app/", "/home/pbr/apps/scribe-bot/")

    if size <= TG_SEND_LIMIT_MB * 1024 * 1024:
        await status_msg.edit_text(
            f"✅ Downloaded: {title} ({size_str})\n📤 Sending to your device...",
            parse_mode=None,
        )
        try:
            with open(path, "rb") as f:
                await status_msg.reply_document(
                    document=f,
                    filename=os.path.basename(path),
                    caption=f"{title} ({size_str})",
                    parse_mode=None,
                )
            # Already delivered to the device — remove the server copy
            os.remove(path)
            logger.info(f"dl sent {os.path.basename(path)} ({size_str}) — cleaned up")
            return
        except Exception as e:
            logger.warning(f"dl Telegram send failed, keeping server copy: {e}")
            await status_msg.edit_text(
                f"✅ Downloaded: {title} ({size_str})\n"
                f"📤 Send to chat failed ({str(e)[:100]}) — kept on server:\n{host_path}",
                parse_mode=None,
            )
    else:
        # Too big for Telegram 50 MB — it stays saved on the server/share
        await status_msg.edit_text(
            f"✅ Downloaded and saved: {title} ({size_str})\n"
            f"📁 Too big for Telegram (50 MB limit) — saved on server:\n{host_path}",
            parse_mode=None,
        )
        logger.info(f"dl saved {os.path.basename(path)} ({size_str}) — kept on server")

async def dl_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Download a video as-is and send it back / save it on the device.

    Usage: /dl <url>
    Saves the original file to <host>/apps/scribe-bot/downloads/video/ and
    sends it as a Telegram document when it fits the 50 MB bot-upload limit.
    """
    args = context.args
    if not args:
        await update.message.reply_text(
            "Usage: /dl <url>\n\n"
            "Downloads the video as-is (original streams, no re-encode) and saves it "
            "to downloads/video/ on the server. Files under 50 MB are also sent back "
            "here to your device."
        )
        return

    url = args[0]
    if not url.startswith("http"):
        await update.message.reply_text("❌ Please send a valid URL.")
        return

    if is_framex_url(url):
        await framex_offer(update.message, context, url)
        return

    status_msg = await update.message.reply_text("⬇️ Downloading video as-is (original quality)...")

    try:
        # Run the blocking yt-dlp call off the event loop so the bot keeps working
        path, title, size = await asyncio.to_thread(
            download_video_original, url, VIDEO_DL_PATH, COOKIES_FILE
        )
    except Exception as e:
        logger.error(f"/dl failed for {url}: {e}")
        await status_msg.edit_text(f"❌ Download failed: {str(e)[:200]}")
        return

    await _deliver_downloaded_video(status_msg, path, title, size)


async def _process_download_video(context, url, status_msg):
    """Queued variant of /dl (triggered by the ⬇️ button on link keyboards)."""
    PROCESSING_STATUS["active"] = True
    start_job(url)

    try:
        await update_status(status_msg, "⬇️ Downloading video as-is (original quality)...")
        path, title, size = await asyncio.to_thread(
            download_video_original, url, VIDEO_DL_PATH, COOKIES_FILE
        )
        await _deliver_downloaded_video(status_msg, path, title, size)
    except Exception as e:
        logger.error(f"Download-button job failed for {url}: {e}")
        h = _url_hash(url)
        retry_keyboard = InlineKeyboardMarkup([[InlineKeyboardButton("🔄 Retry", callback_data=f"retry_{h}")]])
        context.bot_data[h] = {"url": url, "is_media": True, "is_ig": is_instagram_url(url), "mode": "dl"}
        error_msg = f"❌ ScribeBot error: {str(e)[:200]}"
        await update_status(status_msg, error_msg)
        await status_msg.reply_text(error_msg, parse_mode=None, reply_markup=retry_keyboard)

    finally:
        reset_job()
        PROCESSING_STATUS["active"] = False
        PROCESSING_STATUS["last_complete_time"] = asyncio.get_event_loop().time()
        logger.info(f"⏱️ Cooldown: sleeping {COOLDOWN_SECONDS}s before next request...")
        await asyncio.sleep(COOLDOWN_SECONDS)


# ════════════════════════════════════════════════════════════════════
# /help — List all commands
# ════════════════════════════════════════════════════════════════════

async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Show all available commands."""
    msg = (
        "**📋 ScribeBot Commands**\n\n"
        "**Media Processing**\n"
        "• Send any **URL** — YouTube, TikTok, IG, Reddit, news article\n"
        "• Send **video/audio/voice** files directly\n"
        "• Send **photos** for OCR\n\n"
        "**Slash Commands**\n"
        "`/start` — Welcome message & backend info\n"
        "`/scan` — Scan inbox for unprocessed files\n"
        "`/status` — Check current job status\n"
        "`/stop` — Cancel current/queued jobs\n"
        "`/models` — Show active AI backend\n"
        "`/switch` — Toggle AI backend\n"
        "`/convert <url>` — Download YouTube as MP3\n"
        "`/dl <url>` — Download video as-is (original quality, any site)\n"
        "`/dl <framextv link>` — frameXTV: pick quality + audio, saved to downloads/video/\n"
        "**Panorama Stitch**\n"
        "`/pano [DSCxxxxx]` — Start pano stitch from Taildrop JPGs\n"
        "`/pstatus` — Show live pano progress (includes job ID)\n"
        "`/delete` — Delete Taildrop JPGs used for last pano\n\n"
        "**Tips**\n"
        "• `/pano` auto-polls progress — no need to type `/pstatus` repeatedly\n"
        "• `/delete` only removes JPGs from the last `/pano` run\n"
        "• Max 20 files per pano stitch"
    )
    await update.message.reply_text(msg, parse_mode=None)


# ════════════════════════════════════════════════════════════════════
# /pano — Panorama stitch from Taildrop
# ════════════════════════════════════════════════════════════════════

PHOTO_TOOLS_API = "http://172.17.0.1:8765"
TAILDROP_DIR = "/home/pbr/documents/taildrop"

# Track the last pano JPGs and job ID — so /delete and /pstatus know what to reference
LAST_PANO_FILES: list[str] | None = None
LAST_PANO_JOB_ID: str | None = None

async def pano_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Trigger a panorama stitch from the latest Taildrop JPG.

    Usage: /pano [DSC06593]
    If no filename provided, scans Taildrop for the latest JPG.
    """
    args = context.args
    filename = args[0] if args else ""

    status_msg = await update.message.reply_text("🔍 Scanning Taildrop for panorama...")

    try:
        import httpx
        async with httpx.AsyncClient(timeout=10) as client:
            payload = {"filename": filename}
            resp = await client.post(f"{PHOTO_TOOLS_API}/api/pano", json=payload)

        if resp.status_code != 200:
            error = resp.json().get("detail", resp.text)
            await status_msg.edit_text(f"❌ Pano API error: {error[:200]}")
            return

        data = resp.json()
        files_list = data.get("source_files", [])
        file_count = data.get("arw_files", 0)
        dsc_nums = data.get("dsc_numbers", [])
        job_id = data.get("job_id", "")

        # Track ALL JPGs and job ID for this pano
        global LAST_PANO_FILES, LAST_PANO_JOB_ID
        import glob
        all_jpgs = sorted(glob.glob(os.path.join(TAILDROP_DIR, "*.jpg")), key=os.path.getmtime)
        LAST_PANO_FILES = [os.path.basename(f) for f in all_jpgs]
        LAST_PANO_JOB_ID = job_id

        dsc_str = ", ".join(f"DSC{n:05d}" for n in dsc_nums[:10])
        if len(dsc_nums) > 10:
            dsc_str += f" … and {len(dsc_nums) - 10} more"

        msg = (
            f"✅ Pano stitch started!\n\n"
            f"📸 {file_count} files: {dsc_str}\n"
            f"📋 Files:\n" + "\n".join(f"  • {f}" for f in files_list[:10])
        )
        if len(files_list) > 10:
            msg += f"\n  ... and {len(files_list) - 10} more"

        await status_msg.edit_text(msg, parse_mode=None)

        # ── Auto-poll progress in background ──────────────────────
        async def poll_progress(msg_obj, jid):
            """Poll job status every 5s and update the message until done."""
            import httpx
            for _ in range(120):  # max 10 min polling
                await asyncio.sleep(5)
                with contextlib.suppress(Exception):  # keep polling — transient errors happen
                    async with httpx.AsyncClient(timeout=10) as c:
                        r = await c.get(f"{PHOTO_TOOLS_API}/api/jobs/{jid}")
                    if r.status_code != 200:
                        continue
                    job = r.json()
                    st = job.get("status", "unknown")
                    pct = job.get("progress", 0)
                    log = job.get("log", [])
                    last_line = log[-1] if log else ""

                    bar = _progress_bar(pct)
                    poll_msg = f"📸 **Pano progress** `{jid}`\n\n{bar}\n\n**Status:** {st}"
                    if last_line:
                        poll_msg += f"\n**Last:** `{last_line[:100]}`"

                    if st == "done":
                        tiff = job.get("output_tiff", "")
                        preview = job.get("preview_jpg", "")
                        if tiff:
                            poll_msg += f"\n✅ **Complete!**\n`{tiff}`"
                        await msg_obj.edit_text(poll_msg, parse_mode=None)
                        # Send the preview image as a photo
                        if preview and os.path.exists(preview):
                            try:
                                with open(preview, "rb") as f:
                                    await msg_obj.reply_photo(
                                        photo=f,
                                        caption=f"📸 **Pano `{jid}` complete**\n\n`{tiff}`" if tiff else f"📸 **Pano `{jid}` complete**",
                                        parse_mode=None,
                                    )
                            except Exception as e:
                                logger.warning(f"Failed to send preview for {jid}: {e}")
                        return
                    elif st in ("failed", "cancelled"):
                        poll_msg += f"\n❌ **{st.capitalize()}**"
                        await msg_obj.edit_text(poll_msg, parse_mode=None)
                        return

                    await msg_obj.edit_text(poll_msg, parse_mode=None)

        asyncio.create_task(poll_progress(status_msg, job_id))

    except httpx.ConnectError:
        await status_msg.edit_text("❌ Cannot reach photo-tools API. Is the server running?")
    except Exception as e:
        await status_msg.edit_text(f"❌ Error: {str(e)[:200]}")


# /delete — Delete the last Taildrop JPG used for pano
# ════════════════════════════════════════════════════════════════════

async def delete_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Delete ALL Taildrop JPGs that were used for the last pano stitch."""
    global LAST_PANO_FILES

    if not LAST_PANO_FILES:
        await update.message.reply_text("ℹ️ No pano JPGs to delete. Run /pano first.")
        return

    deleted = []
    not_found = []
    for fname in LAST_PANO_FILES:
        jpg_path = os.path.join(TAILDROP_DIR, fname)
        if os.path.exists(jpg_path):
            try:
                os.remove(jpg_path)
                deleted.append(fname)
            except Exception as e:
                not_found.append(f"{fname} ({e})")
        else:
            not_found.append(fname)

    parts = []
    if deleted:
        parts.append(f"✅ Deleted {len(deleted)} JPG(s) from Taildrop.")
    if not_found:
        parts.append(f"⚠️ {len(not_found)} already gone.")

    await update.message.reply_text("\n".join(parts) if parts else "ℹ️ Nothing to delete.")
    logger.info(f"/delete: removed {deleted}, already missing {not_found}")
    LAST_PANO_FILES = None


# /pstatus — Check pano progress
# ════════════════════════════════════════════════════════════════════

async def pstatus_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Show progress of the last pano stitch."""
    global LAST_PANO_JOB_ID

    if not LAST_PANO_JOB_ID:
        await update.message.reply_text("ℹ️ No pano job to check. Run /pano first.")
        return

    try:
        import httpx
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(f"{PHOTO_TOOLS_API}/api/jobs/{LAST_PANO_JOB_ID}")

        if resp.status_code != 200:
            await update.message.reply_text(f"❌ Could not fetch job status (HTTP {resp.status_code})")
            return

        job = resp.json()
        status = job.get("status", "unknown")
        pct = job.get("progress", 0)
        log = job.get("log", [])
        last_line = log[-1] if log else ""

        bar = _progress_bar(pct)

        msg = f"📸 **Pano progress** `{LAST_PANO_JOB_ID}`\n\n{bar}\n\n**Status:** {status}"
        if last_line:
            msg += f"\n**Last:** `{last_line[:100]}`"

        if status == "done":
            tiff = job.get("output_tiff", "")
            if tiff:
                msg += f"\n✅ **Complete!**\n`{tiff}`"
            # Send preview as a photo
            preview = job.get("preview_jpg", "")
            if preview and os.path.exists(preview):
                try:
                    with open(preview, "rb") as f:
                        await update.message.reply_photo(
                            photo=f,
                            caption=f"📸 **Pano `{LAST_PANO_JOB_ID}` complete**\n\n`{tiff}`" if tiff else f"📸 **Pano `{LAST_PANO_JOB_ID}` complete**",
                            parse_mode=None,
                        )
                except Exception as e:
                    logger.warning(f"Failed to send preview for {LAST_PANO_JOB_ID}: {e}")
        elif status == "failed":
            msg += f"\n❌ **Failed**"

        await update.message.reply_text(msg, parse_mode=None)

    except httpx.ConnectError:
        await update.message.reply_text("❌ Cannot reach photo-tools API. Is the server running?")
    except Exception as e:
        await update.message.reply_text(f"❌ Error: {str(e)[:200]}")


API_PORT = int(os.getenv("API_PORT", "8920"))


# ── HTTP API handlers ────────────────────────────────────────────────

async def api_health(request: web.Request) -> web.Response:
    """GET /health — alive check."""
    return web.json_response({"status": "ok", "service": "scribe-bot"})


async def api_process(request: web.Request) -> web.Response:
    """POST /process — enqueue a media URL or webpage for processing.

    Body (JSON):
      {"url": "...", "mode": "full|audio|raw|scrape", "source_type": "url_media|webpage"}
        - mode defaults to "full"
        - source_type defaults to "url_media" (auto-detected if ends with scrape)
    Returns: {"job_id": "...", "position": N, "status": "queued"}
    """
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "invalid JSON body"}, status=400)

    url = data.get("url")
    if not url:
        return web.json_response({"error": "url is required"}, status=400)

    mode = data.get("mode", "full")
    source_type = data.get("source_type")

    # Auto-detect source type if not specified
    if not source_type:
        source_type = "webpage" if mode == "scrape" else "url_media"
    elif source_type not in ("url_media", "webpage"):
        return web.json_response({"error": "source_type must be url_media or webpage"}, status=400)

    # We don't have a real chat/status_msg for API — use a dummy
    class DummyStatusMsg:
        chat_id = 0
        async def reply_text(self, text, **kwargs):
            logger.info(f"[API reply] {text[:100]}")
        async def edit_text(self, text, **kwargs):
            pass

    status_msg = DummyStatusMsg()

    job = JobSpec(
        source_type=source_type,
        chat_id=0,
        url=url,
        mode=mode if source_type == "url_media" else None,
        status_msg=status_msg,  # type: ignore
    )
    pos = job_queue.enqueue(job)

    return web.json_response({
        "job_id": job.job_id,
        "position": pos,
        "status": "queued",
    })


async def api_status(request: web.Request) -> web.Response:
    """GET /status/{job_id} — check job status."""
    job_id = request.match_info.get("job_id", "")
    summary = job_queue.get_all_jobs_summary()

    # Check active
    active = job_queue.get_active()
    if active and active.job_id == job_id:
        resp = {
            "job_id": job_id,
            "status": "processing",
            "step": CURRENT_JOB.get("step", "unknown"),
        }
        if CURRENT_JOB.get("total_chunks"):
            resp["chunk"] = CURRENT_JOB.get("chunk", 0)
            resp["total_chunks"] = CURRENT_JOB["total_chunks"]
        if CURRENT_JOB.get("saved_path"):
            resp["saved_path"] = CURRENT_JOB["saved_path"].replace("/app/obsidian/", "/home/pbr/obsidian/")
            resp["status"] = "done"
        return web.json_response(resp)

    # Check queued
    for qj in job_queue.get_queued():
        if qj.job_id == job_id:
            return web.json_response({
                "job_id": job_id,
                "status": "queued",
            })

    return web.json_response({"job_id": job_id, "status": "not_found"}, status=404)


async def api_convert(request: web.Request) -> web.Response:
    """POST /convert — download YouTube video as MP3 and return the file path.

    Body (JSON):
      {"url": "https://youtube.com/watch?v=..."}

    Returns: {"title": "...", "mp3_path": "...", "size_bytes": N, "status": "ok"}
    The MP3 is saved to MP3_OUTPUT_PATH and NOT cleaned up automatically.
    """
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "invalid JSON body"}, status=400)

    url = data.get("url")
    if not url:
        return web.json_response({"error": "url is required"}, status=400)

    try:
        mp3_path, title = download_mp3(url, MP3_OUTPUT_PATH, COOKIES_FILE)
        file_size = os.path.getsize(mp3_path)
        logger.info(f"API /convert: {title} → {mp3_path} ({file_size} bytes)")
        return web.json_response({
            "status": "ok",
            "title": title,
            "mp3_path": mp3_path,
            "size_bytes": file_size,
        })
    except Exception as e:
        logger.error(f"API /convert failed: {e}")
        return web.json_response({"error": str(e)[:200]}, status=500)


async def api_dl(request: web.Request) -> web.Response:
    """POST /dl — download a video as-is and save it under downloads/video/.

    Body (JSON):
      {"url": "https://..."}

    Returns: {"status": "ok", "title": "...", "video_path": "...", "host_path":
    "...", "size_bytes": N}. The file is NOT cleaned up automatically; the
    host_path is reachable via the scribe-bot downloads folder on the host.
    """
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "invalid JSON body"}, status=400)

    url = data.get("url")
    if not url:
        return web.json_response({"error": "url is required"}, status=400)

    if is_framex_url(url):
        try:
            plan = await asyncio.to_thread(framex_build_plan, url)
            quality = data.get("quality") or "best"
            audio = data.get("audio")
            path, size, srt = await asyncio.to_thread(
                framex_download, plan, VIDEO_DL_PATH, quality, audio
            )
            host_path = os.path.abspath(path).replace("/app/", "/home/pbr/apps/scribe-bot/")
            logger.info(f"API /dl frameXTV: {plan['title']} [{quality}] → {path} ({size} bytes)")
            return web.json_response({
                "status": "ok",
                "title": plan["title"],
                "year": plan.get("year") or "",
                "quality": quality,
                "qualities": [q["key"] for q in plan["qualities"]],
                "audios": [a["key"] for a in plan["audios"] if a.get("playlist")],
                "video_path": path,
                "srt_path": srt,
                "host_path": host_path,
                "size_bytes": size,
            })
        except Exception as e:
            logger.error(f"API /dl frameXTV failed: {e}")
            return web.json_response({"error": str(e)[:300]}, status=500)

    try:
        path, title, size = await asyncio.to_thread(
            download_video_original, url, VIDEO_DL_PATH, COOKIES_FILE
        )
        host_path = os.path.abspath(path).replace("/app/", "/home/pbr/apps/scribe-bot/")
        logger.info(f"API /dl: {title} → {path} ({size} bytes)")
        return web.json_response({
            "status": "ok",
            "title": title,
            "video_path": path,
            "host_path": host_path,
            "size_bytes": size,
        })
    except Exception as e:
        logger.error(f"API /dl failed: {e}")
        return web.json_response({"error": str(e)[:200]}, status=500)


# ── Modified entry point ─────────────────────────────────────────────

if __name__ == "__main__":
    application = ApplicationBuilder().token(TG_TOKEN).build()

    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("scan", scan_command))
    application.add_handler(CommandHandler("status", status_command))
    application.add_handler(CommandHandler("models", models_command))
    application.add_handler(CommandHandler("stop", stop_command))
    application.add_handler(CommandHandler("switch", switch_command))
    application.add_handler(CommandHandler("convert", convert_command))
    application.add_handler(CommandHandler("dl", dl_command))
    application.add_handler(CommandHandler("pano", pano_command))
    application.add_handler(CommandHandler("delete", delete_command))
    application.add_handler(CommandHandler("pstatus", pstatus_command))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(CallbackQueryHandler(mode_callback, pattern="^mode_"))
    application.add_handler(CallbackQueryHandler(framex_callback, pattern="^fx"))
    application.add_handler(CallbackQueryHandler(retry_callback, pattern="^retry_"))
    application.add_handler(CallbackQueryHandler(upload_mode_callback, pattern="^upload_"))
    application.add_handler(CallbackQueryHandler(inbox_callback, pattern="^inbox_"))
    application.add_handler(MessageHandler(filters.TEXT & (~filters.COMMAND), handle_message))
    application.add_handler(MessageHandler(filters.VIDEO | filters.AUDIO | filters.VOICE | filters.Document.ALL, handle_upload))
    application.add_handler(MessageHandler(filters.PHOTO, handle_photo))

    async def run_both():
        # Start aiohttp API server
        web_app = web.Application()
        web_app.router.add_get("/health", api_health)
        web_app.router.add_post("/process", api_process)
        web_app.router.add_get("/status/{job_id}", api_status)
        web_app.router.add_post("/convert", api_convert)
        web_app.router.add_post("/dl", api_dl)

        runner = web.AppRunner(web_app)
        await runner.setup()
        site = web.TCPSite(runner, "0.0.0.0", API_PORT)
        await site.start()
        logger.info(f"HTTP API listening on 0.0.0.0:{API_PORT}")

        # Telegram slash-command menu (what shows in the bot's /commands UI)
        await application.bot.set_my_commands([
            BotCommand("start", "Welcome & backend info"),
            BotCommand("dl", "Download a video as-is: /dl <url>"),
            BotCommand("convert", "YouTube → MP3: /convert <url>"),
            BotCommand("scan", "Scan inbox for unprocessed files"),
            BotCommand("status", "Current job status & queue"),
            BotCommand("stop", "Cancel current/queued jobs"),
            BotCommand("models", "Show active AI backend"),
            BotCommand("switch", "Toggle AI backend"),
            BotCommand("pano", "Panorama stitch: /pano [DSCxxxxx]"),
            BotCommand("pstatus", "Live pano progress"),
            BotCommand("delete", "Delete last pano's JPGs"),
            BotCommand("help", "List all commands"),
        ])

        # Start Telegram bot with polling
        await application.initialize()
        await application.start()
        await application.updater.start_polling()
        logger.info("Telegram bot started (polling)")

        # Start background job worker
        asyncio.create_task(worker_loop(application))
        logger.info("Worker loop started")

        # Run forever
        await asyncio.Event().wait()

    try:
        asyncio.run(run_both())
    except KeyboardInterrupt:
        logger.info("Shutting down...")
