import os
import shutil
import hashlib
import logging
import asyncio
import tempfile
import time
from dotenv import load_dotenv
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters, ContextTypes, CallbackQueryHandler

from utils.downloader import download_audio, download_video_lowres
from utils.frame_extractor import extract_frames
from utils.ai_agent import is_generic_title
from utils.ollama_client import (
    summarize_text,
    summarize_article,
    generate_title,
    extract_tags,
    select_key_frames,
    summarize_chunk,
    consolidate_summaries,
)
from utils.transcriber import async_transcribe as transcribe_audio
from utils.obsidian import save_as_html, save_webpage_as_html, save_uploaded_as_html, save_consolidated_chunks_html
from utils.rate_limiter import PROCESSING_LOCK, PROCESSING_STATUS, COOLDOWN_SECONDS, CURRENT_JOB, reset_job, start_job, update_job_step
from utils.job_queue import get_job_queue, JobSpec
from utils.scraper import is_media_url, scrape_url
from utils.segmenter import (
    get_media_duration,
    split_media_into_chunks,
    extract_chunk_frame,
    cleanup_chunks,
)

# ── Load environment ───────────────────────────────────────────────
load_dotenv("config.env")

TG_TOKEN = os.getenv("TG_BOT_TOKEN")
OBSIDIAN_PATH = os.getenv("OBSIDIAN_PATH")
DOWNLOADS_PATH = os.getenv("DOWNLOADS_PATH")
COOKIES_FILE = os.getenv("COOKIES_FILE")
FRAMES_PATH = os.getenv("FRAMES_PATH", "/app/frames")
INBOX_PATH = os.getenv("INBOX_PATH", "/app/inbox")

job_queue = get_job_queue()

current_model = os.getenv("DEFAULT_MODEL", "gemini-2.0-flash-lite")

logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', level=logging.INFO
)
logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════════════
# Bot commands
# ════════════════════════════════════════════════════════════════════

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Hi! I'm ScribeBot 🎙️. Send me a YouTube, TikTok, IG link and "
        "I'll turn it into a rich HTML note with screenshots and transcription. ✍️\n\n"
        "You can also send me video, audio, or voice messages directly. "
        "Long files (\u003e5 min) are auto-split into segments for full context preservation.\n\n"
        "I can also scrape Reddit posts and news articles — send me any link!\n\n"
        "Backend: Ollama (Gemini 3 Flash via Ollama) + faster-whisper (local transcription)"
    )


async def models_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = f"Currently using: {current_model}\nBackend: Ollama (local)\nTranscription: faster-whisper (small, CPU int8)"
    await update.message.reply_text(msg)


async def model_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    model_id = query.data.replace("model_", "")
    await query.edit_message_text(f"Audio model set to: {model_id} (via Ollama)")


# ════════════════════════════════════════════════════════════════════
# Message / URL handler
# ════════════════════════════════════════════════════════════════════

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    url = update.message.text
    if not url.startswith("http"):
        await update.message.reply_text("Please send a valid URL.")
        return

    h = _url_hash(url)
    is_media = is_media_url(url)
    context.bot_data[h] = {"url": url, "is_media": is_media}

    if is_media:
        keyboard = InlineKeyboardMarkup([
            [InlineKeyboardButton("🖼️ Full Note (audio + screenshots)", callback_data=f"mode_full_{h}")],
            [InlineKeyboardButton("🎙️ Audio Only (no screenshots)", callback_data=f"mode_audio_{h}")],
            [InlineKeyboardButton("📝 Transcript Only (raw)", callback_data=f"mode_raw_{h}")],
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

    if is_media:
        label = "Full Note" if mode == "full" else "Audio Only" if mode == "audio" else "Transcript Only"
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
    }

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
    mode = parts[1]  # summary | raw
    h = "_".join(parts[2:])
    stored = context.bot_data.get(h)
    if not stored:
        await query.edit_message_text("❌ File not found. Please send the file again.")
        return

    local_path = stored["local_path"]
    file_name = stored["file_name"]
    is_video = stored.get("is_video", False)

    await query.edit_message_text(f"⏳ Processing {file_name}...")
    status_msg = query.message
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
            try:
                job_queue.mark_done()
            except Exception:
                pass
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
    if is_media:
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
    mode = parts[1]  # summary | raw
    h = "_".join(parts[2:])
    stored = context.bot_data.get(f"inbox_{h}")
    if not stored:
        await query.edit_message_text("❌ File not found. Run /scan again.")
        return

    file_path = stored["path"]
    file_name = stored["name"]
    is_video = file_name.lower().endswith((".mp4", ".mkv", ".avi", ".mov", ".webm"))

    await query.edit_message_text(f"⏳ Processing {file_name}...")
    status_msg = query.message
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
    # No-op now — backend is locked to Ollama. Kept for backward compat.
    await update.message.reply_text("🔄 Backend is locked to Ollama (faster-whisper + Gemini 3 Flash via Ollama). No switching available.")


# ════════════════════════════════════════════════════════════════════
# Entry point
# ════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    async def _post_init(app):
        asyncio.create_task(worker_loop(app))

    application = ApplicationBuilder().token(TG_TOKEN).post_init(_post_init).build()

    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("scan", scan_command))
    application.add_handler(CommandHandler("status", status_command))
    application.add_handler(CommandHandler("models", models_command))
    application.add_handler(CommandHandler("stop", stop_command))
    application.add_handler(CommandHandler("switch", switch_command))
    application.add_handler(CallbackQueryHandler(mode_callback, pattern="^mode_"))
    application.add_handler(CallbackQueryHandler(retry_callback, pattern="^retry_"))
    application.add_handler(CallbackQueryHandler(upload_mode_callback, pattern="^upload_"))
    application.add_handler(CallbackQueryHandler(inbox_callback, pattern="^inbox_"))
    application.add_handler(MessageHandler(filters.TEXT & (~filters.COMMAND), handle_message))
    application.add_handler(MessageHandler(filters.VIDEO | filters.AUDIO | filters.VOICE | filters.Document.ALL, handle_upload))

    application.run_polling()
