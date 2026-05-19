# ScribeBot 🤖📝

A private Telegram bot that **transcribes audio & video** using [faster-whisper](https://github.com/SYSTRAN/faster-whisper) and **summarizes** with Ollama, outputting rich, searchable HTML notes.

Built for personal use on a low-power homeserver (Intel i5-8500T, 2 CPU cores, 2GB RAM cap).

---

## Features

| Feature | Description |
|---------|-------------|
| 🎙️ **Voice / Audio / Video Uploads** | Send files directly in Telegram. Auto-detects duration and chooses the right pipeline. |
| 🔗 **URL Processing** | Paste YouTube links or direct audio/video URLs. |
| 📁 **Server Inbox (`/scan`)** | Bypass Telegram's 20MB limit. Drop files in a host folder and process from chat. |
| ✂️ **Auto-Chunking** | Files >5 minutes are split into 5-minute segments, transcribed & summarized individually, then consolidated into one final note. |
| 🖼️ **Vision-Enhanced Summaries** | For chunked video, extracts frames from each segment to give the LLM visual context. |
| ⏱️ **Job Visibility (`/status`, `/stop`)** | Check what's running or cancel a long job mid-flight. |
| 🗑️ **Automatic Cleanup** | All temp files (downloads, chunks, frames) deleted immediately after use. |
| 📝 **Rich HTML Notes** | Outputs clean, collapsible HTML notes saved to your Obsidian vault (or any folder). |

---

## Architecture

```
User (Telegram)
       │
       ▼
┌─────────────────┐    ┌─────────────────┐
│  URL / Upload   │    │   /scan inbox   │
│  (mode select)  │    │  (file select)  │
└────────┬────────┘    └────────┬────────┘
         │                      │
         └──────────┬───────────┘
                    ▼
          ┌─────────────────┐
          │    JobQueue     │  ◀──  FIFO async queue
          │  (JobSpec obj)  │       (handles all sources)
          └────────┬────────┘
                   │
                   ▼
          ┌─────────────────┐
          │   Worker Loop   │  ◀──  background asyncio task
          │  sequential run │       (acquires PROCESSING_LOCK)
          └────────┬────────┘
                   │
     ┌─────────────┼─────────────┐
     │             │             │
     ▼             ▼             ▼
┌────────┐   ┌─────────┐   ┌───────────┐
│_process│   │_process │   │_process   │
│_video   │   │_uploaded│   │_webpage   │
│         │   │_file    │   │           │
└────┬────┘   └────┬────┘   └─────┬─────┘
     │             │              │
     │    ┌────────┴──────────────┤
     │    │                       │
     ▼    ▼                       ▼
┌─────────────────┐    ┌─────────────────┐
│faster-whisper   │    │   Segmenter     │
│(transcription)  │    │ (ffmpeg chunk)  │
└────────┬────────┘    └────────┬────────┘
         │                      │
         └──────────┬───────────┘
                    ▼
           ┌─────────────────┐
           │     Ollama      │
           │ (gemini-3-flash)│
           └────────┬────────┘
                    │
                    ▼
           ┌─────────────────┐
           │   Obsidian      │
           │  HTML Notes     │
           └─────────────────┘
```

**Key change (v1.1):** All incoming requests now enqueue into `JobQueue` instead of blocking on `PROCESSING_LOCK`. A background `worker_loop` dequeues and runs jobs one-at-a-time. This means you can `/scan`, choose a file, `/scan` again, and drop a URL while the first job is still processing — they queue up and run sequentially.

---

## Commands

| Command | Description |
|---------|-------------|
| `/start` | Show welcome message and available commands |
| `/status` | Show active job: filename, step, chunk progress, elapsed time, **and saved HTML path** |
| `/stop` | Cancel the active job, or cancel all queued jobs for this chat |
| `/scan` | List files in the server inbox (`/home/pbr/scribe-inbox/`) for processing |

---

## Workflows

### 1. Telegram Upload (≤20 MB)
Simply send an **audio**, **video**, or **voice message** to the bot.

The bot will ask:
> **🎙️ Transcribe + Summarize** — Full pipeline (transcript + LLM summary)
> **📝 Transcript Only** — Just the raw transcript

**Tip:** Voice messages are heavily compressed by Telegram and usually well under 5 MB — perfect for quick notes.

### 2. Server Inbox (>20 MB or bulk files)
For large files that exceed Telegram's Bot API limit:

```bash
# On your server (or via SFTP/rsync)
cp my-61-minute-interview.m4a /home/pbr/scribe-inbox/
```

Then in Telegram:
```
/scan
```

The bot lists inbox files with sizes. Tap **🎙️ Transcribe + Summarize** or **📝 Transcript Only** to start.

### 3. YouTube / URL
Paste any supported link directly in chat:
```
https://www.youtube.com/watch?v=...
```

The bot downloads, checks duration, and routes to single-pass or chunked pipeline automatically.

---

## Chunking Pipeline (Files >5 Minutes)

To preserve accuracy and avoid LLM context loss on long media:

1. **Split** — FFmpeg divides the file into ~5-minute chunks
2. **Transcribe** — Each chunk transcribed independently (async, non-blocking)
3. **Frame Extract** — For video, one frame per chunk is captured for visual context
4. **Summarize** — Each chunk's transcript (± frame) is summarized by Ollama
5. **Consolidate** — All chunk summaries are fed to the LLM for a unified final summary
6. **Output** — One HTML note with:
   - Consolidated summary at the top
   - Collapsible per-segment summaries (with frames)
   - Full transcript at the bottom

---

## Model Configuration

| Component | Setting | Notes |
|-----------|---------|-------|
| **Transcription** | `small` (244M params) | ~10% WER, ~4× real-time on this CPU |
| **Quantization** | `int8` | CPU-optimized |
| **Summarization** | `gemini-3-flash-preview:cloud` via Ollama | 1,048,576 token context window |
| **Chunk Size** | 5 minutes | Threshold for auto-segmentation |
| **Max Frames** | 5 per note | Embedded in final HTML for visual reference |

### Why `small`?
On this hardware (Intel i5-8500T, 2 cores, 2GB RAM), `small` is the accuracy/speed/RAM sweet spot:

| Model | Size | WER | Speed | RAM Risk |
|-------|------|-----|-------|----------|
| `tiny` | 39M | ~18% | 10× | Safe |
| `base` | 74M | ~14% | 7× | Safe |
| `small` | 244M | ~10% | 4× | **Safe** ✅ |
| `medium` | 769M | ~8% | 2× | Borderline |
| `large-v3` | 1.5B | ~5% | 1× | OOM likely |
| `large-v3-turbo` | 809M | ~7% | 8× | OOM risk in 2GB |

A 1-hour file takes roughly 1 hour to process end-to-end with `small`.

---

## Tech Stack

- **Runtime:** Docker + Docker Compose
- **Bot Framework:** `python-telegram-bot` (v20+)
- **Transcription:** `faster-whisper` (CTranslate2 backend)
- **Chunking:** `ffmpeg` + `ffprobe`
- **LLM:** Ollama (local/remote endpoint)
- **Output:** Custom HTML generator (Obsidian-compatible)
- **Language:** Python 3.11+

---

## Project Structure

```
.
├── main.py                  # Telegram bot handlers, routing, job control
├── docker-compose.yml       # Service definition with CPU/RAM limits
├── Dockerfile               # Container build
├── config.env               # Secrets (NOT in git) — TG_TOKEN, OLLAMA_URL, etc.
├── .gitignore               # Excludes env files, temp dirs, generated notes
├── utils/
│   ├── transcriber.py       # faster-whisper wrapper (async thread offload)
│   ├── segmenter.py         # FFmpeg chunking & frame extraction
│   ├── ollama_client.py     # LLM summarization + chunk consolidation
│   ├── obsidian.py          # HTML note generation
│   ├── rate_limiter.py      # Job tracking for /status, /stop
│   ├── job_queue.py         # Async FIFO queue + JobSpec dataclass
│   ├── downloader.py        # URL media download (yt-dlp)
│   └── ...                  # scraper, vision agent, etc.
├── downloads/               # Temp downloads (gitkeep, cleaned after use)
├── frames/                  # Temp frames (gitkeep, cleaned after use)
├── inbox/                   # Temp copies of /scan files (gitkeep)
└── obsidian/                # Output HTML notes (host-mounted)
```

---

## Environment Variables (`config.env`)

```bash
TG_TOKEN=your_telegram_bot_token
OLLAMA_URL=http://172.17.0.1:11434
OLLAMA_MODEL=gemini-3-flash-preview:cloud
WHISPER_MODEL=small
WHISPER_DEVICE=cpu
WHISPER_COMPUTE_TYPE=int8
WHISPER_LANGUAGE=None      # 'en' = force English, 'ms' = Malay, None = auto-detect
DEFAULT_CPU_THREADS=0      # 0 = faster-whisper auto
INBOX_PATH=/app/inbox/
OBSIDIAN_PATH=/app/obsidian/
```

---

## Deployment

```bash
# Clone
git clone git@github.com:something-jujubee/ScribeBot.git
cd ScribeBot

# Configure secrets
cp config.env.example config.env
nano config.env

# Build & run
docker compose up --build -d

# View logs
docker compose logs -f scribe-bot
```

---

## Limitations

- **20 MB upload cap** — Telegram Bot API hard limit. Use `/scan` inbox for larger files.
- **CPU-bound transcription** — No GPU on this server. Long files take time.
- **No multi-user isolation** — Built for single-owner use. Job state is global, but queue is FIFO across all chats.
- **Indirect file hosts** — JumpShare, Filemail, WeTransfer, etc. serve viewer pages, not direct files. The bot cannot download from these.

---

## License

Private / Personal use. Not open source.

---

Built with patience for slow CPUs. 🐢🔥
