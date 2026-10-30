# ScribeBot 🎙️

Media transcriber, summarizer, and OCR bot. Runs 100% locally via Ollama + faster-whisper.

## Architecture

```
Telegram ──→ ScribeBot ──→ faster-whisper (transcription)
  (bot)    │                   ↓
           │              Ollama (summarization / OCR)
           │                   ↓
           │         Obsidian vault (HTML notes)
           │
HTTP API ──┤ (port 8920)
(profiles) │
```

**Key stats:**
- **Transcription:** faster-whisper (small model, CPU int8) — multilingual (EN/MS/CN)
- **LLM:** Ollama (`ministral-3:14b-cloud`) — summary, tags, titles, vision
- **OCR:** Same Ollama model via vision API
- **Storage:** Self-contained HTML notes → Obsidian vault at `/home/pbr/obsidian/10_Personal/Research/Video Scribe/`

---

## Quick Start

```bash
# Start / restart
cd /home/pbr/apps/scribe-bot && docker compose up --build -d

# View logs
docker logs -f scribe-bot

# Stop
docker compose down
```

---

## Telegram Bot Commands

| Command | Description |
|---------|-------------|
| `/start` | Welcome message + current backend info |
| `/status` | Current job progress, queue depth, last completion time |
| `/stop` | Cancel current or queued jobs |
| `/convert <url>` | YouTube → MP3 download, sent back as audio |
| `/dl <url>` | Download video **as-is** (original streams, no re-encode). <50 MB → sent to chat; bigger → saved to `downloads/video/` |
| `/scan` | List files in inbox folder → pick to process or OCR |
| `/switch` | Show current LLM provider |
| `/models` | Show available models |

---

## Processing Modes

When you send a link (YouTube, TikTok, IG, Reddit, news article):

| Mode | What It Does |
|------|-------------|
| **Full Note** 🖼️ | Download audio + video → transcribe → extract frames → summarize → save HTML |
| **Audio Only** 🎙️ | Download audio only → transcribe → summarize → save HTML (no screenshots) |
| **Transcript Only** 📝 | Transcribe raw → return text inline (no summary, no save) |
| **Download Video (as-is)** ⬇️ | Grab the original video, send to chat (<50 MB) or save to `downloads/video/` |
| **Scrape & Summarize** 📄 | For webpages/Reddit: scrape content → summarize → save HTML with images |

### Long Videos (>5 min)

Auto-routed to **chunked processing**: split into 5-min segments → transcribe each → summarize each → consolidate all into one final HTML note.

---

### Instagram Links

IG links get three buttons:

| Button | What It Does |
|--------|--------------|
| **Audio Summary** 🎙️ | Fetch post → transcribe + summarize → Research note (no screenshots) |
| **Audio + Screenshot Summary** 🖼️ | Same, but extracts up to 3 key frames into the note |
| **Transcript Only** 📝 | Fetch post → return raw transcript/caption inline (no summary, no save) |

For video reels the transcript comes from audio; for photo/carousel posts the
bot reads each image via Ollama vision instead.

## OCR (Images & PDFs)

Send a photo or PDF, then tap the OCR button:

| Input | Button | What Happens |
|-------|--------|-------------|
| 📸 Photo | 🔍 OCR this photo | Image → Ollama vision → extracted text |
| 📄 PDF | 🔍 OCR this PDF | `pdftoppm` → each page as PNG → Ollama vision per page → combined text |

**Result:** Returned inline if <4000 chars. Saved to `inbox/` as `.txt` if longer.

**Dependencies:** `poppler-utils` (for `pdftoppm` PDF→PNG conversion)

---

## HTTP API (Port 8920)

Every profile on this VM can send jobs to ScribeBot via curl.

### POST /process

Enqueue a URL for processing. Returns immediately — job runs in the background.

```bash
# Process a YouTube video (default: full mode)
curl -X POST http://192.168.0.23:8920/process \
  -H "Content-Type: application/json" \
  -d '{"url":"https://youtu.be/..."}'

# → {"job_id":"20260607_42","position":1,"status":"queued"}
```

**Request body:**

```json
{
  "url": "https://...",          // required: the media URL or article link
  "mode": "full",                // optional: "full" | "audio" | "raw" | "scrape"
  "source_type": "url_media"     // optional: "url_media" | "webpage"
                                 //   auto-detected from mode if omitted
}
```

**Mode reference:**

| mode | source_type | What it does |
|------|-------------|-------------|
| `full` (default) | url_media | Audio + frames + summary → HTML note |
| `audio` | url_media | Audio only + summary → HTML note |
| `raw` | url_media | Transcript only (inline, no save) |
| `scrape` | webpage | Scrape webpage/Reddit → summary → HTML note |

### GET /health

Alive check:

```bash
curl http://192.168.0.23:8920/health
# → {"status":"ok","service":"scribe-bot"}
```

### GET /status/{job_id}

Check job progress:

```bash
curl http://192.168.0.23:8920/status/20260607_42

# Queued:
# → {"job_id":"20260607_42","status":"queued"}

# Processing:
# → {"job_id":"20260607_42","status":"processing","step":"Transcribing..."}

# Done (check from any profile's curl):
# → {"job_id":"20260607_42","status":"done","saved_path":"/home/pbr/obsidian/10_Personal/Research/Video Scribe/..."}
```

### For Profiles (one-liner)

Add this as a shell function:

```bash
# ~/.bashrc
scribebot() {
  curl -s -X POST http://192.168.0.23:8920/process \
    -H "Content-Type: application/json" \
    -d "{\"url\":\"$1\",\"mode\":\"${2:-full}\"}"
}
```

Then any profile can:

```bash
scribebot "https://youtu.be/..." full
scribebot "https://reddit.com/r/..." scrape
```

---

### POST /dl

Download a video **as-is** (no re-encode) from any site yt-dlp supports — that
covers every site Video DownloadHelper (dwhelper) does and more (~1700+
extractors, incl. HLS/DASH via the generic extractor).

```bash
curl -X POST http://192.168.0.23:8920/dl \
  -H "Content-Type: application/json" \
  -d '{"url":"https://example.com/page-with-video"}'
# → {"status":"ok","title":"...","video_path":"/app/downloads/video/...","host_path":"/home/pbr/apps/scribe-bot/downloads/video/...","size_bytes":N}
```

Files land in `downloads/video/` on the host and are **not** auto-deleted —
clean up manually when needed.

## Job Queue

- **FIFO** — one job at a time
- **Global lock** — prevents concurrent processing
- **60s cooldown** between jobs to keep CPU sane
- **Cancellable** — `/stop` command or manual cancellation
- Jobs survive the HTTP response — they run in the background until completion

---

## Development

### Project Structure

```
scribe-bot/
├── main.py                       # Bot logic, API server, entry point
├── Dockerfile                    # Container build
├── docker-compose.yml            # Service definition
├── config.env                    # Secrets & paths
├── utils/
│   ├── ocr.py                    # Vision OCR for images & PDFs
│   ├── transcriber.py            # faster-whisper async wrapper
│   ├── downloader.py             # yt-dlp audio/video download
│   ├── frame_extractor.py        # ffmpeg frame extraction
│   ├── scraper.py                # Webpage/Reddit scraping
│   ├── llm_router.py             # Ollama client wrapper
│   ├── ollama_client.py          # Ollama direct API calls
│   ├── ai_agent.py               # Generic title detection
│   ├── vision_agent.py           # Ollama vision calls
│   ├── segmenter.py              # 5-min chunk splitting
│   ├── job_queue.py              # FIFO async job queue
│   ├── obsidian.py               # HTML note generation
│   └── rate_limiter.py           # Lock, cooldown, job tracking
└── downloads/                    # Temp downloaded media
```

### Adding Features

1. Add your logic to a new `utils/*.py` file
2. Import in `main.py`
3. Wire up callbacks or API routes
4. Rebuild: `docker compose up --build -d`

### Health Check

```bash
# Verify Ollama connectivity from inside container
docker exec scribe-bot python3 -c "
import requests
r = requests.get('http://172.17.0.1:11434/api/tags', timeout=5)
models = [m['name'] for m in r.json()['models']]
print(f'Ollama OK ({len(models)} models)')
print(f'Has ministral-3: {\"ministral-3:14b-cloud\" in models}')
"
```

---

## Configuration

All in `config.env`:

| Variable | Default | Description |
|----------|---------|-------------|
| `TG_BOT_TOKEN` | — | Telegram bot token |
| `OLLAMA_HOST` | `172.17.0.1:11434` | Ollama endpoint (Docker bridge) |
| `DEFAULT_MODEL` | `deepseek-v4-flash` | Ollama model for summarization |
| `OBSIDIAN_PATH` | `/app/obsidian/10_Personal/Research/Video Scribe/` | Output directory for HTML notes |
| `DOWNLOADS_PATH` | `/app/downloads/` | Temp download directory |
| `FRAMES_PATH` | `/app/frames/` | Temp frame storage |
| `API_PORT` | `8920` | HTTP API listening port |

---

## Troubleshooting

| Symptom | Likely Cause | Fix |
|---------|-------------|-----|
| "uncommitted local changes" | Modified tracked files in git | `git checkout -- main.py Dockerfile` → restart |
| 503 / wrong model | Git dirty state overriding Ollama config | See above |
| Ollama unreachable | Container can't reach host | `docker exec scribe-bot python3 -c "..."` to test |
| OCR timeout | Large image (>5MB) | Resize before sending |
| PDF OCR fails | Missing poppler-utils | `apt-get install poppler-utils` |
| Reddit 403 | Missing Referer header | Already handled in `scraper.py` |