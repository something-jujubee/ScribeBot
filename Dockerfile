FROM python:3.11-slim

# System deps: ffmpeg for audio, libsndfile1 for faster-whisper, poppler for PDF→images
# unzip+curl: needed by the Deno installer below; nodejs: JS runtime fallback
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 poppler-utils unzip curl nodejs \
    && rm -rf /var/lib/apt/lists/*

# Deno: yt-dlp's default JS challenge runtime for YouTube (2026+)
RUN curl -fsSL https://deno.land/install.sh | DENO_INSTALL=/usr/local sh -s -- -y \
    && deno --version | head -1

WORKDIR /app

# Pre-download the faster-whisper model so it doesn't fetch at runtime
ENV WHISPER_MODEL_SIZE=small
# CPU-only torch (Intel iGPU, no CUDA needed)
# yt-dlp: nightly + yt-dlp-ejs (EJS challenge plugin) — stable lags YouTube breakage
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir faster-whisper python-telegram-bot "yt-dlp[default]" yt-dlp-ejs python-dotenv requests beautifulsoup4 lxml trafilatura aiohttp \
    && pip install --no-cache-dir --upgrade --pre "yt-dlp[default]"

# Pre-cache the model weights (CTranslate2 .bin files) into /root/.cache/ct2/
RUN python3 -c "from faster_whisper import WhisperModel; WhisperModel('small', device='cpu', compute_type='int8')"

COPY . .

CMD ["python", "main.py"]
