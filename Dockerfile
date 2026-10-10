FROM python:3.11-slim

# System deps: ffmpeg for audio, libsndfile1 for faster-whisper, poppler for PDF→images
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 poppler-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Pre-download the faster-whisper model so it doesn't fetch at runtime
ENV WHISPER_MODEL_SIZE=small
# CPU-only torch (Intel iGPU, no CUDA needed)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir faster-whisper python-telegram-bot yt-dlp python-dotenv requests beautifulsoup4 lxml trafilatura aiohttp

# Pre-cache the model weights (CTranslate2 .bin files) into /root/.cache/ct2/
RUN python3 -c "from faster_whisper import WhisperModel; WhisperModel('small', device='cpu', compute_type='int8')"

COPY . .

CMD ["python", "main.py"]
