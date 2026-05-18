FROM python:3.11-slim

# System deps: ffmpeg for audio, libsndfile1 for faster-whisper
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Pre-download the faster-whisper model so it doesn't fetch at runtime
ENV WHISPER_MODEL_SIZE=small
RUN pip install --no-cache-dir torch faster-whisper python-telegram-bot yt-dlp python-dotenv requests beautifulsoup4 lxml trafilatura

# Pre-cache the model weights (CTranslate2 .bin files) into /root/.cache/ct2/
RUN python3 -c "from faster_whisper import WhisperModel; WhisperModel('small', device='cpu', compute_type='int8')"

COPY . .

CMD ["python", "main.py"]
