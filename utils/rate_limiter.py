import asyncio
import time
import subprocess

# ─── Global processing lock ───────────────────────────────────────
# Ensures only one video is processed at a time to avoid TPM/RPM burst.
PROCESSING_LOCK = asyncio.Lock()
PROCESSING_STATUS = {"active": False, "last_complete_time": 0}

# ─── Current job tracking for /status command ───────────────────────
CURRENT_JOB = {
    "active": False,
    "file_name": None,
    "step": "idle",
    "chunk": None,
    "total_chunks": None,
    "start_time": None,
    "last_update": None,
    "saved_path": None,
}

def reset_job():
    CURRENT_JOB.update({
        "active": False,
        "file_name": None,
        "step": "idle",
        "chunk": None,
        "total_chunks": None,
        "start_time": None,
        "last_update": None,
        "saved_path": None,
    })

def start_job(file_name, total_chunks=None):
    now = time.time()
    CURRENT_JOB.update({
        "active": True,
        "file_name": file_name,
        "step": "Starting...",
        "chunk": 0,
        "total_chunks": total_chunks,
        "start_time": now,
        "last_update": now,
        "saved_path": None,
    })

def update_job_step(step, chunk=None):
    now = time.time()
    CURRENT_JOB["step"] = step
    if chunk is not None:
        CURRENT_JOB["chunk"] = chunk
    CURRENT_JOB["last_update"] = now

# ─── Token budget constants (Gemini 1.5 Flash Free Tier) ─────────
# Audio:  ~32 tokens/second
# Image:  ~258 tokens/frame
# Text:   ~1 token/word (rough)
# We use a 200k "safe" buffer so we never hit the 250k TPM ceiling.
TOKENS_PER_SECOND_AUDIO = 32
TOKENS_PER_IMAGE = 258
SAFE_TPM_BUFFER = 200_000
RPM_LIMIT = 15
COOLDOWN_SECONDS = 60          # cooldown after each completed video
GEMINI_CALL_DELAY = 10         # seconds to sleep after every Gemini API call


def get_media_duration(path: str) -> float:
    """Get audio/video duration in seconds via ffprobe."""
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "csv=p=0",
                path,
            ],
            capture_output=True, text=True, check=True,
        )
        return float(result.stdout.strip())
    except Exception:
        return 0.0


def estimate_gemini_tokens(audio_path: str = None, frame_count: int = 0, transcript_word_count: int = 0) -> int:
    """
    Estimate total Gemini token cost for a single video run.
    
    audio_path:        path to audio file (used for duration)
    frame_count:       number of images sent to Gemini
    transcript_word_count: approximate word count of text prompt
    """
    audio_tokens = 0
    if audio_path:
        duration = get_media_duration(audio_path)
        audio_tokens = int(duration * TOKENS_PER_SECOND_AUDIO)

    image_tokens = frame_count * TOKENS_PER_IMAGE
    text_tokens = transcript_word_count  # rough 1:1

    return audio_tokens + image_tokens + text_tokens


def would_exceed_budget(token_estimate: int) -> tuple[bool, str]:
    """
    Check if estimated tokens exceed the safe buffer.
    Returns (exceeds: bool, reason: str).
    """
    if token_estimate > SAFE_TPM_BUFFER:
        return True, (
            f"⚠️ Estimated token cost ({token_estimate:,}) exceeds the safe "
            f"limit of {SAFE_TPM_BUFFER:,}. "
            f"Try a shorter video or reduce frame count."
        )
    return False, ""


class GeminiRateLimiter:
    """
    Per-call rate limiter: sleeps after every Gemini API call so the
    token bucket refills, and tracks global RPM.
    """
    def __init__(self, call_delay: float = GEMINI_CALL_DELAY, rpm_limit: int = RPM_LIMIT):
        self.call_delay = call_delay
        self.rpm_limit = rpm_limit
        self._request_times: list[float] = []
        self._lock = asyncio.Lock()

    async def _enforce_rpm(self):
        """Ensure we don't exceed RPM limit."""
        now = time.monotonic()
        # Drop requests older than 60s
        cutoff = now - 60
        self._request_times = [t for t in self._request_times if t > cutoff]
        if len(self._request_times) >= self.rpm_limit:
            # Wait until oldest request is > 60s old
            sleep_for = 61 - (now - self._request_times[0])
            if sleep_for > 0:
                await asyncio.sleep(sleep_for)

    async def after_call(self):
        """Call this after EVERY Gemini API request."""
        async with self._lock:
            await self._enforce_rpm()
            self._request_times.append(time.monotonic())
        await asyncio.sleep(self.call_delay)

    async def cooldown(self):
        """Long cooldown after a full video pipeline completes."""
        await asyncio.sleep(COOLDOWN_SECONDS)
