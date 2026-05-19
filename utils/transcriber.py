import asyncio
import os
from faster_whisper import WhisperModel

DEFAULT_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "small")
DEFAULT_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
DEFAULT_COMPUTE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
DEFAULT_LANGUAGE = os.getenv("WHISPER_LANGUAGE", None)  # None = auto-detect; 'en' = force English
DEFAULT_BEAM = int(os.getenv("WHISPER_BEAM_SIZE", "1"))
DEFAULT_CPU_THREADS = int(os.getenv("WHISPER_CPU_THREADS", "0"))  # 0 = faster-whisper auto

# Lazy-loaded singleton — loads once on first call
_model = None

def _get_model():
    global _model
    if _model is None:
        kwargs = {}
        if DEFAULT_CPU_THREADS > 0:
            kwargs["cpu_threads"] = DEFAULT_CPU_THREADS
        _model = WhisperModel(
            DEFAULT_MODEL_SIZE,
            device=DEFAULT_DEVICE,
            compute_type=DEFAULT_COMPUTE,
            **kwargs,
        )
    return _model

def transcribe(audio_path: str) -> str:
    """
    Transcribe an audio file using faster-whisper.
    Returns a clean transcript with [MM:SS] timestamps.
    """
    model = _get_model()

    segments, info = model.transcribe(
        audio_path,
        language=DEFAULT_LANGUAGE,
        beam_size=DEFAULT_BEAM,
        condition_on_previous_text=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
    )

    parts = []
    for segment in segments:
        start = int(segment.start)
        minutes, seconds = divmod(start, 60)
        timestamp = f"[{minutes:02d}:{seconds:02d}]"
        parts.append(f"{timestamp} {segment.text.strip()}")

    return "\n".join(parts) if parts else "[No speech detected in audio.]"

async def async_transcribe(audio_path: str) -> str:
    """Thread-pool wrapper so CPU-bound transcription doesn't block the event loop."""
    return await asyncio.to_thread(transcribe, audio_path)
