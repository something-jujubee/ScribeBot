import os
import subprocess
import tempfile
import asyncio
from pathlib import Path


def get_media_duration_sync(media_path):
    """Get media duration in seconds using ffprobe."""
    try:
        cmd = [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "csv=p=0",
            media_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return float(result.stdout.strip())
    except Exception:
        return 0.0


async def get_media_duration(media_path):
    """Async wrapper for get_media_duration_sync."""
    return await asyncio.to_thread(get_media_duration_sync, media_path)


def split_media_into_chunks_sync(media_path, output_dir, chunk_seconds=300):
    """
    Split media into chunks of chunk_seconds length using ffmpeg segment muxer.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    base = Path(media_path).stem
    ext = Path(media_path).suffix or ".mp4"

    # Clean old chunks for this base name
    for f in Path(output_dir).glob(f"{base}_chunk_*{ext}"):
        f.unlink(missing_ok=True)

    pattern = os.path.join(output_dir, f"{base}_chunk_%03d{ext}")

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", media_path,
        "-f", "segment",
        "-segment_time", str(chunk_seconds),
        "-c", "copy",
        "-reset_timestamps", "1",
        pattern,
    ]
    subprocess.run(cmd, capture_output=True, check=True)

    chunks = sorted([
        str(p) for p in Path(output_dir).glob(f"{base}_chunk_*{ext}")
    ])
    return chunks


async def split_media_into_chunks(media_path, output_dir, chunk_seconds=300):
    """Async wrapper for split_media_into_chunks_sync."""
    return await asyncio.to_thread(split_media_into_chunks_sync, media_path, output_dir, chunk_seconds)


def extract_chunk_frame_sync(chunk_path, output_path, timestamp=None):
    """Extract a single representative frame from a chunk."""
    if timestamp is None:
        duration = get_media_duration_sync(chunk_path)
        timestamp = duration / 2 if duration > 0 else 1

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", str(timestamp),
        "-i", chunk_path,
        "-frames:v", "1",
        "-q:v", "5",
        "-vf", "scale=480:-1",
        output_path,
    ]
    subprocess.run(cmd, capture_output=True, check=True)
    return output_path


async def extract_chunk_frame(chunk_path, output_path, timestamp=None):
    """Async wrapper for extract_chunk_frame_sync."""
    return await asyncio.to_thread(extract_chunk_frame_sync, chunk_path, output_path, timestamp)


def cleanup_chunks_sync(chunks, frames=None):
    """Delete temporary chunk files and frames."""
    for c in chunks:
        if c and os.path.exists(c):
            try:
                os.remove(c)
            except Exception:
                pass
    if frames:
        for f in frames:
            if f and os.path.exists(f):
                try:
                    os.remove(f)
                except Exception:
                    pass


async def cleanup_chunks(chunks, frames=None):
    """Async wrapper for cleanup_chunks_sync."""
    await asyncio.to_thread(cleanup_chunks_sync, chunks, frames)
