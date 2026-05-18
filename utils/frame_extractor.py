import subprocess
import os
import asyncio
from pathlib import Path


def get_video_duration_sync(video_path):
    """Get video duration in seconds using ffprobe."""
    try:
        cmd = [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nocsv=1",
            video_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return float(result.stdout.strip())
    except Exception:
        return 0.0


async def get_video_duration(video_path):
    """Async wrapper for get_video_duration_sync."""
    return await asyncio.to_thread(get_video_duration_sync, video_path)


def extract_frames_sync(video_path, output_dir, max_frames=20, min_interval=2.0):
    """Extract frames from a video using dynamic interval sampling."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Clean old frames
    for f in Path(output_dir).glob("frame_*.jpg"):
        f.unlink()

    duration = get_video_duration_sync(video_path)
    if duration <= 0:
        interval_seconds = 5
    else:
        interval_seconds = max(min_interval, duration / max_frames)

    cmd = [
        "ffmpeg",
        "-i", video_path,
        "-vf", f"fps=1/{interval_seconds},scale=480:-1",
        "-frames:v", str(max_frames),
        "-q:v", "5",
        os.path.join(output_dir, "frame_%03d.jpg"),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr}")

    frames = sorted(Path(output_dir).glob("frame_*.jpg"))
    return [str(f) for f in frames]


async def extract_frames(video_path, output_dir, max_frames=20, min_interval=2.0):
    """Async wrapper for extract_frames_sync."""
    return await asyncio.to_thread(extract_frames_sync, video_path, output_dir, max_frames, min_interval)
