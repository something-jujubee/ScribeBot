import yt_dlp
import os
import glob
from pathlib import Path

def download_audio(url, downloads_path, cookies_path):
    """
    Downloads audio from a given URL and returns the path to the audio file and the video title.
    """
    Path(downloads_path).mkdir(parents=True, exist_ok=True)

    ydl_opts = {
        'format': 'bestaudio[ext=m4a]/bestaudio/best',
        'outtmpl': f'{downloads_path}/%(title)s_audio.%(ext)s',
        'cookiefile': cookies_path if os.path.exists(cookies_path) else None,
        'quiet': True,
        'no_warnings': True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        title = info.get('title', 'unknown_video')
        sanitized_title = ydl.prepare_filename(info).rsplit('/', 1)[-1].rsplit('.', 1)[0]

        pattern = os.path.join(downloads_path, f"{sanitized_title}.*")
        matches = glob.glob(pattern)

        if not matches:
            raise FileNotFoundError(f"No downloaded file found for pattern: {pattern}")

        for m in matches:
            if m.endswith('.m4a'):
                return m, title
        return matches[0], title


def download_video_lowres(url, downloads_path, cookies_path):
    """
    Downloads a low-resolution video copy for frame extraction.
    Returns (video_path, title).
    """
    Path(downloads_path).mkdir(parents=True, exist_ok=True)

    ydl_opts = {
        'format': 'worst[ext=mp4]/worst[ext=webm]/worst',
        'outtmpl': f'{downloads_path}/%(title)s_video.%(ext)s',
        'cookiefile': cookies_path if os.path.exists(cookies_path) else None,
        'quiet': True,
        'no_warnings': True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        title = info.get('title', 'unknown_video')
        sanitized_title = ydl.prepare_filename(info).rsplit('/', 1)[-1].rsplit('.', 1)[0]

        pattern = os.path.join(downloads_path, f"{sanitized_title}.*")
        matches = glob.glob(pattern)

        if not matches:
            raise FileNotFoundError(f"No video file found for pattern: {pattern}")

        # Prefer mp4, then webm
        for ext in ('.mp4', '.webm'):
            for m in matches:
                if m.endswith(ext):
                    return m, title
        return matches[0], title
