import yt_dlp
import os
import glob
import re
import logging
import requests
import http.cookiejar
from pathlib import Path

logger = logging.getLogger(__name__)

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
        # 2026-10: YouTube bot-walls datacenter IPs; these clients accept the
        # anonymous-visitor cookies baked into cookies.txt (web needs PO token).
        'extractor_args': {'youtube': {'player_client': ['mweb', 'web_embedded', 'tv', 'web']}},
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


def download_mp3(url, output_path, cookies_path):
    """
    Downloads audio from a YouTube URL and converts to MP3 via yt-dlp.
    Returns (mp3_path, title).
    """
    Path(output_path).mkdir(parents=True, exist_ok=True)

    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': f'{output_path}/%(title)s.%(ext)s',
        'cookiefile': cookies_path if os.path.exists(cookies_path) else None,
        'quiet': True,
        'no_warnings': True,
        # 2026-10: see note in download_audio — clients that work from this IP
        'extractor_args': {'youtube': {'player_client': ['mweb', 'web_embedded', 'tv', 'web']}},
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'mp3',
            'preferredquality': '192',
        }],
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        title = info.get('title', 'unknown_video')
        sanitized_title = ydl.prepare_filename(info).rsplit('/', 1)[-1].rsplit('.', 1)[0]

        # yt-dlp post-processor replaces the extension with .mp3
        mp3_path = os.path.join(output_path, f"{sanitized_title}.mp3")

        if not os.path.exists(mp3_path):
            # Fallback: glob for any .mp3
            pattern = os.path.join(output_path, f"{sanitized_title}*.mp3")
            matches = glob.glob(pattern)
            if not matches:
                raise FileNotFoundError(f"No MP3 file found for: {sanitized_title}")
            mp3_path = matches[0]

        return mp3_path, title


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
        # 2026-10: YouTube bot-walls datacenter IPs; these clients accept the
        # anonymous-visitor cookies baked into cookies.txt (web needs PO token).
        'extractor_args': {'youtube': {'player_client': ['mweb', 'web_embedded', 'tv', 'web']}},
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


def download_video_original(url, downloads_path, cookies_path):
    """Download a video essentially **as-is** (no re-encode) to its own folder.

    Format policy — mirrors Video DownloadHelper (dwhelper) coverage:
    - yt-dlp site extractors (~1700+) are a superset of dwhelper's (~1000)
    - HLS (m3u8) and DASH (mpd) streams handled the same way dwhelper does
    - 'bestvideo*+bestaudio/best' picks the highest-quality streams and the
      most complete single format; ffmpeg only *remuxes* (stream copy, -c
      copy) when separate video/audio streams must be joined. Content served
      as one complete file is saved bit-for-bit.

    Returns (path, title, size_bytes).
    """
    Path(downloads_path).mkdir(parents=True, exist_ok=True)

    ydl_opts = {
        'format': 'bestvideo*+bestaudio/best',
        'outtmpl': os.path.join(downloads_path, '%(title).180s.%(ext)s'),
        'cookiefile': cookies_path if os.path.exists(cookies_path) else None,
        'quiet': True,
        'no_warnings': True,
        # Only merges when streams are separate; stream-copy, never re-encode
        'merge_output_format': 'mp4/webm/mkv',
        'retries': 3,
        'fragment_retries': 10,
        'nopost': True,  # skip transcoding postprocessors entirely
        # 2026-10: YouTube bot-walls datacenter IPs; these clients accept the
        # anonymous-visitor cookies baked into cookies.txt (web needs PO token).
        'extractor_args': {'youtube': {'player_client': ['mweb', 'web_embedded', 'tv', 'web']}},
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)

    entries = info.get('entries') or [info]
    first = entries[0] if entries else {}
    title = info.get('title') or first.get('title') or 'unknown_video'

    path = None
    for entry in entries:
        p = entry.get('_filename') or (
            (entry.get('requested_downloads') or [{}])[0].get('filepath')
        )
        if p and os.path.exists(p):
            path = p
            break

    if not path:
        # last resort: newest non-.part file in the target dir
        candidates = [
            os.path.join(downloads_path, f) for f in os.listdir(downloads_path)
            if not f.endswith(('.part', '.ytdl', '.tmp')) and not f.endswith('.part-frag0')
        ]
        if not candidates:
            raise FileNotFoundError(f"No downloaded file found in {downloads_path} for {url}")
        path = max(candidates, key=os.path.getmtime)

    return path, title, os.path.getsize(path)


def fetch_instagram(url, downloads_path, cookies_path):
    """Download an Instagram reel or post (video, or carousel images).

    Returns {"title": str, "caption": str, "uploader": str,
             "video": path|None, "images": [path, ...]}
    Raises on download failure (login required, deleted post, network).
    """
    Path(downloads_path).mkdir(parents=True, exist_ok=True)

    ydl_opts = {
        # ponytail: no separate audio pass; reels are short, one download serves
        # both modes. Add an audio-only ydl_opts branch if download size matters.
        'outtmpl': os.path.join(downloads_path, 'ig_%(id)s_%(autonumber)s.%(ext)s'),
        'format': 'bestvideo[height<=720]+bestaudio/best[height<=720]/best',
        'cookiefile': cookies_path if os.path.exists(cookies_path) else None,
        'quiet': True,
        'no_warnings': True,
        # 2026-10: YouTube bot-walls datacenter IPs; these clients accept the
        # anonymous-visitor cookies baked into cookies.txt (web needs PO token).
        'extractor_args': {'youtube': {'player_client': ['mweb', 'web_embedded', 'tv', 'web']}},
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
    except yt_dlp.utils.DownloadError as e:
        # yt-dlp's Instagram extractor handles video only; photo/carousel posts
        # have no video formats and land here. Fall back to the mobile media API.
        logger.info(f"Instagram video extraction failed ({str(e)[:120]}); trying image fallback")
        try:
            return _fetch_instagram_images(url, downloads_path, cookies_path)
        except Exception as img_err:
            logger.warning(f"Instagram image fallback failed: {img_err}")
            raise

    entries = info.get('entries') or [info]
    first = entries[0] if entries else {}

    video_ext = ('.mp4', '.mkv', '.webm', '.mov', '.m4v')
    image_ext = ('.jpg', '.jpeg', '.png', '.webp')

    video = None
    images = []
    for entry in entries:
        path = entry.get('_filename') or (
            (entry.get('requested_downloads') or [{}])[0].get('filepath')
        )
        if not path or not os.path.exists(path):
            continue
        low = path.lower()
        if low.endswith(video_ext) and video is None:
            video = path
        elif low.endswith(image_ext):
            images.append(path)

    if not video and not images:
        return _fetch_instagram_images(url, downloads_path, cookies_path)

    return {
        "title": info.get('title') or first.get('title') or "Instagram Post",
        "caption": info.get('description') or first.get('description') or "",
        "uploader": info.get('uploader') or info.get('channel') or "",
        "video": video,
        "images": images,
    }


_IG_APP_ID = "936619743392459"
_IG_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
_IG_UA = "Instagram 250.0.0.21.109 Android"


def _ig_shortcode_to_pk(shortcode: str) -> int:
    """Decode an Instagram shortcode into its numeric media pk."""
    n = 0
    for ch in shortcode:
        n = n * 64 + _IG_ALPHABET.index(ch)
    return n


def _fetch_instagram_images(url, downloads_path, cookies_path):
    """Fetch a photo/carousel post via the Instagram mobile media API.

    yt-dlp cannot extract image-only posts; this path mirrors its return shape
    with "video": None and one file per carousel slide.
    """
    match = re.search(r"/(?:p|reel|reels|tv)/([A-Za-z0-9_-]+)", url)
    if not match:
        raise ValueError(f"cannot parse Instagram shortcode from {url}")
    pk = _ig_shortcode_to_pk(match.group(1))

    session = requests.Session()
    if os.path.exists(cookies_path):
        jar = http.cookiejar.MozillaCookieJar(cookies_path)
        jar.load(ignore_discard=True, ignore_expires=True)
        session.cookies = jar
    headers = {"User-Agent": _IG_UA, "x-ig-app-id": _IG_APP_ID}

    resp = session.get(
        f"https://i.instagram.com/api/v1/media/{pk}/info/", headers=headers, timeout=30
    )
    resp.raise_for_status()
    items = resp.json().get("items") or []
    if not items:
        raise FileNotFoundError(f"Instagram returned no media for {url}")

    item = items[0]
    caption = ((item.get("caption") or {}).get("text") or "").strip()

    media_items = item.get("carousel_media") or [item]
    images = []
    for i, media in enumerate(media_items, 1):
        candidates = (media.get("image_versions2") or {}).get("candidates") or []
        if not candidates:
            continue
        dest = os.path.join(downloads_path, f"ig_{pk}_{i:05d}.jpg")
        img_resp = session.get(candidates[0]["url"], headers=headers, timeout=60)
        img_resp.raise_for_status()
        with open(dest, "wb") as f:
            f.write(img_resp.content)
        images.append(dest)

    if not images:
        raise FileNotFoundError(f"Instagram post {url} produced no images")

    return {
        "title": caption.split("\n")[0][:100] or f"Instagram Post {pk}",
        "caption": caption,
        "uploader": (item.get("user") or {}).get("username", ""),
        "video": None,
        "images": images,
    }
