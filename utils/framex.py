"""frameXTV support for scribe-bot.

frameXTV (framextv.cc/watch/<tmdbId>) is a SPA that resolves streams through
api.framextv.*/api/stream. The API returns HLS sources (usually behind a
Cloudflare worker proxy) plus subtitle tracks. Every source is the same
release, so we only need one of them: we unwrap the proxy query, keep the
inner .m3u8 URL and use its `origin` as the Referer.

One quirk worth remembering: some variants in the master playlist are *not*
video at all — the "1080p" entry often points at a `tiles.m3u8` sprite grid
whose segments are PNG thumbnails. Segments are also renamed `.png` even when
they are real MPEG-TS, so ffmpeg's hls demuxer refuses them; yt-dlp's native
HLS downloader handles both. We therefore probe the first segment of every
variant (magic bytes) and only offer the ones that are real video.
"""

from __future__ import annotations

import contextlib
import glob
import logging
import os
import re
import shutil
import subprocess
import tempfile
from urllib.parse import parse_qs, urljoin, urlparse

import requests

logger = logging.getLogger(__name__)

FRAMEX_HOSTS = ("framextv.cc", "framextv.tech", "framextv.xyz", "framextv.pro")
API_BASES = (
    "https://api.framextv.cc",
    "https://api.framextv.tech",
    "https://api.framextv.xyz",
    "https://api.framextv.pro",
)
UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/145.0.0.0 Safari/537.36"
)
SITE = "https://framextv.cc"
HTTP_TIMEOUT = 30


# ── URL parsing ─────────────────────────────────────────────────────

def is_framex_url(url: str | None) -> bool:
    if not url:
        return False
    try:
        host = urlparse(url).netloc.lower().split("@")[-1]
    except Exception:
        return False
    host = host.split(":")[0]
    return any(host == h or host.endswith("." + h) for h in FRAMEX_HOSTS)


def parse_framex_url(url: str) -> dict | None:
    """Extract {tmdb, kind, season, episode} from a frameXTV URL.

    Supported paths: /watch/<id>[/<s>/<e>], /movie/<id>, /tv/<id>[/<s>/<e>],
    /embed/movie/<id>, /embed/tv/<id>[/<s>[/<e>]], /embed/<id>[/<s>/<e>].
    """
    if not is_framex_url(url):
        return None
    parts = [p for p in urlparse(url).path.split("/") if p]
    if not parts:
        return None

    kind = "movie"
    nums: list[str] = []

    if parts[0] == "watch":
        # /watch/8587 | /watch/1396/2/6  (anime paths are not supported)
        if len(parts) > 1 and parts[1] == "anime":
            return None
        nums = [p for p in parts[1:] if p.isdigit()]
        kind = "tv" if len(nums) >= 3 else "movie"
    elif parts[0] in ("movie", "tv"):
        kind = parts[0]
        nums = [p for p in parts[1:] if p.isdigit()]
    elif parts[0] == "embed":
        rest = parts[1:]
        if rest and rest[0] in ("movie", "series", "tv"):
            kind = "movie" if rest[0] == "movie" else "tv"
            rest = rest[1:]
        nums = [p for p in rest if p.isdigit()]
        if len(nums) >= 3:
            kind = "tv"
    else:
        return None

    if not nums:
        return None

    return {
        "tmdb": nums[0],
        "kind": kind,
        "season": int(nums[1]) if len(nums) >= 3 else 1,
        "episode": int(nums[2]) if len(nums) >= 3 else 1,
    }


# ── stream resolution ───────────────────────────────────────────────

def _get(url: str, headers: dict | None = None, stream: bool = False, timeout: int = HTTP_TIMEOUT):
    h = {"User-Agent": UA}
    if headers:
        h.update(headers)
    return requests.get(url, headers=h, timeout=timeout, stream=stream)


def resolve_stream(meta: dict, timeout: int = 45, provider: str | None = None) -> dict:
    """Call the frameXTV stream API and return its JSON payload.

    With `provider` set we try a single mirror per base and return whatever it
    says (an empty answer from one provider is a real answer, not a mirror
    failure) — the site's own player asks the same endpoint per provider.
    """
    params = {"type": meta["kind"], "id": meta["tmdb"]}
    if meta["kind"] == "tv":
        params["season"] = meta["season"]
        params["episode"] = meta["episode"]
    if provider:
        params["provider"] = provider
    qs = "&".join(f"{k}={v}" for k, v in params.items())

    last_err = None
    for base in API_BASES:
        try:
            r = _get(
                f"{base}/api/stream?{qs}",
                headers={"Referer": f"{SITE}/", "Origin": SITE},
                timeout=timeout,
            )
            if r.status_code != 200:
                last_err = f"{base}: HTTP {r.status_code}"
                continue
            payload = r.json()
            if payload.get("success") and payload.get("sources"):
                return payload
            if provider:
                return payload
            last_err = f"{base}: no sources ({str(payload)[:120]})"
        except Exception as e:  # noqa: BLE001 - try the next mirror
            last_err = f"{base}: {e}"
    raise RuntimeError(f"frameXTV stream lookup failed — {last_err}")


def list_providers() -> list[str]:
    """Provider ids in the order the site's player tries them (API order)."""
    for base in API_BASES:
        try:
            r = _get(f"{base}/api/providers", headers={"Referer": f"{SITE}/"}, timeout=20)
            if r.status_code != 200:
                continue
            provs = r.json().get("providers") or []
            ids = [p["id"] for p in provs if p.get("id")]
            if ids:
                return ids
        except Exception as e:  # noqa: BLE001 - try the next mirror
            logger.info(f"frameXTV provider list failed ({base}): {e}")
    return []


def _unwrap_source(src: dict) -> dict | None:
    """Turn an API source entry into {playlist, referer} with the proxy stripped."""
    url = src.get("url") or ""
    if not url:
        return None
    q = parse_qs(urlparse(url).query)
    inner = (q.get("url") or [None])[0]
    referer = (q.get("origin") or q.get("referer") or q.get("ref") or [None])[0]

    if inner and inner.startswith("http"):
        if referer and not referer.endswith("/"):
            referer += "/"
        return {"playlist": inner, "referer": referer or "https://vidly.pro/"}

    if url.endswith(".m3u8") or ".m3u8" in url:
        return {"playlist": url, "referer": f"{SITE}/"}
    return None


def _origin_of(referer: str) -> str:
    """Some providers (vercetti.org) answer `Forbidden` unless Origin is sent too."""
    p = urlparse(referer or "")
    if not p.scheme or not p.netloc:
        return ""
    return f"{p.scheme}://{p.netloc}"


def _fetch_playlist(url: str, referer: str) -> str:
    headers = {"Referer": referer}
    origin = _origin_of(referer)
    if origin:
        headers["Origin"] = origin
    r = _get(url, headers=headers)
    r.raise_for_status()
    return r.text


def _parse_master(text: str, base_url: str) -> dict:
    """Parse a master playlist into variants (video) and renditions (audio/subs)."""
    variants: list[dict] = []
    audios: list[dict] = []
    subs: list[dict] = []
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    for i, line in enumerate(lines):
        if line.startswith("#EXT-X-STREAM-INF:"):
            attrs = _attrs(line.split(":", 1)[1])
            res = attrs.get("RESOLUTION", "")
            height = 0
            width = 0
            m = re.match(r"(\d+)x(\d+)", res)
            if m:
                width, height = int(m.group(1)), int(m.group(2))
            uri = lines[i + 1] if i + 1 < len(lines) and not lines[i + 1].startswith("#") else ""
            if uri:
                variants.append({
                    "playlist": urljoin(base_url, uri),
                    "width": width,
                    "height": height,
                    "bandwidth": int(attrs.get("BANDWIDTH", 0) or 0),
                    "audio_group": attrs.get("AUDIO", ""),
                })
        elif line.startswith("#EXT-X-MEDIA:"):
            attrs = _attrs(line.split(":", 1)[1])
            uri = attrs.get("URI")
            if not uri:
                continue
            entry = {
                "playlist": urljoin(base_url, uri),
                "type": attrs.get("TYPE", ""),
                "name": attrs.get("NAME", ""),
                "lang": (attrs.get("LANGUAGE") or "").lower(),
                "default": attrs.get("DEFAULT", "NO").upper() == "YES",
                "group": attrs.get("GROUP-ID", ""),
            }
            if entry["type"] == "AUDIO":
                audios.append(entry)
            elif entry["type"] == "SUBTITLES":
                subs.append(entry)
    return {"variants": variants, "audios": audios, "subs": subs}


def _attrs(s: str) -> dict:
    out = {}
    for part in re.findall(r'([A-Z0-9-]+)=("[^"]*"|[^,]*)', s):
        out[part[0]] = part[1].strip('"')
    return out


def _first_segment(playlist_text: str) -> str | None:
    for line in playlist_text.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            return line
    return None


def _segment_is_video(segment_url: str, referer: str) -> bool:
    """True when the first 4 bytes look like MPEG-TS / MP4 rather than PNG/JPEG."""
    headers = {"Referer": referer, "Range": "bytes=0-3"}
    origin = _origin_of(referer)
    if origin:
        headers["Origin"] = origin
    try:
        r = _get(segment_url, headers=headers, stream=True)
        head = r.raw.read(4, decode_content=True)
        r.close()
    except Exception as e:  # noqa: BLE001
        logger.warning(f"frameXTV segment probe failed ({segment_url[:80]}): {e}")
        return False
    if not head:
        return False
    if head[0:1] == b"\x47":  # MPEG-TS sync byte
        return True
    if head[0:4] in (b"\x89PNG", b"\xff\xd8\xff\xe0", b"GIF8", b"RIFF"):
        return False
    if head[0:4] == b"\x00\x00\x00\x18" or b"ftyp" in head:
        return True
    return True


def _quality_key(height: int, bandwidth: int) -> str:
    if height:
        return f"{height}p"
    return f"{max(1, round(bandwidth / 1000))}k"


# ── plan builder ────────────────────────────────────────────────────

def build_plan(url: str) -> dict:
    """Resolve every real video quality + audio tracks for a frameXTV link.

    The bare API call fans out over the providers it knows about. The site's
    player, when that fails, walks /api/providers one by one — and some titles
    (e.g. TMDB 1538497) only play through a specific one, so we do the same.
    """
    meta = parse_framex_url(url)
    if not meta:
        raise RuntimeError("Not a frameXTV watch/movie/tv link")

    title, year = _lookup_title(meta)
    last_err = None
    last_payload: dict = {}
    for payload in _candidate_payloads(meta):
        last_payload = payload
        plan, last_err = _plan_from_payload(payload, meta, title, year, last_err)
        if plan:
            logger.info(f"frameXTV resolved via {payload.get('provider')} ({plan['server']})")
            return plan

    raise RuntimeError(_no_stream_message(last_payload, title, year, last_err))


def _candidate_payloads(meta: dict):
    """Bare API call first, then each provider the player would try."""
    try:
        yield resolve_stream(meta)
    except Exception as e:  # noqa: BLE001 - providers may still have it
        logger.info(f"frameXTV fan-out lookup failed: {e}")
    for pid in list_providers():
        try:
            yield resolve_stream(meta, provider=pid)
        except Exception as e:  # noqa: BLE001 - keep walking the list
            logger.info(f"frameXTV provider {pid} lookup failed: {e}")


def _plan_from_payload(payload: dict, meta: dict, title: str, year: str,
                       last_err: str | None) -> tuple[dict | None, str | None]:
    """First playable plan out of one API payload, plus the reason it failed."""
    for src in payload.get("sources") or []:
        un = _unwrap_source(src)
        if not un:
            continue
        try:
            master = _fetch_playlist(un["playlist"], un["referer"])
        except Exception as e:  # noqa: BLE001
            last_err = str(e)
            continue
        if "#EXT-X-STREAM-INF" not in master:
            # Single-file playlist: one "original" quality — but verify it is
            # real video first. Some providers serve a sprite/thumbnail grid
            # here, and the download then "succeeds" with a ~2 MB stub.
            seg = _first_segment(master)
            if not seg or not _segment_is_video(urljoin(un["playlist"], seg), un["referer"]):
                logger.info(
                    f"frameXTV: source '{src.get('server')}' serves non-video segments — skipping"
                )
                last_err = "the only source serves a placeholder image, not video"
                continue
            return {
                "title": title,
                "year": year,
                "meta": meta,
                "provider": payload.get("provider"),
                "server": src.get("server"),
                "referer": un["referer"],
                "qualities": [{
                    "key": "original",
                    "label": "Original",
                    "height": 0,
                    "bandwidth": 0,
                    "playlist": un["playlist"],
                }],
                "audios": [{"key": "none", "label": "No audio track", "lang": "", "default": True, "playlist": None}],
                "subs": payload.get("subtitles") or [],
                "imdb_id": payload.get("imdbId"),
            }, last_err

        parsed = _parse_master(master, un["playlist"])
        qualities = []
        for v in parsed["variants"]:
            seg = None
            try:
                seg = _first_segment(_fetch_playlist(v["playlist"], un["referer"]))
            except Exception as e:  # noqa: BLE001
                logger.warning(f"frameXTV variant playlist failed {v['playlist'][:90]}: {e}")
            if not seg:
                continue
            seg_url = urljoin(v["playlist"], seg)
            if not _segment_is_video(seg_url, un["referer"]):
                logger.info(f"frameXTV skipping non-video variant {v['height']}p ({seg_url[-40:]})")
                continue
            mbps = v["bandwidth"] / 1_000_000 if v["bandwidth"] else 0
            label = f"{v['height']}p"
            if v["width"]:
                label = f"{v['height']}p ({v['width']}×{v['height']})"
            if mbps:
                label += f" · {mbps:.1f} Mbps"
            qualities.append({
                "key": _quality_key(v["height"], v["bandwidth"]),
                "label": label,
                "height": v["height"],
                "bandwidth": v["bandwidth"],
                "playlist": v["playlist"],
            })

        if not qualities:
            last_err = "no playable video variants"
            continue

        qualities.sort(key=lambda q: (q["height"], q["bandwidth"]), reverse=True)
        audios = [
            {
                "key": a["lang"] or f"a{i}",
                "label": a["name"] or a["lang"] or f"Track {i + 1}",
                "lang": a["lang"],
                "default": a["default"],
                "playlist": a["playlist"],
            }
            for i, a in enumerate(parsed["audios"])
        ]
        if not audios:
            audios = [{"key": "none", "label": "No audio track", "lang": "", "default": True, "playlist": None}]
        # Put the default (usually English) track first
        audios.sort(key=lambda a: (not a["default"], a["lang"] != "eng"))

        return {
            "title": title,
            "year": year,
            "meta": meta,
            "provider": payload.get("provider"),
            "server": src.get("server"),
            "referer": un["referer"],
            "qualities": qualities,
            "audios": audios,
            "subs": payload.get("subtitles") or [],
            "imdb_id": payload.get("imdbId"),
        }, last_err

    return None, last_err


def _no_stream_message(payload: dict, title: str, year: str, last_err: str | None) -> str:
    """Explain *why* nothing is playable: which providers were tried and how they failed."""
    name = title + (f" ({year})" if year else "")
    tried = [
        f"{e.get('provider')}={e.get('code') or 'failed'}"
        for e in (payload.get("errors") or [])
        if e.get("provider")
    ]
    msg = f"No playable stream for {name} — {last_err or 'no sources returned'}."
    if tried:
        shown = ", ".join(tried[:5])
        more = f" +{len(tried) - 5} more" if len(tried) > 5 else ""
        msg += f"\nProviders tried: {shown}{more}."
    msg += "\nNothing to download — try another link or check back later."
    return msg


def _audio_list(_a, _b, _referer):
    return [{"key": "none", "label": "No audio track", "lang": "", "default": True, "playlist": None}]


def _lookup_title(meta: dict) -> tuple[str, str]:
    """Best-effort title/year. vidup.to server-renders the TMDB title.

    Movie pages are /movie/<id>; TV needs /tv/<id>/<season>/<episode>
    (the bare /tv/<id> 404s). The RSC payload escapes quotes, so strip
    backslashes before matching.
    """
    urls = []
    if meta["kind"] == "movie":
        urls.append(f"https://vidup.to/movie/{meta['tmdb']}")
    else:
        urls.append(f"https://vidup.to/tv/{meta['tmdb']}/{meta['season']}/{meta['episode']}")
        urls.append(f"https://vidup.to/tv/{meta['tmdb']}")

    for u in urls:
        try:
            r = _get(u, timeout=20)
            if r.status_code != 200:
                continue
            flat = r.text.replace("\\", "")
            m = re.search(r'"title":"([^"]{1,120})","year":"(\d{4})"', flat)
            if m:
                return m.group(1), m.group(2)
            m = re.search(r">([^<>]{1,100}\((?:19|20)\d{2}\))</div>", r.text)
            if m:
                name = m.group(1).strip()
                yr = re.search(r"\((\d{4})\)", name)
                return name[: name.rfind("(")].strip(), yr.group(1) if yr else ""
        except Exception as e:  # noqa: BLE001
            logger.info(f"frameXTV title lookup failed ({u}): {e}")
    return f"frameXTV {meta['tmdb']}", ""


# ── download ────────────────────────────────────────────────────────

def _sanitize(name: str) -> str:
    name = re.sub(r'[\\/*?:"<>|]', "", name or "").strip()
    name = re.sub(r"\s+", " ", name).strip(" .")
    return name[:120] or "framextv"


def _phase(on_progress, label: str):
    """Tag yt-dlp progress dicts with which stream (video/audio) they belong to."""
    if not on_progress:
        return None

    def hook(d: dict) -> None:
        with contextlib.suppress(Exception):  # progress must never break a download
            on_progress(label, d)

    return hook


def _ydl_download(playlist: str, referer: str, outtmpl: str, on_progress=None) -> str:
    import yt_dlp

    opts = {
        "format": "best",
        "outtmpl": outtmpl,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "progress_hooks": [on_progress] if on_progress else [],
        "concurrent_fragment_downloads": 16,
        "retries": 5,
        "fragment_retries": 10,
        "http_headers": {"Referer": referer, "User-Agent": UA},
    }
    with yt_dlp.YoutubeDL(opts) as ydl:  # pyright: ignore[reportArgumentType]
        info = ydl.extract_info(playlist, download=True)
        path = ydl.prepare_filename(info)
    if not os.path.exists(path):
        matches = glob.glob(outtmpl.replace("%(ext)s", "*"))
        if not matches:
            raise FileNotFoundError(f"download produced no file for {playlist[:80]}")
        path = matches[0]
    return path


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed: {proc.stderr.strip()[:300]}")


def _probe_duration(path: str) -> float:
    """Seconds of the muxed file; 0.0 when ffprobe cannot tell."""
    try:
        proc = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", path],
            capture_output=True, text=True, timeout=120,
        )
        return float(proc.stdout.strip() or 0)
    except Exception:  # noqa: BLE001
        return 0.0


def pick_audio(plan: dict, key: str | None) -> dict | None:
    audios = [a for a in plan["audios"] if a.get("playlist")]
    if not audios:
        return None
    if key:
        for a in audios:
            if a["key"] == key:
                return a
    for a in audios:
        if a["default"]:
            return a
    for a in audios:
        if a["lang"] == "eng":
            return a
    return audios[0]


def pick_quality(plan: dict, key: str | None) -> dict:
    qs = plan["qualities"]
    if key and key != "best":
        for q in qs:
            if q["key"] == key:
                return q
        raise RuntimeError(f"quality {key} not available")
    return qs[0]


def download(plan: dict, out_dir: str, quality: str | None = None,
             audio: str | None = None, want_subs: bool = True,
             on_progress=None) -> tuple[str, int, str | None]:
    """Download one quality + one audio track, mux to MP4. Returns (path, size, srt).

    Subtitles are saved as a separate `<name>.srt` next to the video (not muxed).

    `on_progress(label, yt_dlp_progress_dict)` is called from the download
    thread; label is "video" or "audio".
    """
    os.makedirs(out_dir, exist_ok=True)
    q = pick_quality(plan, quality)
    a = pick_audio(plan, audio)
    referer = plan["referer"]
    title = _sanitize(plan["title"])
    year = plan.get("year") or ""

    tmp = tempfile.mkdtemp(prefix="framex_", dir=out_dir)
    try:
        logger.info(f"frameXTV: video {q['key']} ← {q['playlist'][:100]}")
        vpath = _ydl_download(
            q["playlist"], referer, os.path.join(tmp, "video.%(ext)s"),
            _phase(on_progress, "video"),
        )

        apath = None
        if a:
            logger.info(f"frameXTV: audio {a['key']} ← {a['playlist'][:100]}")
            apath = _ydl_download(
                a["playlist"], referer, os.path.join(tmp, "audio.%(ext)s"),
                _phase(on_progress, "audio"),
            )

        suffix = f" ({year})" if year else ""
        res = f" [{q['key']}]" if q["key"] != "original" else ""
        out_path = os.path.join(out_dir, f"{title}{suffix}{res}.mp4")

        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", vpath]
        if apath:
            cmd += ["-i", apath]
        cmd += ["-map", "0:v:0"]
        if apath:
            cmd += ["-map", "1:a:0"]
        else:
            # No separate audio rendition: the provider muxed it into the video.
            cmd += ["-map", "0:a?"]
        cmd += ["-c", "copy", "-movflags", "+faststart", "-metadata", f"title={plan['title']}"]
        cmd += [out_path]
        _run(cmd)
        size = os.path.getsize(out_path)
        dur = _probe_duration(out_path)
        if size < 5_000_000 or dur < 60:
            os.remove(out_path)
            raise RuntimeError(
                f"frameXTV: stream produced only {dur:.0f}s / {size / 1e6:.1f} MB "
                "— provider served a stub, not the title"
            )
        srt = None
        if want_subs:
            if pick_sub(plan):
                tmp_srt = _download_subs(plan, tmp, referer)
                if tmp_srt:
                    srt = os.path.splitext(out_path)[0] + ".srt"
                    shutil.copyfile(tmp_srt, srt)
            else:
                logger.info(f"frameXTV: no English subtitles for {plan['title']}")
        return out_path, size, srt
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def pick_sub(plan: dict) -> dict | None:
    """English subtitle track only (default one first). No English → nothing."""
    eng = [
        s for s in (plan.get("subs") or [])
        if s.get("url") and (s.get("lang") or s.get("language") or "").lower().startswith("en")
    ]
    if not eng:
        return None
    for s in eng:
        if s.get("isDefault"):
            return s
    return eng[0]


def _download_subs(plan: dict, tmp: str, referer: str) -> str | None:
    """Fetch the chosen subtitle track and convert it to SRT in `tmp`."""
    chosen = pick_sub(plan)
    if not chosen:
        return None
    try:
        r = _get(chosen["url"], headers={"Referer": referer})
        if r.status_code != 200 or not r.text.strip():
            return None
        body = r.text
        # The API labels every track `vtt` but serves plain SRT too.
        fmt = "webvtt" if body.lstrip().upper().startswith("WEBVTT") else "srt"
        raw = os.path.join(tmp, "subs.dl")
        with open(raw, "w", encoding="utf-8", errors="replace") as f:
            f.write(body)
        srt = os.path.join(tmp, "subs.srt")
        _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", fmt, "-i", raw, srt])
        return srt if os.path.exists(srt) else None
    except Exception as e:  # noqa: BLE001 - subs are optional
        logger.info(f"frameXTV subs skipped: {e}")
        return None
