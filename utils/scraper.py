"""
ScribeBot Web Scraper
---------------------
Handles Reddit (JSON API) and general webpage scraping.
Extracts text, inline images, and all referenced links.
Images are downloaded and saved to a temp directory for later
base64 embedding into HTML.
"""

import os
import re
import json
import hashlib
import logging
import tempfile
from pathlib import Path
from urllib.parse import urljoin, urlparse, unquote
from typing import Optional

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/135.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
    "Referer": "https://www.google.com/",
}

# ── Public data model ──────────────────────────────────────────────

class ScrapedPage:
    """Container for scraped webpage data."""
    def __init__(
        self,
        title: str,
        url: str,
        text: str,
        images: list,       # list of dicts: {path, alt, src_url, inline_html}
        links: list,        # list of dicts: {url, text}
        source_type: str,   # "reddit" | "article" | "generic"
        author: str = "",
        date: str = "",
        subreddit: str = "",
        upvotes: int = 0,
        comments_text: str = "",
    ):
        self.title = title
        self.url = url
        self.text = text
        self.images = images
        self.links = links
        self.source_type = source_type
        self.author = author
        self.date = date
        self.subreddit = subreddit
        self.upvotes = upvotes
        self.comments_text = comments_text


# ════════════════════════════════════════════════════════════════════
# Reddit scraper
# ════════════════════════════════════════════════════════════════════

def _is_reddit_url(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.netloc.lower().endswith("reddit.com")


def _resolve_reddit_url(url: str) -> str:
    """Follow redirects to resolve Reddit share/short URLs to real post URLs."""
    parsed = urlparse(url)
    # Reddit share URLs: /r/<sub>/s/<hash>
    if parsed.path.startswith("/r/") and "/s/" in parsed.path:
        try:
            resp = requests.head(url, headers=DEFAULT_HEADERS, timeout=15, allow_redirects=True)
            return resp.url
        except Exception as e:
            logger.warning(f"Redirect resolution failed for {url}: {e}")
    return url


def _reddit_json_url(url: str) -> str:
    """Convert a Reddit post URL to its JSON API endpoint.
    Strips tracking query params that block JSON API access."""
    url = _resolve_reddit_url(url)
    parsed = urlparse(url)
    # Clean path: remove trailing slash, append .json
    clean_path = parsed.path.rstrip("/")
    if not clean_path.endswith(".json"):
        clean_path += ".json"
    # Rebuild URL with only scheme+netloc+clean_path + raw_json param
    return f"{parsed.scheme}://{parsed.netloc}{clean_path}?raw_json=1"


def scrape_reddit(url: str, max_comments: int = 20) -> ScrapedPage:
    """
    Scrape a Reddit post via the public JSON API.
    Returns a ScrapedPage with post body, top comments, images, and links.
    """
    json_url = _reddit_json_url(url)
    resp = requests.get(json_url, headers=DEFAULT_HEADERS, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    # data[0] = post listing, data[1] = comments listing
    post_listing = data[0]["data"]["children"][0]["data"]
    comments_listing = data[1]["data"]["children"]

    title = post_listing.get("title", "Untitled Reddit Post")
    author = f"u/{post_listing.get('author', 'unknown')}"
    subreddit = post_listing.get("subreddit_name_prefixed", "")
    upvotes = post_listing.get("ups", 0)
    created_utc = post_listing.get("created_utc")
    date = _utc_to_date(created_utc) if created_utc else ""

    # Selftext (body)
    selftext = post_listing.get("selftext", "") or ""
    if selftext == "[deleted]":
        selftext = "[Post body deleted]"

    # Collect images from post preview / gallery / media_metadata
    images = []
    temp_dir = _temp_images_dir(url)

    # 1) Thumbnail / preview
    preview = post_listing.get("preview", {})
    if preview:
        imgs = preview.get("images", [])
        for img in imgs:
            src = _best_reddit_image(img)
            if src:
                local_path = _download_image(src, temp_dir)
                if local_path:
                    images.append({
                        "path": local_path,
                        "alt": "Reddit preview",
                        "src_url": src,
                    })

    # 2) Gallery posts (crosspost_parent_list also sometimes has media)
    media_meta = post_listing.get("media_metadata", {})
    for media_id, meta in media_meta.items():
        if meta.get("e") == "Image":
            # Reddit gallery: pick the largest available
            best = meta.get("s", {}).get("u") or meta.get("s", {}).get("gif")
            if not best:
                continue
            local_path = _download_image(best, temp_dir)
            if local_path:
                images.append({
                    "path": local_path,
                    "alt": f"Gallery image {media_id}",
                    "src_url": best,
                })

    # 3) Crosspost gallery images
    crossposts = post_listing.get("crosspost_parent_list", [])
    for cp in crossposts:
        cp_meta = cp.get("media_metadata", {})
        for media_id, meta in cp_meta.items():
            if meta.get("e") == "Image":
                best = meta.get("s", {}).get("u") or meta.get("s", {}).get("gif")
                if best:
                    local_path = _download_image(best, temp_dir)
                    if local_path:
                        images.append({
                            "path": local_path,
                            "alt": f"Crosspost gallery image {media_id}",
                            "src_url": best,
                        })

    # Collect top comments
    comments_texts = []
    for child in comments_listing[:max_comments]:
        if child.get("kind") != "t1":
            continue
        cdata = child["data"]
        body = cdata.get("body", "")
        author = cdata.get("author", "unknown")
        score = cdata.get("ups", 0)
        if body and body != "[deleted]":
            comments_texts.append(f"— u/{author} (+{score}): {body}")

    all_comments = "\n\n".join(comments_texts)

    # Combine post + comments for full text
    full_text = f"**Post:**\n{selftext}\n\n**Top Comments:**\n{all_comments}" if all_comments else selftext

    # Extract all links from post body + comments
    all_links = []
    seen_urls = set()
    for source in [selftext, all_comments]:
        for match in re.finditer(r'\[(.*?)\]\((.*?)\)', source):
            anchor, href = match.group(1), match.group(2)
            if href not in seen_urls:
                seen_urls.add(href)
                all_links.append({"url": href, "text": anchor})
        # Also bare URLs
        for match in re.finditer(r'https?://[^\s\)\"\'<>]+', source):
            href = match.group(0)
            if href not in seen_urls:
                seen_urls.add(href)
                all_links.append({"url": href, "text": href[:80]})

    return ScrapedPage(
        title=title,
        url=url,
        text=full_text,
        images=images,
        links=all_links,
        source_type="reddit",
        author=author,
        date=date,
        subreddit=subreddit,
        upvotes=upvotes,
        comments_text=all_comments,
    )


def _best_reddit_image(img_dict: dict) -> Optional[str]:
    """Pick the highest-resolution image from Reddit's preview dict."""
    # img_dict has 'source' (full) and 'resolutions' (thumbnails)
    src = img_dict.get("source", {}).get("url")
    if src:
        return unquote(src)
    resolutions = img_dict.get("resolutions", [])
    if resolutions:
        return unquote(resolutions[-1]["url"])
    return None


# ════════════════════════════════════════════════════════════════════
# Generic webpage scraper
# ════════════════════════════════════════════════════════════════════

def scrape_webpage(url: str) -> ScrapedPage:
    """
    Scrape a generic webpage. Tries trafilatura first, falls back to BS4.
    Downloads images for inline embedding and extracts all links.
    """
    resp = requests.get(url, headers=DEFAULT_HEADERS, timeout=30)
    resp.raise_for_status()
    html = resp.text
    soup = BeautifulSoup(html, "lxml")

    title = _extract_title(soup, url)
    author = _extract_author(soup)
    date = _extract_date(soup)
    text = _extract_article_text(html, url)

    temp_dir = _temp_images_dir(url)

    # Extract content images (skip tiny icons, ads, avatars)
    images = []
    seen_src = set()
    for img in soup.find_all("img"):
        src = img.get("src") or img.get("data-src") or img.get("data-original")
        if not src:
            continue
        src = urljoin(url, src)
        if src in seen_src:
            continue
        seen_src.add(src)

        # Heuristic: skip tiny images and known ad/tracking patterns
        width = _int_or_none(img.get("width"))
        height = _int_or_none(img.get("height"))
        if width and width < 80:
            continue
        if height and height < 80:
            continue
        if _is_ad_or_tracking(src):
            continue

        local_path = _download_image(src, temp_dir)
        if local_path:
            alt = img.get("alt", "") or "Image"
            images.append({
                "path": local_path,
                "alt": alt[:120],
                "src_url": src,
            })

    # Extract all links from the article body (not nav/footer)
    links = []
    seen_urls = set()
    article_body = _find_article_element(soup)
    search_root = article_body if article_body else soup
    for a in search_root.find_all("a", href=True):
        href = urljoin(url, a["href"])
        if href.startswith(("javascript:", "mailto:", "tel:")):
            continue
        if href in seen_urls:
            continue
        seen_urls.add(href)
        text_content = a.get_text(strip=True)[:120]
        if not text_content:
            text_content = href[:80]
        links.append({"url": href, "text": text_content})

    return ScrapedPage(
        title=title,
        url=url,
        text=text,
        images=images,
        links=links,
        source_type="article",
        author=author,
        date=date,
    )


# ════════════════════════════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════════════════════════════

def _extract_title(soup: BeautifulSoup, fallback_url: str) -> str:
    og = soup.find("meta", property="og:title")
    if og and og.get("content"):
        return og["content"].strip()
    title_tag = soup.find("title")
    if title_tag and title_tag.string:
        return title_tag.string.strip()
    h1 = soup.find("h1")
    if h1 and h1.get_text(strip=True):
        return h1.get_text(strip=True)
    return Path(urlparse(fallback_url).path).name or "Untitled Page"


def _extract_author(soup: BeautifulSoup) -> str:
    for prop in ["author", "article:author", "og:article:author"]:
        tag = soup.find("meta", property=prop) or soup.find("meta", attrs={"name": prop})
        if tag and tag.get("content"):
            return tag["content"].strip()
    # Schema.org
    author_tag = soup.find(attrs={"itemprop": "author"})
    if author_tag:
        return author_tag.get_text(strip=True)
    return ""


def _extract_date(soup: BeautifulSoup) -> str:
    for prop in ["article:published_time", "publishedDate", "datePublished", "og:article:published_time"]:
        tag = soup.find("meta", property=prop) or soup.find("meta", attrs={"name": prop})
        if tag and tag.get("content"):
            return tag["content"].strip()[:10]
    time_tag = soup.find("time")
    if time_tag and time_tag.get("datetime"):
        return time_tag["datetime"][:10]
    return ""


def _extract_article_text(html: str, url: str) -> str:
    """Try trafilatura first, fall back to BS4."""
    try:
        import trafilatura
        extracted = trafilatura.extract(
            html,
            url=url,
            include_comments=False,
            include_tables=True,
            deduplicate=True,
            target_language="en",
        )
        if extracted and len(extracted.strip()) > 100:
            return extracted.strip()
    except Exception as e:
        logger.warning(f"trafilatura extraction failed: {e}, falling back to BS4")

    # Fallback: BS4 — grab paragraphs from likely article container
    soup = BeautifulSoup(html, "lxml")
    article = _find_article_element(soup)
    if article:
        paragraphs = article.find_all(["p", "h2", "h3", "li"])
    else:
        paragraphs = soup.find_all(["p", "h2", "h3", "li"])

    texts = []
    for p in paragraphs:
        txt = p.get_text(strip=True)
        if len(txt) > 30:
            texts.append(txt)
    return "\n\n".join(texts)


def _find_article_element(soup: BeautifulSoup):
    """Find the main article/content container."""
    for sel in ["article", "main", '[role="main"]',
                ".post-content", ".entry-content", ".article-content",
                ".content", "#content", ".story-body"]:
        el = soup.select_one(sel)
        if el:
            return el
    return None


def _is_ad_or_tracking(src: str) -> bool:
    ad_patterns = [
        "googleads", "doubleclick", "adsystem", "googlesyndication",
        "facebook.com/tr", "analytics", "pixel", "tracking",
        "sponsored", "promo", "banner", "ad.jp",
    ]
    low = src.lower()
    return any(p in low for p in ad_patterns)


def _download_image(url: str, dest_dir: str) -> Optional[str]:
    """Download an image and return its local path."""
    try:
        resp = requests.get(url, headers=DEFAULT_HEADERS, timeout=20, stream=True)
        resp.raise_for_status()
        # Quick content-type check
        ctype = resp.headers.get("Content-Type", "").lower()
        if ctype and not ctype.startswith(("image/", "application/octet-stream")):
            return None

        # Determine extension
        parsed = urlparse(url)
        ext = os.path.splitext(parsed.path)[1].lower()
        if ext not in (".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".svg"):
            ext = ".jpg"

        name = hashlib.sha256(url.encode()).hexdigest()[:16] + ext
        path = os.path.join(dest_dir, name)
        with open(path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
        return path
    except Exception as e:
        logger.warning(f"Failed to download image {url}: {e}")
        return None


def _temp_images_dir(url: str) -> str:
    h = hashlib.sha256(url.encode()).hexdigest()[:12]
    d = os.path.join(tempfile.gettempdir(), f"scribe_scrape_{h}")
    Path(d).mkdir(parents=True, exist_ok=True)
    return d


def _utc_to_date(utc_ts: float) -> str:
    from datetime import datetime, timezone
    return datetime.fromtimestamp(utc_ts, tz=timezone.utc).strftime("%Y-%m-%d")


def _int_or_none(val) -> Optional[int]:
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


# ════════════════════════════════════════════════════════════════════
# Router
# ════════════════════════════════════════════════════════════════════

def is_media_url(url: str) -> bool:
    """Returns True if URL is a YouTube/TikTok/IG video — use video pipeline."""
    netloc = urlparse(url).netloc.lower()
    return any(
        d in netloc
        for d in [
            "youtube.com", "youtu.be",
            "tiktok.com", "vm.tiktok",
            "instagram.com", "instagr.am",
        ]
    )


def is_instagram_url(url: str) -> bool:
    """True for instagram.com / instagr.am reel or post URLs."""
    return any(d in urlparse(url).netloc.lower() for d in ("instagram.com", "instagr.am"))


def scrape_url(url: str) -> ScrapedPage:
    """Route URL to the appropriate scraper."""
    if _is_reddit_url(url):
        return scrape_reddit(url)
    return scrape_webpage(url)
