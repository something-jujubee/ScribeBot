import re
import os
import base64
from datetime import datetime
from pathlib import Path

def sanitize_filename(title):
    return re.sub(r'[^\w\s-]', '', title).strip()

def image_to_base64(image_path):
    """Convert an image file to base64 data URI."""
    with open(image_path, "rb") as f:
        data = f.read()
    return f"data:image/jpeg;base64,{base64.b64encode(data).decode()}"

def save_as_html(title, summary, url, obsidian_path, hashtags, frame_paths=None):
    """
    Saves the video summary as a rich, self-contained HTML file with embedded screenshots.
    """
    Path(obsidian_path).mkdir(parents=True, exist_ok=True)
    clean_title = sanitize_filename(title)
    file_path = os.path.join(obsidian_path, f"{clean_title}.html")

    # Build screenshot HTML
    screenshots_html = ""
    if frame_paths:
        screenshots_html += '<div class="screenshots">\n<h2>📸 Key Screenshots</h2>\n'
        for i, fp in enumerate(frame_paths, 1):
            b64 = image_to_base64(fp)
            screenshots_html += f'  <figure>\n    <img src="{b64}" alt="Screenshot {i}" loading="lazy">\n    <figcaption>Frame {i}</figcaption>\n  </figure>\n'
        screenshots_html += '</div>\n'

    # Convert summary newlines to <p> tags for cleaner HTML
    paragraphs = "\n".join(f"<p>{line}</p>" for line in summary.split("\n") if line.strip())

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{clean_title} — ScribeBot Note</title>
<style>
  :root {{ --bg: #1a1a2e; --fg: #e0e0e0; --accent: #00d4aa; --muted: #8899a6; }}
  body {{ font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--fg); line-height: 1.6; max-width: 720px; margin: 0 auto; padding: 2rem; }}
  h1 {{ color: var(--accent); border-bottom: 2px solid var(--accent); padding-bottom: .5rem; }}
  h2 {{ color: var(--accent); margin-top: 2rem; }}
  .meta {{ color: var(--muted); font-size: .9rem; margin-bottom: 1.5rem; }}
  .tags {{ display: flex; flex-wrap: wrap; gap: .4rem; margin: 1rem 0; }}
  .tag {{ background: rgba(0,212,170,.15); color: var(--accent); padding: .2rem .6rem; border-radius: 999px; font-size: .8rem; }}
  .screenshots {{ display: grid; gap: 1rem; margin: 1.5rem 0; }}
  .screenshots img {{ width: 100%; border-radius: 8px; border: 1px solid #333; }}
  figure {{ margin: 0; }}
  figcaption {{ color: var(--muted); font-size: .8rem; text-align: center; margin-top: .3rem; }}
  a {{ color: var(--accent); }}
  hr {{ border: none; border-top: 1px solid #333; margin: 2rem 0; }}
</style>
</head>
<body>
<h1>🎙️ {clean_title}</h1>
<div class="meta">
  <strong>Source:</strong> <a href="{url}" target="_blank">{url}</a><br>
  <strong>Scribed:</strong> {datetime.now().strftime("%Y-%m-%d %H:%M")}
</div>
<div class="tags">
  {''.join(f'<span class="tag">{t}</span>' for t in hashtags.split())}
</div>
<hr>
{screenshots_html}
<h2>📝 Transcription & Summary</h2>
{paragraphs}
</body>
</html>"""

    with open(file_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    return file_path


def save_webpage_as_html(scraped_page, obsidian_path, hashtags=""):
    """
    Saves a scraped webpage or Reddit thread as a rich, self-contained HTML file.
    Embeds images inline as base64 and lists all referenced links.
    """
    Path(obsidian_path).mkdir(parents=True, exist_ok=True)
    clean_title = sanitize_filename(scraped_page.title)
    file_path = os.path.join(obsidian_path, f"{clean_title}.html")

    # ── Inline images ─────────────────────────────────────────────
    images_html = ""
    if scraped_page.images:
        images_html += '<div class="screenshots">\n<h2>🖼️ Images</h2>\n'
        for img in scraped_page.images:
            try:
                b64 = image_to_base64(img["path"])
                alt = img.get("alt", "Image")
                images_html += f'  <figure>\n    <img src="{b64}" alt="{alt}" loading="lazy">\n    <figcaption>{alt}</figcaption>\n  </figure>\n'
            except Exception as e:
                logger = logging.getLogger(__name__)
                logger.warning(f"Failed to embed image {img.get('src_url')}: {e}")
        images_html += '</div>\n'

    # ── Referenced links ────────────────────────────────────────────
    links_html = ""
    if scraped_page.links:
        links_html += '<div class="referenced-links">\n<h2>🔗 Referenced Links</h2>\n<ul>\n'
        for link in scraped_page.links:
            href = link["url"]
            txt = link["text"]
            links_html += f'  <li><a href="{href}" target="_blank">{txt}</a> <span class="muted">({href[:60]}{"..." if len(href) > 60 else ""})</span></li>\n'
        links_html += '</ul>\n</div>\n'

    # ── Body text (preserve newlines as paragraphs) ─────────────────
    paragraphs = "\n".join(f"<p>{line}</p>" for line in scraped_page.text.split("\n") if line.strip())

    # ── Reddit-specific meta ──────────────────────────────────────
    meta_extra = ""
    if scraped_page.source_type == "reddit":
        meta_extra = (
            f"<strong>Subreddit:</strong> {scraped_page.subreddit}<br>\n"
            f"<strong>Author:</strong> {scraped_page.author}<br>\n"
            f"<strong>Upvotes:</strong> {scraped_page.upvotes}<br>\n"
        )
        if scraped_page.date:
            meta_extra += f"<strong>Posted:</strong> {scraped_page.date}<br>\n"

    if scraped_page.author and scraped_page.source_type != "reddit":
        meta_extra += f"<strong>Author:</strong> {scraped_page.author}<br>\n"
    if scraped_page.date and scraped_page.source_type != "reddit":
        meta_extra += f"<strong>Published:</strong> {scraped_page.date}<br>\n"

    emoji = "🗞️" if scraped_page.source_type == "article" else "📌"

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{clean_title} — ScribeBot Note</title>
<style>
  :root {{ --bg: #1a1a2e; --fg: #e0e0e0; --accent: #00d4aa; --muted: #8899a6; }}
  body {{ font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--fg); line-height: 1.6; max-width: 720px; margin: 0 auto; padding: 2rem; }}
  h1 {{ color: var(--accent); border-bottom: 2px solid var(--accent); padding-bottom: .5rem; }}
  h2 {{ color: var(--accent); margin-top: 2rem; }}
  .meta {{ color: var(--muted); font-size: .9rem; margin-bottom: 1.5rem; }}
  .tags {{ display: flex; flex-wrap: wrap; gap: .4rem; margin: 1rem 0; }}
  .tag {{ background: rgba(0,212,170,.15); color: var(--accent); padding: .2rem .6rem; border-radius: 999px; font-size: .8rem; }}
  .screenshots {{ display: grid; gap: 1rem; margin: 1.5rem 0; }}
  .screenshots img {{ width: 100%; border-radius: 8px; border: 1px solid #333; }}
  figure {{ margin: 0; }}
  figcaption {{ color: var(--muted); font-size: .8rem; text-align: center; margin-top: .3rem; }}
  a {{ color: var(--accent); }}
  a:hover {{ text-decoration: underline; }}
  hr {{ border: none; border-top: 1px solid #333; margin: 2rem 0; }}
  .referenced-links ul {{ padding-left: 1.2rem; }}
  .referenced-links li {{ margin-bottom: .4rem; }}
  .muted {{ color: var(--muted); font-size: .85rem; }}
</style>
</head>
<body>
<h1>{emoji} {clean_title}</h1>
<div class="meta">
  <strong>Source:</strong> <a href="{scraped_page.url}" target="_blank">{scraped_page.url}</a><br>
  <strong>Type:</strong> {scraped_page.source_type.title()}<br>
  {meta_extra}
  <strong>Scribed:</strong> {datetime.now().strftime("%Y-%m-%d %H:%M")}
</div>
<div class="tags">
  {''.join(f'<span class="tag">{t}</span>' for t in hashtags.split())}
</div>
<hr>
{images_html}
<h2>📝 Summary</h2>
{paragraphs}
{links_html}
</body>
</html>"""

    with open(file_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    return file_path


def save_uploaded_as_html(title, summary, file_name, obsidian_path, hashtags, frame_paths=None, transcript=None):
    """
    Saves an uploaded file (video/audio/voice) summary as a rich, self-contained HTML file.
    Includes embedded frames and an optional full transcript section.
    """
    Path(obsidian_path).mkdir(parents=True, exist_ok=True)
    clean_title = sanitize_filename(title)
    file_path = os.path.join(obsidian_path, f"{clean_title}.html")

    # Build screenshot HTML
    screenshots_html = ""
    if frame_paths:
        screenshots_html += '<div class="screenshots">\n<h2>📸 Key Screenshots</h2>\n'
        for i, fp in enumerate(frame_paths, 1):
            b64 = image_to_base64(fp)
            screenshots_html += f'  <figure>\n    <img src="{b64}" alt="Screenshot {i}" loading="lazy">\n    <figcaption>Frame {i}</figcaption>\n  </figure>\n'
        screenshots_html += '</div>\n'

    # Transcript section (collapsible)
    transcript_html = ""
    if transcript:
        safe_transcript = transcript.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        transcript_html = (
            '<details class="transcript">\n'
            '  <summary><h2>📜 Full Transcript</h2></summary>\n'
            f'  <pre>{safe_transcript}</pre>\n'
            '</details>\n'
        )

    # Summary paragraphs
    paragraphs = "\n".join(f"<p>{line}</p>" for line in summary.split("\n") if line.strip())

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{clean_title} — ScribeBot Note</title>
<style>
  :root {{ --bg: #1a1a2e; --fg: #e0e0e0; --accent: #00d4aa; --muted: #8899a6; }}
  body {{ font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--fg); line-height: 1.6; max-width: 720px; margin: 0 auto; padding: 2rem; }}
  h1 {{ color: var(--accent); border-bottom: 2px solid var(--accent); padding-bottom: .5rem; }}
  h2 {{ color: var(--accent); margin-top: 2rem; }}
  .meta {{ color: var(--muted); font-size: .9rem; margin-bottom: 1.5rem; }}
  .tags {{ display: flex; flex-wrap: wrap; gap: .4rem; margin: 1rem 0; }}
  .tag {{ background: rgba(0,212,170,.15); color: var(--accent); padding: .2rem .6rem; border-radius: 999px; font-size: .8rem; }}
  .screenshots {{ display: grid; gap: 1rem; margin: 1.5rem 0; }}
  .screenshots img {{ width: 100%; border-radius: 8px; border: 1px solid #333; }}
  figure {{ margin: 0; }}
  figcaption {{ color: var(--muted); font-size: .8rem; text-align: center; margin-top: .3rem; }}
  a {{ color: var(--accent); }}
  hr {{ border: none; border-top: 1px solid #333; margin: 2rem 0; }}
  details.transcript {{ margin: 1.5rem 0; background: rgba(0,0,0,.2); border-radius: 8px; padding: 1rem; }}
  details.transcript summary {{ cursor: pointer; font-weight: bold; color: var(--accent); }}
  details.transcript summary h2 {{ display: inline; margin: 0; font-size: 1.25rem; }}
  details.transcript pre {{ white-space: pre-wrap; word-wrap: break-word; color: var(--fg); font-family: monospace; font-size: .9rem; margin-top: .5rem; }}
</style>
</head>
<body>
<h1>📤 {clean_title}</h1>
<div class="meta">
  <strong>Source:</strong> Telegram upload — {file_name}<br>
  <strong>Scribed:</strong> {datetime.now().strftime("%Y-%m-%d %H:%M")}
</div>
<div class="tags">
  {''.join(f'<span class="tag">{t}</span>' for t in hashtags.split())}
</div>
<hr>
{screenshots_html}
<h2>📝 Summary</h2>
{paragraphs}
{transcript_html}
</body>
</html>"""

    with open(file_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    return file_path


def save_consolidated_chunks_html(final_title, final_summary, chunk_summaries, source_name,
                                   obsidian_path, hashtags, frame_paths=None, transcript=None):
    """
    Save a consolidated note from chunked video/audio processing.
    Displays the final consolidated summary prominently,
    with individual chunk summaries in collapsible details.
    """
    Path(obsidian_path).mkdir(parents=True, exist_ok=True)
    clean_title = sanitize_filename(final_title)
    file_path = os.path.join(obsidian_path, f"{clean_title}.html")

    # Screenshots
    screenshots_html = ""
    if frame_paths:
        screenshots_html += '<div class="screenshots">\n<h2>📸 Key Screenshots</h2>\n'
        for i, fp in enumerate(frame_paths, 1):
            b64 = image_to_base64(fp)
            screenshots_html += f'  <figure>\n    <img src="{b64}" alt="Screenshot {i}" loading="lazy">\n    <figcaption>Frame {i}</figcaption>\n  </figure>\n'
        screenshots_html += '</div>\n'

    # Final summary paragraphs
    final_paragraphs = "\n".join(f"<p>{line}</p>" for line in final_summary.split("\n") if line.strip())

    # Chunk summaries (collapsible)
    chunks_html = ""
    for i, chunk in enumerate(chunk_summaries, 1):
        chunk_lines = "\n".join(f"<p>{line}</p>" for line in chunk["summary"].split("\n") if line.strip())
        chunks_html += (
            f'<details class="chunk">\n'
            f'  <summary><strong>Segment {i}: {chunk["title"]}</strong></summary>\n'
            f'  <div class="chunk-body">{chunk_lines}</div>\n'
            f'</details>\n'
        )

    # Full transcript
    transcript_html = ""
    if transcript:
        safe_transcript = transcript.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        transcript_html = (
            '<details class="transcript">\n'
            '  <summary><h2>📜 Full Transcript</h2></summary>\n'
            f'  <pre>{safe_transcript}</pre>\n'
            '</details>\n'
        )

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{clean_title} — ScribeBot Note</title>
<style>
  :root {{ --bg: #1a1a2e; --fg: #e0e0e0; --accent: #00d4aa; --muted: #8899a6; }}
  body {{ font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--fg); line-height: 1.6; max-width: 720px; margin: 0 auto; padding: 2rem; }}
  h1 {{ color: var(--accent); border-bottom: 2px solid var(--accent); padding-bottom: .5rem; }}
  h2 {{ color: var(--accent); margin-top: 2rem; }}
  .meta {{ color: var(--muted); font-size: .9rem; margin-bottom: 1.5rem; }}
  .tags {{ display: flex; flex-wrap: wrap; gap: .4rem; margin: 1rem 0; }}
  .tag {{ background: rgba(0,212,170,.15); color: var(--accent); padding: .2rem .6rem; border-radius: 999px; font-size: .8rem; }}
  .screenshots {{ display: grid; gap: 1rem; margin: 1.5rem 0; }}
  .screenshots img {{ width: 100%; border-radius: 8px; border: 1px solid #333; }}
  figure {{ margin: 0; }}
  figcaption {{ color: var(--muted); font-size: .8rem; text-align: center; margin-top: .3rem; }}
  a {{ color: var(--accent); }}
  hr {{ border: none; border-top: 1px solid #333; margin: 2rem 0; }}
  details.transcript {{ margin: 1.5rem 0; background: rgba(0,0,0,.2); border-radius: 8px; padding: 1rem; }}
  details.transcript summary {{ cursor: pointer; font-weight: bold; color: var(--accent); }}
  details.transcript summary h2 {{ display: inline; margin: 0; font-size: 1.25rem; }}
  details.transcript pre {{ white-space: pre-wrap; word-wrap: break-word; color: var(--fg); font-family: monospace; font-size: .9rem; margin-top: .5rem; }}
  details.chunk {{ margin: .8rem 0; background: rgba(0,0,0,.15); border-radius: 6px; padding: .8rem; }}
  details.chunk summary {{ cursor: pointer; color: var(--accent); font-weight: 600; }}
  details.chunk summary:hover {{ text-decoration: underline; }}
  .chunk-body {{ margin-top: .6rem; padding-left: .5rem; border-left: 2px solid var(--accent); }}
  .final {{ background: rgba(0,212,170,.08); border-radius: 8px; padding: 1rem; margin: 1rem 0; }}
</style>
</head>
<body>
<h1>📤 {clean_title}</h1>
<div class="meta">
  <strong>Source:</strong> {source_name}<br>
  <strong>Segments:</strong> {len(chunk_summaries)} × 5-minute chunks<br>
  <strong>Scribed:</strong> {datetime.now().strftime("%Y-%m-%d %H:%M")}
</div>
<div class="tags">
  {''.join(f'<span class="tag">{t}</span>' for t in hashtags.split())}
</div>
<hr>
{screenshots_html}
<div class="final">
  <h2>📝 Consolidated Summary</h2>
  {final_paragraphs}
</div>
<hr>
<h2>📋 Segment Summaries</h2>
{chunks_html}
{transcript_html}
</body>
</html>"""

    with open(file_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    return file_path