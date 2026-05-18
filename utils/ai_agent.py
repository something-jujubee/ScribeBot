def is_generic_title(title: str) -> bool:
    _GENERIC_TITLE_PATTERNS = [
        "video by", "photo by", "reels by", "tiktok by", "clip by",
        "igtv by", "shorts by", "watch on tiktok", "watch on instagram",
        "original sound",
    ]
    t = title.lower().strip()
    for pat in _GENERIC_TITLE_PATTERNS:
        if pat in t:
            return True
    if len(t) < 20:
        return True
    return False
