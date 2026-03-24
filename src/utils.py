"""Utility helpers shared across the deep-scraper modules."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import time
from pathlib import Path
from typing import Iterable
from urllib.parse import urljoin, urlparse

import requests
from PIL import Image

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}


def make_session(headers: dict | None = None, timeout: int = 20) -> requests.Session:
    """Return a requests.Session with sensible defaults."""
    session = requests.Session()
    session.headers.update(headers or DEFAULT_HEADERS)
    session.timeout = timeout  # type: ignore[attr-defined]
    return session


def fetch_url(
    url: str,
    session: requests.Session | None = None,
    retries: int = 3,
    delay: float = 1.5,
) -> requests.Response | None:
    """GET *url* with retries.  Returns None on persistent failure."""
    sess = session or make_session()
    for attempt in range(retries):
        try:
            resp = sess.get(url, timeout=20)
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            logger.debug("fetch_url attempt %d failed for %s: %s", attempt + 1, url, exc)
            if attempt < retries - 1:
                time.sleep(delay)
    return None


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

def download_image(
    url: str,
    dest_dir: str | Path,
    session: requests.Session | None = None,
) -> Path | None:
    """Download an image from *url* to *dest_dir*.  Returns the saved Path or None."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    sess = session or make_session()
    resp = fetch_url(url, session=sess)
    if resp is None or not resp.content:
        return None

    ext = _guess_image_ext(url, resp.headers.get("Content-Type", ""))
    filename = _url_to_filename(url) + ext
    dest = dest_dir / filename
    dest.write_bytes(resp.content)

    if not _is_valid_image(dest):
        dest.unlink(missing_ok=True)
        return None

    return dest


def _guess_image_ext(url: str, content_type: str) -> str:
    ct_map = {
        "image/jpeg": ".jpg",
        "image/png": ".png",
        "image/gif": ".gif",
        "image/webp": ".webp",
    }
    for ct, ext in ct_map.items():
        if ct in content_type:
            return ext
    for ext in (".jpg", ".jpeg", ".png", ".gif", ".webp"):
        if ext in url.lower():
            return ext
    return ".jpg"


def _url_to_filename(url: str) -> str:
    return hashlib.md5(url.encode()).hexdigest()[:16]


def _is_valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# URL helpers
# ---------------------------------------------------------------------------

def is_image_url(url: str) -> bool:
    """Return True if *url* looks like a direct image link."""
    img_exts = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tiff"}
    parsed = urlparse(url)
    ext = os.path.splitext(parsed.path)[-1].lower()
    return ext in img_exts


def normalize_url(base: str, href: str) -> str | None:
    """Resolve *href* against *base*, returning None for non-http(s) links."""
    try:
        full = urljoin(base, href)
        parsed = urlparse(full)
        if parsed.scheme not in ("http", "https"):
            return None
        return full
    except Exception:
        return None


def same_domain(url_a: str, url_b: str) -> bool:
    """Return True if both URLs share the same network location (domain)."""
    return urlparse(url_a).netloc == urlparse(url_b).netloc


def dedupe_urls(urls: Iterable[str]) -> list[str]:
    """Remove duplicate URLs while preserving order."""
    seen: set[str] = set()
    result: list[str] = []
    for u in urls:
        if u not in seen:
            seen.add(u)
            result.append(u)
    return result


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """Collapse whitespace and strip a string."""
    return re.sub(r"\s+", " ", text).strip()
