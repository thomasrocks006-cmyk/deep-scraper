"""Reverse image search module.

Submits a query image to reverse-image search engines (Google Lens, Bing
Visual Search, and TinEye) and returns URLs of pages that contain visually
similar images.

No paid API keys are required; all backends use public web endpoints.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from .utils import fetch_url, make_session

logger = logging.getLogger(__name__)


class ReverseImageResult(NamedTuple):
    """A page returned by a reverse image search."""

    url: str
    title: str
    source: str  # which engine returned this result


# ---------------------------------------------------------------------------
# TinEye backend
# ---------------------------------------------------------------------------

class TinEyeSearcher:
    """Submits an image to TinEye and parses result page URLs."""

    UPLOAD_URL = "https://tineye.com/search"

    def __init__(self, delay: float = 2.0) -> None:
        self._session = make_session()
        self._delay = delay

    def search_by_file(self, image_path: str | Path) -> list[ReverseImageResult]:
        """Upload a local image file to TinEye and return matched page URLs."""
        image_path = Path(image_path)
        if not image_path.exists():
            logger.warning("Image file not found: %s", image_path)
            return []

        try:
            with open(image_path, "rb") as fh:
                resp = self._session.post(
                    self.UPLOAD_URL,
                    files={"image": (image_path.name, fh, "image/jpeg")},
                    timeout=30,
                )
            resp.raise_for_status()
        except requests.RequestException as exc:
            logger.warning("TinEye upload failed: %s", exc)
            return []

        time.sleep(self._delay)
        return self._parse_results(resp.text)

    def search_by_url(self, image_url: str) -> list[ReverseImageResult]:
        """Submit an image URL to TinEye and return matched page URLs."""
        try:
            resp = self._session.get(
                self.UPLOAD_URL,
                params={"url": image_url},
                timeout=30,
            )
            resp.raise_for_status()
        except requests.RequestException as exc:
            logger.warning("TinEye URL search failed: %s", exc)
            return []

        time.sleep(self._delay)
        return self._parse_results(resp.text)

    def _parse_results(self, html: str) -> list[ReverseImageResult]:
        soup = BeautifulSoup(html, "lxml")
        results: list[ReverseImageResult] = []
        for match in soup.select("div.match, li.result"):
            a_tag = match.select_one("a.image-link, a[href]")
            if not a_tag:
                continue
            link = a_tag.get("href", "")
            if not link.startswith("http"):
                continue
            title_tag = match.select_one("span.image-domain, .result-title")
            title = title_tag.get_text(strip=True) if title_tag else link
            results.append(ReverseImageResult(url=link, title=title, source="tineye"))
        return results


# ---------------------------------------------------------------------------
# Bing Visual Search backend
# ---------------------------------------------------------------------------

class BingVisualSearcher:
    """Submits an image to Bing Visual Search (public web endpoint)."""

    UPLOAD_URL = "https://www.bing.com/images/search"
    # Bing uses a form-based upload at their image search page.
    VISUAL_URL = "https://www.bing.com/images/search?view=detailv2&iss=sbiupload"

    def __init__(self, delay: float = 2.0) -> None:
        self._session = make_session(
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/122.0.0.0 Safari/537.36"
                ),
                "Referer": "https://www.bing.com/",
            }
        )
        self._delay = delay

    def search_by_file(self, image_path: str | Path) -> list[ReverseImageResult]:
        """Upload a local image to Bing Visual Search."""
        image_path = Path(image_path)
        if not image_path.exists():
            logger.warning("Image file not found: %s", image_path)
            return []

        try:
            with open(image_path, "rb") as fh:
                resp = self._session.post(
                    self.VISUAL_URL,
                    files={"imgupload": (image_path.name, fh, "image/jpeg")},
                    data={"FORM": "SBIVSP"},
                    timeout=30,
                )
            resp.raise_for_status()
        except requests.RequestException as exc:
            logger.warning("Bing visual search upload failed: %s", exc)
            return []

        time.sleep(self._delay)
        return self._parse_results(resp.url, resp.text)

    def search_by_url(self, image_url: str) -> list[ReverseImageResult]:
        """Submit an image URL to Bing Visual Search."""
        try:
            resp = self._session.get(
                self.UPLOAD_URL,
                params={"view": "detailv2", "iss": "sbi", "q": f"imgurl:{image_url}"},
                timeout=30,
            )
            resp.raise_for_status()
        except requests.RequestException as exc:
            logger.warning("Bing visual URL search failed: %s", exc)
            return []

        time.sleep(self._delay)
        return self._parse_results(resp.url, resp.text)

    def _parse_results(self, base_url: str, html: str) -> list[ReverseImageResult]:
        soup = BeautifulSoup(html, "lxml")
        results: list[ReverseImageResult] = []
        for item in soup.select("a.iusc, .richcard a, .tag a"):
            link = item.get("href", "")
            if link.startswith("/"):
                link = urljoin("https://www.bing.com", link)
            if not link.startswith("http"):
                continue
            title = item.get("aria-label") or item.get_text(strip=True) or link
            results.append(ReverseImageResult(url=link, title=title, source="bing_visual"))
        return results


# ---------------------------------------------------------------------------
# Google Lens backend (public web, no API key)
# ---------------------------------------------------------------------------

class GoogleLensSearcher:
    """Submits an image URL to Google Lens and returns similar image pages."""

    LENS_URL = "https://lens.google.com/uploadbyurl"

    def __init__(self, delay: float = 2.0) -> None:
        self._session = make_session(
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Linux; Android 11; Pixel 5) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/122.0.6261.119 Mobile Safari/537.36"
                ),
            }
        )
        self._delay = delay

    def search_by_url(self, image_url: str) -> list[ReverseImageResult]:
        """Submit an image URL to Google Lens."""
        try:
            resp = self._session.get(
                self.LENS_URL,
                params={"url": image_url},
                timeout=30,
            )
            resp.raise_for_status()
        except requests.RequestException as exc:
            logger.warning("Google Lens search failed: %s", exc)
            return []

        time.sleep(self._delay)
        return self._parse_results(resp.text)

    def search_by_file(self, image_path: str | Path) -> list[ReverseImageResult]:
        """Upload a local image to Google Lens."""
        image_path = Path(image_path)
        if not image_path.exists():
            logger.warning("Image file not found: %s", image_path)
            return []

        upload_url = "https://lens.google.com/v3/upload"
        try:
            with open(image_path, "rb") as fh:
                resp = self._session.post(
                    upload_url,
                    files={"encoded_image": (image_path.name, fh, "image/jpeg")},
                    data={"image_content": ""},
                    timeout=30,
                )
            resp.raise_for_status()
        except requests.RequestException as exc:
            logger.warning("Google Lens file upload failed: %s", exc)
            return []

        time.sleep(self._delay)
        return self._parse_results(resp.text)

    def _parse_results(self, html: str) -> list[ReverseImageResult]:
        soup = BeautifulSoup(html, "lxml")
        results: list[ReverseImageResult] = []
        # Google Lens returns results in various div/anchor structures
        for a_tag in soup.select("a[href]"):
            link = a_tag.get("href", "")
            if not link.startswith("http"):
                continue
            # Filter out Google's own navigation/UI links using proper domain parsing.
            # Check for exact domain or subdomain match to avoid false matches like
            # 'evilgoogle.com'.
            link_netloc = urlparse(link).netloc
            is_google_domain = link_netloc == "google.com" or link_netloc.endswith(".google.com")
            if is_google_domain and "url=" not in link:
                continue
            title = a_tag.get_text(strip=True) or link
            if title and link:
                results.append(ReverseImageResult(url=link, title=title, source="google_lens"))
        return list({r.url: r for r in results}.values())  # dedupe by URL


# ---------------------------------------------------------------------------
# High-level façade
# ---------------------------------------------------------------------------

class ReverseImageSearcher:
    """Run an image through multiple reverse-search engines and aggregate results."""

    def __init__(self, delay: float = 2.0) -> None:
        self._tineye = TinEyeSearcher(delay=delay)
        self._bing = BingVisualSearcher(delay=delay)
        self._google_lens = GoogleLensSearcher(delay=delay)

    def search(
        self,
        image_path: str | Path | None = None,
        image_url: str | None = None,
    ) -> list[ReverseImageResult]:
        """Search using either a local file path or a remote URL.

        Both *image_path* and *image_url* may be supplied; all available
        engines are queried and results are combined (deduplicated by URL).
        """
        if image_path is None and image_url is None:
            raise ValueError("Supply at least one of image_path or image_url.")

        all_results: list[ReverseImageResult] = []
        seen_urls: set[str] = set()

        engines = [
            ("tineye", self._tineye),
            ("bing", self._bing),
            ("google_lens", self._google_lens),
        ]

        for name, engine in engines:
            try:
                if image_path:
                    results = engine.search_by_file(image_path)
                else:
                    results = engine.search_by_url(image_url)  # type: ignore[arg-type]
            except Exception as exc:
                logger.warning("Engine %s failed: %s", name, exc)
                results = []

            for r in results:
                if r.url not in seen_urls:
                    seen_urls.add(r.url)
                    all_results.append(r)

        logger.info("Reverse image search returned %d unique results", len(all_results))
        return all_results
