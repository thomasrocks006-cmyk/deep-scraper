"""Deep website scraper.

Crawls a seed URL up to a configurable depth, collecting:
  * all image URLs found on each page
  * all links for further crawling (optional)

The crawler respects ``robots.txt`` (via urllib.robotparser) and avoids
re-visiting the same URL twice.  It stays within the same domain by default.
"""

from __future__ import annotations

import logging
import time
import urllib.robotparser
from collections import deque
from pathlib import Path
from typing import Iterator
from urllib.parse import urlparse

from bs4 import BeautifulSoup

from .utils import (
    dedupe_urls,
    download_image,
    fetch_url,
    is_image_url,
    make_session,
    normalize_url,
    same_domain,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# robots.txt helper
# ---------------------------------------------------------------------------

class RobotsChecker:
    """Cache parsed robots.txt files to avoid repeated fetches."""

    def __init__(self) -> None:
        self._parsers: dict[str, urllib.robotparser.RobotFileParser | None] = {}

    def is_allowed(self, url: str, user_agent: str = "*") -> bool:
        """Return True if *user_agent* may fetch *url*.

        When robots.txt cannot be retrieved (network error, 404, etc.) access
        is permitted by default so that transient failures do not block the
        entire crawl.
        """
        domain = urlparse(url).netloc
        if domain not in self._parsers:
            robots_url = f"{urlparse(url).scheme}://{domain}/robots.txt"
            rp = urllib.robotparser.RobotFileParser()
            rp.set_url(robots_url)
            try:
                rp.read()
                self._parsers[domain] = rp
            except Exception:
                # Cannot fetch robots.txt – cache None to avoid repeated attempts
                # and allow access for this domain.
                self._parsers[domain] = None

        parser = self._parsers[domain]
        if parser is None:
            return True  # robots.txt unavailable → allow
        return parser.can_fetch(user_agent, url)


# ---------------------------------------------------------------------------
# Main scraper
# ---------------------------------------------------------------------------

class WebScraper:
    """Breadth-first website crawler that collects image URLs.

    Parameters
    ----------
    max_depth:
        How many link-hops to follow from the seed URL.  0 means only the
        seed page itself is scraped.
    max_pages:
        Hard cap on the number of pages visited across all depths.
    stay_on_domain:
        When True (default), only URLs sharing the seed's domain are crawled.
    delay:
        Minimum seconds between HTTP requests (polite crawling).
    respect_robots:
        Whether to honour robots.txt exclusions.
    download_dir:
        If provided, images are downloaded here.  Otherwise only URLs are
        returned.
    """

    def __init__(
        self,
        max_depth: int = 2,
        max_pages: int = 50,
        stay_on_domain: bool = True,
        delay: float = 1.0,
        respect_robots: bool = True,
        download_dir: str | Path | None = None,
    ) -> None:
        self.max_depth = max_depth
        self.max_pages = max_pages
        self.stay_on_domain = stay_on_domain
        self.delay = delay
        self.respect_robots = respect_robots
        self.download_dir = Path(download_dir) if download_dir else None

        self._session = make_session()
        self._robots = RobotsChecker()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def scrape(self, seed_url: str) -> dict[str, list[str]]:
        """Crawl from *seed_url* and return a mapping of page URL → image URLs.

        Example return value::

            {
                "https://example.com/team": [
                    "https://example.com/images/player1.jpg",
                    ...
                ],
                ...
            }
        """
        results: dict[str, list[str]] = {}
        visited: set[str] = set()
        # queue items: (url, depth)
        queue: deque[tuple[str, int]] = deque([(seed_url, 0)])

        while queue and len(visited) < self.max_pages:
            url, depth = queue.popleft()

            if url in visited:
                continue
            if self.respect_robots and not self._robots.is_allowed(url):
                logger.debug("robots.txt disallows %s", url)
                continue
            if self.stay_on_domain and not same_domain(seed_url, url):
                continue

            visited.add(url)
            page_images, outlinks = self._scrape_page(url)
            results[url] = page_images

            if depth < self.max_depth:
                for link in outlinks:
                    if link not in visited:
                        queue.append((link, depth + 1))

            time.sleep(self.delay)

        return results

    def scrape_images_from_page(self, url: str) -> list[str]:
        """Return all image URLs found on a single page (no crawling)."""
        img_urls, _ = self._scrape_page(url)
        return img_urls

    def download_images_from_page(self, url: str) -> list[Path]:
        """Download all images from *url* to *download_dir*."""
        if self.download_dir is None:
            raise ValueError("download_dir must be set to download images.")
        img_urls = self.scrape_images_from_page(url)
        paths: list[Path] = []
        for img_url in img_urls:
            path = download_image(img_url, self.download_dir, session=self._session)
            if path:
                paths.append(path)
        return paths

    def iter_album_images(self, album_url: str) -> Iterator[str]:
        """Yield individual image URLs from a photo-album page.

        Handles both direct <img> tags and linked full-size image pages.
        """
        img_urls, links = self._scrape_page(album_url)
        yield from img_urls

        # Follow links that look like individual photo pages
        for link in links:
            if self._looks_like_photo_page(link):
                photo_imgs, _ = self._scrape_page(link)
                # Prefer the largest image on the photo page
                if photo_imgs:
                    yield photo_imgs[0]
                time.sleep(self.delay)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _scrape_page(self, url: str) -> tuple[list[str], list[str]]:
        """Return (image_urls, outbound_links) for *url*."""
        resp = fetch_url(url, session=self._session)
        if resp is None:
            return [], []

        content_type = resp.headers.get("Content-Type", "")
        if "text/html" not in content_type and "xml" not in content_type:
            # If the URL itself is an image, return it directly
            if is_image_url(url):
                return [url], []
            return [], []

        soup = BeautifulSoup(resp.text, "lxml")
        base_url = str(resp.url)

        image_urls = self._extract_images(soup, base_url)
        outlinks = self._extract_links(soup, base_url)

        return image_urls, outlinks

    def _extract_images(self, soup: BeautifulSoup, base_url: str) -> list[str]:
        """Collect all image URLs from a parsed page."""
        urls: list[str] = []

        # Standard <img> tags
        for img in soup.find_all("img"):
            for attr in ("src", "data-src", "data-lazy-src", "data-original"):
                src = img.get(attr)
                if src:
                    full = normalize_url(base_url, src)
                    if full:
                        urls.append(full)
                    break

        # <a> tags that link directly to image files
        for a in soup.find_all("a", href=True):
            href = a["href"]
            full = normalize_url(base_url, href)
            if full and is_image_url(full):
                urls.append(full)

        # Background images in style attributes
        for tag in soup.find_all(style=True):
            style = tag.get("style", "")
            import re
            for match in re.findall(r"url\(['\"]?([^'\")\s]+)['\"]?\)", style):
                full = normalize_url(base_url, match)
                if full:
                    urls.append(full)

        return dedupe_urls(urls)

    def _extract_links(self, soup: BeautifulSoup, base_url: str) -> list[str]:
        """Collect all outbound page links (non-image hrefs)."""
        links: list[str] = []
        for a in soup.find_all("a", href=True):
            href = a["href"]
            full = normalize_url(base_url, href)
            if full and not is_image_url(full):
                links.append(full)
        return dedupe_urls(links)

    @staticmethod
    def _looks_like_photo_page(url: str) -> bool:
        """Heuristic: does *url* look like an individual photo page?"""
        keywords = ("photo", "image", "img", "picture", "pic", "gallery", "album")
        url_lower = url.lower()
        return any(kw in url_lower for kw in keywords)
