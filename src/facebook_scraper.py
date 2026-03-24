"""Facebook public page / album scraper.

Scrapes **publicly visible** Facebook pages and photo albums without
requiring authentication.  Only content that is accessible to a
non-logged-in user is retrieved.

Facebook's HTML structure changes frequently; this module uses multiple
selector strategies to improve resilience.

⚠️  NOTE: Scraping Facebook may violate their Terms of Service.  Use this
    module only for legitimate research on public pages where you have the
    right to access and process the data.
"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from urllib.parse import quote, urljoin, urlparse

from bs4 import BeautifulSoup

from .utils import dedupe_urls, download_image, fetch_url, make_session, normalize_url

logger = logging.getLogger(__name__)

_FB_DOMAIN = "https://www.facebook.com"
_MOBILE_DOMAIN = "https://m.facebook.com"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_mobile_url(url: str) -> str:
    """Convert a desktop Facebook URL to its mobile equivalent."""
    return url.replace("www.facebook.com", "m.facebook.com")


def _make_fb_session():
    """Return a requests Session with headers that mimic a mobile browser."""
    return make_session(
        headers={
            "User-Agent": (
                "Mozilla/5.0 (iPhone; CPU iPhone OS 16_0 like Mac OS X) "
                "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/16.0 "
                "Mobile/15E148 Safari/604.1"
            ),
            "Accept-Language": "en-US,en;q=0.9",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        }
    )


# ---------------------------------------------------------------------------
# Photo URL extraction from Facebook HTML
# ---------------------------------------------------------------------------

_IMG_PATTERN = re.compile(
    r'"(https://(?:scontent|static|lookaside)[^"]+\.(?:jpg|jpeg|png|webp)[^"]*)"',
    re.IGNORECASE,
)


def _extract_fb_images_from_html(html: str, base_url: str) -> tuple[list[str], list[str]]:
    """Return (image_urls, photo_page_links) extracted from raw Facebook HTML."""
    urls: list[str] = []

    # 1. Standard img tags
    soup = BeautifulSoup(html, "lxml")
    for img in soup.find_all("img", src=True):
        src = img["src"]
        if "scontent" in src or "fbcdn" in src:
            full = normalize_url(base_url, src)
            if full:
                urls.append(full)

    # 2. JSON-embedded image URLs (Facebook inlines many image URLs in JS)
    urls.extend(_IMG_PATTERN.findall(html))

    # 3. <a> links that look like photo pages
    photo_links: list[str] = []
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if "/photo" in href or "/photos" in href:
            full = normalize_url(base_url, href)
            if full:
                photo_links.append(full)

    return dedupe_urls(urls), dedupe_urls(photo_links)


# ---------------------------------------------------------------------------
# FacebookScraper
# ---------------------------------------------------------------------------

class FacebookScraper:
    """Scrape public Facebook pages and photo albums.

    Parameters
    ----------
    delay:
        Seconds to wait between consecutive requests.
    download_dir:
        If supplied, images are downloaded here as they are discovered.
    max_photos:
        Stop after collecting this many image URLs per album/page.
    """

    def __init__(
        self,
        delay: float = 2.0,
        download_dir: str | Path | None = None,
        max_photos: int = 100,
    ) -> None:
        self.delay = delay
        self.download_dir = Path(download_dir) if download_dir else None
        self.max_photos = max_photos
        self._session = _make_fb_session()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_page_photos(self, page_url: str) -> list[str]:
        """Return image URLs from a Facebook page's photo section.

        *page_url* can be a regular or mobile Facebook URL, e.g.
        ``https://www.facebook.com/SandhurstDragonsBendigo``
        """
        mobile_url = _to_mobile_url(page_url)
        photos_url = mobile_url.rstrip("/") + "/photos"
        return self._scrape_album_page(photos_url)

    def get_album_photos(self, album_url: str) -> list[str]:
        """Return image URLs from a specific Facebook album URL."""
        mobile_url = _to_mobile_url(album_url)
        return self._scrape_album_page(mobile_url)

    def search_page(self, query: str) -> list[str]:
        """Return Facebook page URLs matching *query* via Facebook's search."""
        search_url = f"{_MOBILE_DOMAIN}/search/pages/?q={quote(query)}"
        resp = fetch_url(search_url, session=self._session)
        if resp is None:
            return []

        soup = BeautifulSoup(resp.text, "lxml")
        page_urls: list[str] = []
        for a in soup.find_all("a", href=True):
            href = a["href"]
            if href.startswith("/") and not any(
                skip in href
                for skip in ("/search", "/login", "/help", "/settings", "/ads")
            ):
                full = urljoin(_MOBILE_DOMAIN, href)
                if full not in page_urls:
                    page_urls.append(full)
        return page_urls

    def download_page_photos(self, page_url: str) -> list[Path]:
        """Download photos from a Facebook page into *download_dir*."""
        if self.download_dir is None:
            raise ValueError("download_dir must be set to download images.")
        image_urls = self.get_page_photos(page_url)
        return self._download_images(image_urls)

    def download_album_photos(self, album_url: str) -> list[Path]:
        """Download photos from a Facebook album into *download_dir*."""
        if self.download_dir is None:
            raise ValueError("download_dir must be set to download images.")
        image_urls = self.get_album_photos(album_url)
        return self._download_images(image_urls)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _scrape_album_page(self, url: str) -> list[str]:
        """Scrape an album/photos page and return collected image URLs."""
        all_image_urls: list[str] = []
        seen: set[str] = set()

        resp = fetch_url(url, session=self._session)
        if resp is None:
            logger.warning("Could not fetch Facebook page: %s", url)
            return []

        image_urls, photo_links = _extract_fb_images_from_html(resp.text, url)

        for img_url in image_urls:
            if img_url not in seen:
                seen.add(img_url)
                all_image_urls.append(img_url)
                if len(all_image_urls) >= self.max_photos:
                    return all_image_urls

        time.sleep(self.delay)

        # Visit individual photo pages to get full-size images
        for photo_link in photo_links[:20]:  # limit to 20 photo detail pages
            if len(all_image_urls) >= self.max_photos:
                break
            resp2 = fetch_url(photo_link, session=self._session)
            if resp2 is None:
                continue
            sub_images, _ = _extract_fb_images_from_html(resp2.text, photo_link)
            for img_url in sub_images:
                if img_url not in seen:
                    seen.add(img_url)
                    all_image_urls.append(img_url)
            time.sleep(self.delay)

        return all_image_urls

    def _download_images(self, image_urls: list[str]) -> list[Path]:
        paths: list[Path] = []
        for url in image_urls:
            path = download_image(url, self.download_dir, session=self._session)  # type: ignore[arg-type]
            if path:
                paths.append(path)
        return paths
