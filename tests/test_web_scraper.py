"""Tests for src/web_scraper.py"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.web_scraper import RobotsChecker, WebScraper


# ---------------------------------------------------------------------------
# RobotsChecker
# ---------------------------------------------------------------------------

def test_robots_checker_allows_when_no_robots_txt(monkeypatch) -> None:
    """If robots.txt fetch raises an exception, access should be allowed."""
    import urllib.robotparser

    def _failing_read(self):
        raise OSError("connection refused")

    monkeypatch.setattr(urllib.robotparser.RobotFileParser, "read", _failing_read)

    checker = RobotsChecker()
    # When robots.txt cannot be read, the checker must allow access
    assert checker.is_allowed("https://unreachable.example.com/page") is True
    # Subsequent calls to the same domain use the cached result (None)
    assert checker.is_allowed("https://unreachable.example.com/other") is True


# ---------------------------------------------------------------------------
# WebScraper._extract_images
# ---------------------------------------------------------------------------

def _make_scraper(**kwargs) -> WebScraper:
    return WebScraper(**kwargs)


def test_extract_images_finds_img_src() -> None:
    from bs4 import BeautifulSoup

    html = """
    <html><body>
      <img src="/images/photo1.jpg">
      <img src="https://cdn.example.com/photo2.png">
      <img data-src="https://cdn.example.com/lazy.webp">
    </body></html>
    """
    scraper = _make_scraper()
    soup = BeautifulSoup(html, "lxml")
    imgs = scraper._extract_images(soup, "https://example.com/team/")
    assert "https://example.com/images/photo1.jpg" in imgs
    assert "https://cdn.example.com/photo2.png" in imgs
    assert "https://cdn.example.com/lazy.webp" in imgs


def test_extract_images_finds_linked_images() -> None:
    from bs4 import BeautifulSoup

    html = """
    <html><body>
      <a href="/gallery/full.jpg">view</a>
    </body></html>
    """
    scraper = _make_scraper()
    soup = BeautifulSoup(html, "lxml")
    imgs = scraper._extract_images(soup, "https://example.com/")
    assert "https://example.com/gallery/full.jpg" in imgs


def test_extract_images_skips_non_images() -> None:
    from bs4 import BeautifulSoup

    html = """<html><body><a href="/page.html">link</a></body></html>"""
    scraper = _make_scraper()
    soup = BeautifulSoup(html, "lxml")
    imgs = scraper._extract_images(soup, "https://example.com/")
    assert imgs == []


def test_extract_images_dedupes() -> None:
    from bs4 import BeautifulSoup

    html = """
    <html><body>
      <img src="/photo.jpg">
      <img src="/photo.jpg">
      <a href="/photo.jpg">view</a>
    </body></html>
    """
    scraper = _make_scraper()
    soup = BeautifulSoup(html, "lxml")
    imgs = scraper._extract_images(soup, "https://example.com/")
    assert imgs.count("https://example.com/photo.jpg") == 1


# ---------------------------------------------------------------------------
# WebScraper._extract_links
# ---------------------------------------------------------------------------

def test_extract_links_returns_page_links() -> None:
    from bs4 import BeautifulSoup

    html = """
    <html><body>
      <a href="/team">team</a>
      <a href="/players">players</a>
      <a href="/photo.jpg">photo</a>
    </body></html>
    """
    scraper = _make_scraper()
    soup = BeautifulSoup(html, "lxml")
    links = scraper._extract_links(soup, "https://example.com/")
    # /team and /players should be included, /photo.jpg should be excluded
    assert "https://example.com/team" in links
    assert "https://example.com/players" in links
    assert "https://example.com/photo.jpg" not in links


# ---------------------------------------------------------------------------
# WebScraper._looks_like_photo_page
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("url,expected", [
    ("https://example.com/photo/123", True),
    ("https://example.com/gallery/456", True),
    ("https://example.com/album/team", True),
    ("https://example.com/picture/2024", True),
    ("https://example.com/about", False),
    ("https://example.com/contact", False),
])
def test_looks_like_photo_page(url: str, expected: bool) -> None:
    assert WebScraper._looks_like_photo_page(url) == expected


# ---------------------------------------------------------------------------
# WebScraper.scrape (mocked HTTP)
# ---------------------------------------------------------------------------

def test_scrape_single_page_no_crawl(monkeypatch) -> None:
    """With max_depth=0, only the seed page should be scraped."""
    html = """
    <html><body>
      <img src="/img/a.jpg">
      <a href="/other-page">link</a>
    </body></html>
    """
    seed = "https://example.com/"
    other = seed + "other-page"

    mock_resp = MagicMock()
    mock_resp.text = html
    mock_resp.url = seed
    mock_resp.headers = {"Content-Type": "text/html"}

    monkeypatch.setattr("src.web_scraper.fetch_url", lambda *a, **kw: mock_resp)

    scraper = WebScraper(max_depth=0, max_pages=5, respect_robots=False)
    results = scraper.scrape(seed)

    assert seed in results
    # With depth=0, /other-page should NOT be crawled
    assert other not in results


def test_scrape_returns_empty_on_fetch_failure(monkeypatch) -> None:
    monkeypatch.setattr("src.web_scraper.fetch_url", lambda *a, **kw: None)
    scraper = WebScraper(respect_robots=False)
    results = scraper.scrape("https://example.com/")
    assert results == {"https://example.com/": []}


def test_scrape_images_from_page_no_images(monkeypatch) -> None:
    mock_resp = MagicMock()
    mock_resp.text = "<html><body><p>No images here</p></body></html>"
    mock_resp.url = "https://example.com/"
    mock_resp.headers = {"Content-Type": "text/html"}
    monkeypatch.setattr("src.web_scraper.fetch_url", lambda *a, **kw: mock_resp)

    scraper = WebScraper(respect_robots=False)
    images = scraper.scrape_images_from_page("https://example.com/")
    assert images == []


def test_download_images_requires_download_dir() -> None:
    scraper = WebScraper(download_dir=None)
    with pytest.raises(ValueError, match="download_dir"):
        scraper.download_images_from_page("https://example.com/")
