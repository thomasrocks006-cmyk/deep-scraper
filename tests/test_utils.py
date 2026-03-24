"""Tests for src/utils.py"""

from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.utils import (
    _guess_image_ext,
    _url_to_filename,
    clean_text,
    dedupe_urls,
    is_image_url,
    normalize_url,
    same_domain,
)


# ---------------------------------------------------------------------------
# is_image_url
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("url,expected", [
    ("https://example.com/photo.jpg", True),
    ("https://example.com/photo.JPEG", True),
    ("https://example.com/image.png", True),
    ("https://example.com/anim.gif", True),
    ("https://example.com/photo.webp", True),
    ("https://example.com/page.html", False),
    ("https://example.com/path/", False),
    ("https://example.com/", False),
])
def test_is_image_url(url: str, expected: bool) -> None:
    assert is_image_url(url) == expected


# ---------------------------------------------------------------------------
# normalize_url
# ---------------------------------------------------------------------------

def test_normalize_url_relative() -> None:
    result = normalize_url("https://example.com/team/", "../photo.jpg")
    assert result == "https://example.com/photo.jpg"


def test_normalize_url_absolute() -> None:
    result = normalize_url("https://example.com/", "https://other.com/img.png")
    assert result == "https://other.com/img.png"


def test_normalize_url_non_http() -> None:
    result = normalize_url("https://example.com/", "javascript:void(0)")
    assert result is None


def test_normalize_url_protocol_relative() -> None:
    result = normalize_url("https://example.com/", "//cdn.example.com/img.jpg")
    assert result == "https://cdn.example.com/img.jpg"


# ---------------------------------------------------------------------------
# same_domain
# ---------------------------------------------------------------------------

def test_same_domain_true() -> None:
    assert same_domain("https://example.com/a", "https://example.com/b") is True


def test_same_domain_false() -> None:
    assert same_domain("https://example.com/a", "https://other.com/b") is False


# ---------------------------------------------------------------------------
# dedupe_urls
# ---------------------------------------------------------------------------

def test_dedupe_urls_preserves_order() -> None:
    urls = ["https://a.com", "https://b.com", "https://a.com", "https://c.com"]
    result = dedupe_urls(urls)
    assert result == ["https://a.com", "https://b.com", "https://c.com"]


def test_dedupe_urls_empty() -> None:
    assert dedupe_urls([]) == []


# ---------------------------------------------------------------------------
# _guess_image_ext
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("url,ct,expected", [
    ("photo.jpg", "image/jpeg", ".jpg"),
    ("photo.png", "image/png", ".png"),
    ("photo", "image/gif", ".gif"),
    ("photo", "image/webp", ".webp"),
    ("photo.png", "text/html", ".png"),  # falls back to URL extension
    ("photo", "text/html", ".jpg"),      # fallback default
])
def test_guess_image_ext(url: str, ct: str, expected: str) -> None:
    assert _guess_image_ext(url, ct) == expected


# ---------------------------------------------------------------------------
# _url_to_filename
# ---------------------------------------------------------------------------

def test_url_to_filename_length() -> None:
    name = _url_to_filename("https://example.com/photo.jpg")
    assert len(name) == 16


def test_url_to_filename_consistent() -> None:
    url = "https://example.com/photo.jpg"
    assert _url_to_filename(url) == _url_to_filename(url)


def test_url_to_filename_different_for_different_urls() -> None:
    assert _url_to_filename("https://a.com/1.jpg") != _url_to_filename("https://a.com/2.jpg")


# ---------------------------------------------------------------------------
# clean_text
# ---------------------------------------------------------------------------

def test_clean_text_strips_whitespace() -> None:
    assert clean_text("  hello   world  ") == "hello world"


def test_clean_text_collapses_newlines() -> None:
    assert clean_text("hello\n\nworld") == "hello world"


def test_clean_text_empty() -> None:
    assert clean_text("") == ""
