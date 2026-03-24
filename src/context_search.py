"""Context-based web search module.

Given textual clues about a person (team name, jersey number, location, etc.),
build targeted search queries and return ranked candidate URLs that are likely
to contain photos or information about that person.
"""

from __future__ import annotations

import logging
import re
import time
from typing import NamedTuple
from urllib.parse import quote_plus, urljoin, urlparse

from bs4 import BeautifulSoup

from .utils import fetch_url, make_session

logger = logging.getLogger(__name__)


class SearchResult(NamedTuple):
    """A single result returned from a web search."""

    url: str
    title: str
    snippet: str
    score: float  # 0.0–1.0, higher = more relevant


# ---------------------------------------------------------------------------
# Query builders
# ---------------------------------------------------------------------------

def build_queries(
    team: str | None = None,
    jersey_number: int | str | None = None,
    location: str | None = None,
    sport: str | None = None,
    extra_terms: list[str] | None = None,
) -> list[str]:
    """Return a list of search query strings from context clues.

    The most specific query (all fields) is first; broader queries follow so
    callers can iterate from specific to general.
    """
    parts: list[str] = []
    if team:
        parts.append(team)
    if jersey_number is not None:
        parts.append(f"#{jersey_number}")
    if sport:
        parts.append(sport)
    if location:
        parts.append(location)
    if extra_terms:
        parts.extend(extra_terms)

    queries: list[str] = []

    # Most-specific first
    if parts:
        queries.append(" ".join(parts))

    # Without jersey number
    if jersey_number is not None and len(parts) > 1:
        reduced = [p for p in parts if p != f"#{jersey_number}"]
        queries.append(" ".join(reduced))

    # Team + location only
    if team and location:
        queries.append(f"{team} {location} players")

    # Team + photos
    if team:
        queries.append(f"{team} players photos")
        queries.append(f"{team} team album")

    return list(dict.fromkeys(queries))  # dedupe while preserving order


# ---------------------------------------------------------------------------
# Bing scraper (no API key required)
# ---------------------------------------------------------------------------

class BingSearchScraper:
    """Scrapes Bing web search results for candidate URLs."""

    SEARCH_URL = "https://www.bing.com/search?q={query}&count=20"

    def __init__(self, delay: float = 1.5) -> None:
        self._session = make_session()
        self._delay = delay

    def search(self, query: str, max_results: int = 20) -> list[SearchResult]:
        """Return up to *max_results* SearchResult objects for *query*."""
        url = self.SEARCH_URL.format(query=quote_plus(query))
        resp = fetch_url(url, session=self._session)
        if resp is None:
            logger.warning("Bing search failed for query: %s", query)
            return []

        time.sleep(self._delay)
        return self._parse_results(resp.text, query, max_results)

    def _parse_results(self, html: str, query: str, max_results: int) -> list[SearchResult]:
        soup = BeautifulSoup(html, "lxml")
        results: list[SearchResult] = []

        for item in soup.select("li.b_algo"):
            a_tag = item.select_one("h2 a")
            if not a_tag:
                continue
            title = a_tag.get_text(strip=True)
            link = a_tag.get("href", "")
            if not link.startswith("http"):
                continue

            snippet_tag = item.select_one("p, .b_caption p")
            snippet = snippet_tag.get_text(strip=True) if snippet_tag else ""

            score = _relevance_score(title + " " + snippet, query)
            results.append(SearchResult(url=link, title=title, snippet=snippet, score=score))

            if len(results) >= max_results:
                break

        return results


# ---------------------------------------------------------------------------
# Google scraper (no API key required, uses public HTML endpoint)
# ---------------------------------------------------------------------------

class GoogleSearchScraper:
    """Scrapes Google web search results for candidate URLs.

    Note: Google frequently changes its HTML structure and may block scrapers.
    Bing is used as the primary backend; this is the fallback.
    """

    SEARCH_URL = "https://www.google.com/search?q={query}&num=20"

    def __init__(self, delay: float = 2.0) -> None:
        self._session = make_session(
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/122.0.0.0 Safari/537.36"
                ),
                "Accept-Language": "en-US,en;q=0.9",
            }
        )
        self._delay = delay

    def search(self, query: str, max_results: int = 20) -> list[SearchResult]:
        url = self.SEARCH_URL.format(query=quote_plus(query))
        resp = fetch_url(url, session=self._session)
        if resp is None:
            logger.warning("Google search failed for query: %s", query)
            return []

        time.sleep(self._delay)
        return self._parse_results(resp.text, query, max_results)

    def _parse_results(self, html: str, query: str, max_results: int) -> list[SearchResult]:
        soup = BeautifulSoup(html, "lxml")
        results: list[SearchResult] = []

        # Google wraps results in <div class="g"> or similar containers
        for item in soup.select("div.g, div[data-sokoban-container]"):
            a_tag = item.select_one("a[href]")
            if not a_tag:
                continue
            link = a_tag.get("href", "")
            if not link.startswith("http"):
                continue

            title_tag = item.select_one("h3")
            title = title_tag.get_text(strip=True) if title_tag else link

            snippet_tag = item.select_one("div[data-sncf], span[class*='st']")
            snippet = snippet_tag.get_text(strip=True) if snippet_tag else ""

            score = _relevance_score(title + " " + snippet, query)
            results.append(SearchResult(url=link, title=title, snippet=snippet, score=score))

            if len(results) >= max_results:
                break

        return results


# ---------------------------------------------------------------------------
# Convenience façade
# ---------------------------------------------------------------------------

class ContextSearcher:
    """High-level helper: build queries from context and return ranked URLs."""

    def __init__(self, delay: float = 1.5) -> None:
        self._bing = BingSearchScraper(delay=delay)
        self._google = GoogleSearchScraper(delay=delay)

    def find_candidate_urls(
        self,
        team: str | None = None,
        jersey_number: int | str | None = None,
        location: str | None = None,
        sport: str | None = None,
        extra_terms: list[str] | None = None,
        max_results_per_query: int = 20,
    ) -> list[SearchResult]:
        """Run context queries and return deduplicated, ranked results."""
        queries = build_queries(
            team=team,
            jersey_number=jersey_number,
            location=location,
            sport=sport,
            extra_terms=extra_terms,
        )
        logger.info("Context searcher built %d queries", len(queries))

        seen_urls: set[str] = set()
        all_results: list[SearchResult] = []

        for query in queries:
            logger.debug("Searching: %s", query)
            results = self._bing.search(query, max_results=max_results_per_query)
            if not results:
                # Fallback to Google
                results = self._google.search(query, max_results=max_results_per_query)

            for r in results:
                if r.url not in seen_urls:
                    seen_urls.add(r.url)
                    all_results.append(r)

        # Sort by relevance score descending
        all_results.sort(key=lambda r: r.score, reverse=True)
        return all_results


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _relevance_score(text: str, query: str) -> float:
    """Simple keyword-overlap relevance score between 0 and 1."""
    query_words = set(re.findall(r"\w+", query.lower()))
    text_words = set(re.findall(r"\w+", text.lower()))
    if not query_words:
        return 0.0
    overlap = query_words & text_words
    return len(overlap) / len(query_words)
