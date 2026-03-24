"""Tests for src/context_search.py"""

from __future__ import annotations

import pytest

from src.context_search import (
    ContextSearcher,
    GoogleSearchScraper,
    SearchResult,
    _relevance_score,
    build_queries,
)


# ---------------------------------------------------------------------------
# build_queries
# ---------------------------------------------------------------------------

def test_build_queries_all_fields() -> None:
    queries = build_queries(
        team="Sandhurst Dragons",
        jersey_number=26,
        location="Bendigo",
        sport="football",
    )
    assert len(queries) >= 1
    # Most-specific query should come first and include all tokens
    first = queries[0]
    assert "Sandhurst Dragons" in first
    assert "#26" in first
    assert "Bendigo" in first
    assert "football" in first


def test_build_queries_team_only() -> None:
    queries = build_queries(team="Sandhurst Dragons")
    assert any("Sandhurst Dragons" in q for q in queries)
    # Should generate at least a photo and album query
    assert any("photo" in q.lower() or "album" in q.lower() for q in queries)


def test_build_queries_no_args_returns_empty() -> None:
    queries = build_queries()
    assert queries == []


def test_build_queries_dedupes() -> None:
    queries = build_queries(team="X", jersey_number=1, location="Y", sport="Z")
    assert len(queries) == len(set(queries))


def test_build_queries_without_jersey_when_jersey_absent() -> None:
    # Without jersey, we should not generate a "reduced" query removing jersey
    queries = build_queries(team="Dragons", location="Bendigo")
    # All queries should contain "Dragons"
    assert all("Dragons" in q for q in queries if "players" not in q and "album" not in q)


def test_build_queries_extra_terms() -> None:
    queries = build_queries(team="Dragons", extra_terms=["wingman", "2024"])
    assert any("wingman" in q and "2024" in q for q in queries[:1])


# ---------------------------------------------------------------------------
# _relevance_score
# ---------------------------------------------------------------------------

def test_relevance_score_perfect_match() -> None:
    score = _relevance_score("Sandhurst Dragons Bendigo football", "Sandhurst Dragons Bendigo")
    assert score == 1.0


def test_relevance_score_no_match() -> None:
    score = _relevance_score("completely unrelated content here", "Sandhurst Dragons Bendigo")
    assert score == 0.0


def test_relevance_score_partial_match() -> None:
    score = _relevance_score("Sandhurst club in Bendigo area", "Sandhurst Dragons Bendigo")
    assert 0.0 < score < 1.0


def test_relevance_score_empty_query() -> None:
    score = _relevance_score("any text", "")
    assert score == 0.0


# ---------------------------------------------------------------------------
# SearchResult namedtuple
# ---------------------------------------------------------------------------

def test_search_result_is_namedtuple() -> None:
    r = SearchResult(url="https://example.com", title="Title", snippet="Snippet", score=0.8)
    assert r.url == "https://example.com"
    assert r.score == 0.8


# ---------------------------------------------------------------------------
# BingSearchScraper / GoogleSearchScraper (unit, mocked HTTP)
# ---------------------------------------------------------------------------

def test_bing_search_scraper_no_crash_on_empty_html(monkeypatch) -> None:
    from src.context_search import BingSearchScraper
    from unittest.mock import MagicMock

    scraper = BingSearchScraper()
    mock_resp = MagicMock()
    mock_resp.text = "<html><body>No results</body></html>"
    mock_resp.raise_for_status = lambda: None

    monkeypatch.setattr("src.context_search.fetch_url", lambda *a, **kw: mock_resp)
    results = scraper.search("Sandhurst Dragons #26 Bendigo")
    assert results == []


def test_google_search_scraper_no_crash_on_empty_html(monkeypatch) -> None:
    from src.context_search import GoogleSearchScraper
    from unittest.mock import MagicMock

    scraper = GoogleSearchScraper()
    mock_resp = MagicMock()
    mock_resp.text = "<html><body>No results</body></html>"
    mock_resp.raise_for_status = lambda: None

    monkeypatch.setattr("src.context_search.fetch_url", lambda *a, **kw: mock_resp)
    results = scraper.search("Sandhurst Dragons #26 Bendigo")
    assert results == []


def test_bing_search_returns_none_response(monkeypatch) -> None:
    from src.context_search import BingSearchScraper

    scraper = BingSearchScraper()
    monkeypatch.setattr("src.context_search.fetch_url", lambda *a, **kw: None)
    results = scraper.search("test")
    assert results == []


def test_google_search_returns_none_response(monkeypatch) -> None:
    from src.context_search import GoogleSearchScraper

    scraper = GoogleSearchScraper()
    monkeypatch.setattr("src.context_search.fetch_url", lambda *a, **kw: None)
    results = scraper.search("test")
    assert results == []


def test_bing_search_parses_real_html(monkeypatch) -> None:
    from src.context_search import BingSearchScraper
    from unittest.mock import MagicMock

    html = """
    <html><body>
    <ol id="b_results">
      <li class="b_algo">
        <h2><a href="https://sandhurstdragons.com.au/players">Sandhurst Dragons Players</a></h2>
        <p>Full list of players for Sandhurst Dragons Bendigo football club.</p>
      </li>
      <li class="b_algo">
        <h2><a href="https://facebook.com/SandhurstDragons">Sandhurst Dragons Facebook</a></h2>
        <p>Official Facebook page for Sandhurst Dragons.</p>
      </li>
    </ol>
    </body></html>
    """
    scraper = BingSearchScraper()
    mock_resp = MagicMock()
    mock_resp.text = html
    mock_resp.raise_for_status = lambda: None
    monkeypatch.setattr("src.context_search.fetch_url", lambda *a, **kw: mock_resp)

    results = scraper.search("Sandhurst Dragons Bendigo football")
    assert len(results) == 2
    assert results[0].url == "https://sandhurstdragons.com.au/players"
    assert "Sandhurst" in results[0].title
    assert results[0].score > 0
