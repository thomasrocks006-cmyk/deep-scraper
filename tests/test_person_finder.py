"""Tests for src/person_finder.py"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.person_finder import (
    CandidateMatch,
    PersonFinder,
    PersonFinderConfig,
    PersonFinderReport,
)


# ---------------------------------------------------------------------------
# PersonFinderConfig validation
# ---------------------------------------------------------------------------

def test_config_requires_at_least_one_input() -> None:
    with pytest.raises(ValueError, match="Provide at least"):
        PersonFinderConfig()


def test_config_valid_with_team_only() -> None:
    cfg = PersonFinderConfig(team="Sandhurst Dragons")
    assert cfg.team == "Sandhurst Dragons"


def test_config_valid_with_reference_image_only(tmp_path) -> None:
    photo = tmp_path / "photo.jpg"
    photo.write_bytes(b"fake image data")
    cfg = PersonFinderConfig(reference_image=str(photo))
    assert cfg.reference_image == photo


def test_config_output_dir_is_path() -> None:
    cfg = PersonFinderConfig(team="Test Team", output_dir="my_output")
    assert isinstance(cfg.output_dir, Path)
    assert str(cfg.output_dir) == "my_output"


def test_config_reference_image_is_path_when_provided(tmp_path) -> None:
    photo = tmp_path / "photo.jpg"
    photo.write_bytes(b"data")
    cfg = PersonFinderConfig(reference_image=str(photo))
    assert isinstance(cfg.reference_image, Path)


def test_config_valid_with_all_fields(tmp_path) -> None:
    photo = tmp_path / "photo.jpg"
    photo.write_bytes(b"data")
    cfg = PersonFinderConfig(
        team="Sandhurst Dragons",
        jersey_number=26,
        location="Bendigo",
        sport="football",
        extra_terms=["midfielder"],
        reference_image=str(photo),
        output_dir=str(tmp_path / "output"),
    )
    assert cfg.jersey_number == 26


# ---------------------------------------------------------------------------
# CandidateMatch
# ---------------------------------------------------------------------------

def test_candidate_match_score_is_face_similarity() -> None:
    cm = CandidateMatch(source_url="https://example.com", face_similarity=0.75)
    assert cm.score == pytest.approx(0.75)


# ---------------------------------------------------------------------------
# PersonFinderReport.summary
# ---------------------------------------------------------------------------

def test_report_summary_contains_header() -> None:
    cfg = PersonFinderConfig(team="Test Team")
    report = PersonFinderReport(config=cfg)
    summary = report.summary()
    assert "DEEP-SCRAPER REPORT" in summary
    assert "Test Team" in summary


def test_report_summary_shows_counts() -> None:
    from src.context_search import SearchResult

    cfg = PersonFinderConfig(team="Dragons", jersey_number=7)
    report = PersonFinderReport(config=cfg)
    report.context_results = [
        SearchResult(url="https://a.com", title="A", snippet="", score=0.9),
        SearchResult(url="https://b.com", title="B", snippet="", score=0.8),
    ]
    summary = report.summary()
    assert "2" in summary  # at least the count of 2 appears


def test_report_summary_with_no_matches() -> None:
    cfg = PersonFinderConfig(team="Unknown Team")
    report = PersonFinderReport(config=cfg)
    summary = report.summary()
    assert "0" in summary


# ---------------------------------------------------------------------------
# PersonFinder.run (all external calls mocked)
# ---------------------------------------------------------------------------

def _make_minimal_config(tmp_path: Path) -> PersonFinderConfig:
    return PersonFinderConfig(
        team="Sandhurst Dragons",
        jersey_number=26,
        location="Bendigo",
        output_dir=str(tmp_path / "output"),
        enable_reverse_image_search=False,
        enable_facebook_scraping=False,
        enable_web_crawling=False,
        enable_face_matching=False,
    )


def test_person_finder_run_creates_output_dir(tmp_path) -> None:
    cfg = _make_minimal_config(tmp_path)

    with patch("src.person_finder.ContextSearcher") as mock_cs:
        mock_cs.return_value.find_candidate_urls.return_value = []
        finder = PersonFinder(cfg)
        report = finder.run()

    assert cfg.output_dir.exists()


def test_person_finder_run_returns_report(tmp_path) -> None:
    cfg = _make_minimal_config(tmp_path)

    with patch("src.person_finder.ContextSearcher") as mock_cs:
        mock_cs.return_value.find_candidate_urls.return_value = []
        finder = PersonFinder(cfg)
        report = finder.run()

    assert isinstance(report, PersonFinderReport)
    assert report.config is cfg


def test_person_finder_context_results_stored(tmp_path) -> None:
    from src.context_search import SearchResult

    cfg = _make_minimal_config(tmp_path)
    fake_results = [
        SearchResult(url="https://example.com/1", title="T1", snippet="", score=0.9),
        SearchResult(url="https://example.com/2", title="T2", snippet="", score=0.7),
    ]

    with patch("src.person_finder.ContextSearcher") as mock_cs:
        mock_cs.return_value.find_candidate_urls.return_value = fake_results
        finder = PersonFinder(cfg)
        report = finder.run()

    assert len(report.context_results) == 2
    assert report.context_results[0].url == "https://example.com/1"


def test_person_finder_skips_context_when_no_context_fields(tmp_path) -> None:
    """When only a photo is provided, context search should be skipped."""
    photo = tmp_path / "photo.jpg"
    photo.write_bytes(b"data")
    cfg = PersonFinderConfig(
        reference_image=str(photo),
        output_dir=str(tmp_path / "output"),
        enable_reverse_image_search=False,
        enable_facebook_scraping=False,
        enable_web_crawling=False,
        enable_face_matching=False,
    )

    with patch("src.person_finder.ContextSearcher") as mock_cs:
        finder = PersonFinder(cfg)
        report = finder.run()

    # ContextSearcher should not have been invoked
    mock_cs.return_value.find_candidate_urls.assert_not_called()


def test_person_finder_run_with_reverse_image(tmp_path) -> None:
    from src.image_search import ReverseImageResult

    photo = tmp_path / "photo.jpg"
    photo.write_bytes(b"data")
    cfg = PersonFinderConfig(
        reference_image=str(photo),
        output_dir=str(tmp_path / "output"),
        enable_reverse_image_search=True,
        enable_facebook_scraping=False,
        enable_web_crawling=False,
        enable_face_matching=False,
    )
    fake_rev = [
        ReverseImageResult(url="https://tineye.com/result1", title="R1", source="tineye"),
    ]

    with patch("src.person_finder.ReverseImageSearcher") as mock_ris:
        mock_ris.return_value.search.return_value = fake_rev
        finder = PersonFinder(cfg)
        report = finder.run()

    assert len(report.reverse_image_results) == 1
    assert report.reverse_image_results[0].source == "tineye"
