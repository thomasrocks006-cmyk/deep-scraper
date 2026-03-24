"""Main orchestrator for deep-scraper.

Combines context search, reverse image search, deep web crawling, Facebook
album scraping, and face matching into a single, unified pipeline.

Typical usage
-------------
::

    from src.person_finder import PersonFinder, PersonFinderConfig

    config = PersonFinderConfig(
        team="Sandhurst Dragons",
        jersey_number=26,
        location="Bendigo",
        sport="football",
        reference_image="path/to/photo.jpg",
        output_dir="output",
    )
    finder = PersonFinder(config)
    report = finder.run()
    print(report.summary())

"""

from __future__ import annotations

import dataclasses
import logging
import shutil
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .context_search import ContextSearcher, SearchResult
from .face_matcher import FaceMatcher, FaceMatchResult
from .facebook_scraper import FacebookScraper
from .image_search import ReverseImageResult, ReverseImageSearcher
from .utils import download_image, make_session
from .web_scraper import WebScraper

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class PersonFinderConfig:
    """All inputs to a PersonFinder run.

    At least one of *reference_image* or a context field (team, jersey_number,
    etc.) must be supplied.
    """

    # Context clues (optional but help narrow the search)
    team: str | None = None
    jersey_number: int | str | None = None
    location: str | None = None
    sport: str | None = None
    extra_terms: list[str] | None = None

    # Visual reference (optional but enables face matching)
    reference_image: str | Path | None = None

    # Output
    output_dir: str | Path = "output"

    # Scraping limits
    max_context_results: int = 20
    max_pages_to_crawl: int = 30
    max_crawl_depth: int = 2
    max_fb_photos: int = 100
    min_face_similarity: float = 0.40

    # Feature toggles
    enable_reverse_image_search: bool = True
    enable_facebook_scraping: bool = True
    enable_web_crawling: bool = True
    enable_face_matching: bool = True

    def __post_init__(self) -> None:
        if self.reference_image is None and not any(
            [self.team, self.jersey_number, self.location, self.sport, self.extra_terms]
        ):
            raise ValueError(
                "Provide at least a reference_image or one context field "
                "(team, jersey_number, location, sport, or extra_terms)."
            )
        self.output_dir = Path(self.output_dir)
        if self.reference_image is not None:
            self.reference_image = Path(self.reference_image)


# ---------------------------------------------------------------------------
# Result structures
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class CandidateMatch:
    """A page URL or image that may contain the target person."""

    source_url: str
    image_path: Path | None = None
    face_similarity: float = 0.0
    found_via: str = ""  # e.g. "context_search", "reverse_image", "facebook"

    @property
    def score(self) -> float:
        return self.face_similarity


@dataclasses.dataclass
class PersonFinderReport:
    """Aggregated findings from a PersonFinder run."""

    config: PersonFinderConfig
    context_results: list[SearchResult] = dataclasses.field(default_factory=list)
    reverse_image_results: list[ReverseImageResult] = dataclasses.field(default_factory=list)
    face_matches: list[FaceMatchResult] = dataclasses.field(default_factory=list)
    candidate_pages: list[CandidateMatch] = dataclasses.field(default_factory=list)
    downloaded_images: list[Path] = dataclasses.field(default_factory=list)

    def summary(self) -> str:
        lines: list[str] = [
            "=" * 60,
            "DEEP-SCRAPER REPORT",
            "=" * 60,
        ]
        if self.config.team:
            lines.append(f"Team          : {self.config.team}")
        if self.config.jersey_number is not None:
            lines.append(f"Jersey #      : {self.config.jersey_number}")
        if self.config.location:
            lines.append(f"Location      : {self.config.location}")
        if self.config.reference_image:
            lines.append(f"Reference img : {self.config.reference_image}")
        lines.append("")
        lines.append(f"Context search results   : {len(self.context_results)}")
        lines.append(f"Reverse image results    : {len(self.reverse_image_results)}")
        lines.append(f"Pages with candidate hits: {len(self.candidate_pages)}")
        lines.append(f"Downloaded images        : {len(self.downloaded_images)}")
        lines.append(f"Face matches (≥{self.config.min_face_similarity:.0%})   : {len(self.face_matches)}")

        if self.face_matches:
            lines.append("")
            lines.append("TOP FACE MATCHES:")
            for i, m in enumerate(self.face_matches[:10], start=1):
                lines.append(
                    f"  {i:2d}. {m.image_path.name if m.image_path else '?':40s}  "
                    f"similarity={m.similarity:.3f}  backend={m.backend}"
                )

        if self.candidate_pages:
            lines.append("")
            lines.append("CANDIDATE PAGES (ranked by face similarity):")
            sorted_pages = sorted(self.candidate_pages, key=lambda c: c.face_similarity, reverse=True)
            for i, page in enumerate(sorted_pages[:20], start=1):
                lines.append(
                    f"  {i:2d}. [{page.found_via:15s}] {page.source_url}"
                )

        lines.append("=" * 60)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

class PersonFinder:
    """Run the full deep-scraper pipeline.

    Pipeline steps
    --------------
    1. **Context search** – use team/jersey/location/sport to find candidate URLs.
    2. **Reverse image search** – submit the reference photo to search engines.
    3. **Web crawling** – deep-scrape candidate pages to collect images.
    4. **Facebook album scraping** – look for the person on relevant FB pages.
    5. **Face matching** – compare every downloaded image against the reference.
    """

    def __init__(self, config: PersonFinderConfig) -> None:
        self.config = config
        self._report = PersonFinderReport(config=config)
        self._tmp_dir: Path | None = None

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(self) -> PersonFinderReport:
        """Execute the full pipeline and return the report."""
        cfg = self.config
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="deep_scraper_"))

        try:
            candidate_urls: set[str] = set()

            # Step 1 – context search
            if any([cfg.team, cfg.jersey_number, cfg.location, cfg.sport, cfg.extra_terms]):
                context_urls = self._run_context_search()
                candidate_urls.update(r.url for r in context_urls)

            # Step 2 – reverse image search
            if cfg.enable_reverse_image_search and cfg.reference_image:
                rev_urls = self._run_reverse_image_search()
                candidate_urls.update(r.url for r in rev_urls)

            # Step 3 – web crawling
            all_image_paths: list[Path] = []
            if cfg.enable_web_crawling and candidate_urls:
                all_image_paths.extend(self._run_web_crawling(list(candidate_urls)))

            # Step 4 – Facebook scraping
            if cfg.enable_facebook_scraping:
                fb_paths = self._run_facebook_scraping(list(candidate_urls))
                all_image_paths.extend(fb_paths)

            self._report.downloaded_images = all_image_paths

            # Step 5 – face matching
            if cfg.enable_face_matching and cfg.reference_image and all_image_paths:
                self._run_face_matching(all_image_paths)

        finally:
            # Clean up temp dir
            if self._tmp_dir and self._tmp_dir.exists():
                shutil.rmtree(self._tmp_dir, ignore_errors=True)

        return self._report

    # ------------------------------------------------------------------
    # Pipeline steps
    # ------------------------------------------------------------------

    def _run_context_search(self) -> list[SearchResult]:
        cfg = self.config
        logger.info("Step 1: Context search …")
        searcher = ContextSearcher()
        results = searcher.find_candidate_urls(
            team=cfg.team,
            jersey_number=cfg.jersey_number,
            location=cfg.location,
            sport=cfg.sport,
            extra_terms=cfg.extra_terms,
            max_results_per_query=cfg.max_context_results,
        )
        self._report.context_results = results
        logger.info("Context search: %d candidate pages found", len(results))

        for r in results:
            self._report.candidate_pages.append(
                CandidateMatch(source_url=r.url, found_via="context_search")
            )
        return results

    def _run_reverse_image_search(self) -> list[ReverseImageResult]:
        cfg = self.config
        logger.info("Step 2: Reverse image search …")
        searcher = ReverseImageSearcher()
        results = searcher.search(image_path=cfg.reference_image)
        self._report.reverse_image_results = results
        logger.info("Reverse image search: %d pages found", len(results))

        for r in results:
            self._report.candidate_pages.append(
                CandidateMatch(source_url=r.url, found_via="reverse_image")
            )
        return results

    def _run_web_crawling(self, seed_urls: list[str]) -> list[Path]:
        cfg = self.config
        logger.info("Step 3: Web crawling %d seed URLs …", len(seed_urls))
        img_dir = cfg.output_dir / "images" / "web"
        img_dir.mkdir(parents=True, exist_ok=True)

        scraper = WebScraper(
            max_depth=cfg.max_crawl_depth,
            max_pages=cfg.max_pages_to_crawl,
            download_dir=img_dir,
        )

        all_paths: list[Path] = []
        # Only crawl the top-scored pages to stay within limits
        for seed_url in seed_urls[: cfg.max_pages_to_crawl]:
            try:
                paths = scraper.download_images_from_page(seed_url)
                all_paths.extend(paths)
            except Exception as exc:
                logger.debug("Web crawl failed for %s: %s", seed_url, exc)

        logger.info("Web crawling downloaded %d images", len(all_paths))
        return all_paths

    def _run_facebook_scraping(self, candidate_urls: list[str]) -> list[Path]:
        cfg = self.config
        logger.info("Step 4: Facebook scraping …")
        fb_dir = cfg.output_dir / "images" / "facebook"
        fb_dir.mkdir(parents=True, exist_ok=True)

        fb_scraper = FacebookScraper(
            download_dir=fb_dir,
            max_photos=cfg.max_fb_photos,
        )

        all_paths: list[Path] = []

        # Try to find a Facebook page for the team
        if cfg.team:
            query = cfg.team
            if cfg.location:
                query += f" {cfg.location}"
            fb_pages = fb_scraper.search_page(query)
            logger.info("Facebook search found %d pages for '%s'", len(fb_pages), query)

            for fb_page in fb_pages[:3]:  # limit to top 3 pages
                try:
                    paths = fb_scraper.download_page_photos(fb_page)
                    all_paths.extend(paths)
                    self._report.candidate_pages.append(
                        CandidateMatch(source_url=fb_page, found_via="facebook")
                    )
                except Exception as exc:
                    logger.debug("Facebook scrape failed for %s: %s", fb_page, exc)

        # Also scrape any Facebook URLs found in context/reverse-image search
        for url in candidate_urls:
            netloc = urlparse(url).netloc
            is_fb_domain = netloc == "facebook.com" or netloc.endswith(".facebook.com")
            if is_fb_domain and len(all_paths) < cfg.max_fb_photos:
                try:
                    if "/photo" in url or "/album" in url:
                        paths = fb_scraper.download_album_photos(url)
                    else:
                        paths = fb_scraper.download_page_photos(url)
                    all_paths.extend(paths)
                except Exception as exc:
                    logger.debug("Facebook scrape failed for %s: %s", url, exc)

        logger.info("Facebook scraping downloaded %d images", len(all_paths))
        return all_paths

    def _run_face_matching(self, image_paths: list[Path]) -> None:
        cfg = self.config
        logger.info("Step 5: Face matching %d images …", len(image_paths))

        try:
            matcher = FaceMatcher()
        except RuntimeError as exc:
            logger.warning("Face matching unavailable: %s", exc)
            return

        matches = matcher.rank_candidates(
            reference=cfg.reference_image,  # type: ignore[arg-type]
            candidates=image_paths,
            min_similarity=cfg.min_face_similarity,
        )
        self._report.face_matches = matches
        logger.info("Face matching: %d matches above threshold", len(matches))

        # Update candidate page records with face similarity scores
        path_to_sim: dict[Path, float] = {m.image_path: m.similarity for m in matches}
        for cp in self._report.candidate_pages:
            if cp.image_path and cp.image_path in path_to_sim:
                cp.face_similarity = path_to_sim[cp.image_path]
