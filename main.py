#!/usr/bin/env python3
"""deep-scraper CLI entry point.

Usage examples
--------------
# Search by context only
python main.py \\
    --team "Sandhurst Dragons" \\
    --jersey 26 \\
    --location "Bendigo" \\
    --sport football

# Search by photo only
python main.py --photo path/to/photo.jpg

# Full search: photo + context
python main.py \\
    --photo path/to/photo.jpg \\
    --team "Sandhurst Dragons" \\
    --jersey 26 \\
    --location "Bendigo" \\
    --sport football \\
    --output results/

# Disable specific features
python main.py --photo photo.jpg --no-facebook --no-face-match
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from src.person_finder import PersonFinder, PersonFinderConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="deep-scraper",
        description=(
            "Find a person online using a photo and/or contextual information.\n"
            "Searches public websites, sport-team pages, and Facebook albums."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Context clues
    ctx = parser.add_argument_group("Context clues (at least one required if no --photo)")
    ctx.add_argument("--team", metavar="NAME", help="Sports team name, e.g. 'Sandhurst Dragons'")
    ctx.add_argument("--jersey", metavar="N", type=int, help="Jersey / player number")
    ctx.add_argument("--location", metavar="PLACE", help="Location or city, e.g. 'Bendigo'")
    ctx.add_argument("--sport", metavar="SPORT", help="Sport name, e.g. 'football'")
    ctx.add_argument(
        "--term",
        dest="extra_terms",
        metavar="TERM",
        action="append",
        default=[],
        help="Extra search term (repeatable)",
    )

    # Visual reference
    vis = parser.add_argument_group("Visual reference")
    vis.add_argument("--photo", metavar="PATH", help="Path to reference photo of the person")

    # Output
    out = parser.add_argument_group("Output")
    out.add_argument(
        "--output",
        metavar="DIR",
        default="output",
        help="Directory to save downloaded images and report (default: output/)",
    )

    # Limits
    lim = parser.add_argument_group("Scraping limits")
    lim.add_argument(
        "--max-pages", type=int, default=30, metavar="N", help="Max pages to crawl (default 30)"
    )
    lim.add_argument(
        "--max-depth", type=int, default=2, metavar="N", help="Max crawl depth (default 2)"
    )
    lim.add_argument(
        "--max-fb-photos", type=int, default=100, metavar="N",
        help="Max Facebook photos to fetch (default 100)"
    )
    lim.add_argument(
        "--min-similarity", type=float, default=0.40, metavar="F",
        help="Minimum face similarity threshold 0–1 (default 0.40)"
    )

    # Feature toggles
    tog = parser.add_argument_group("Feature toggles")
    tog.add_argument("--no-reverse-image", action="store_true", help="Disable reverse image search")
    tog.add_argument("--no-facebook", action="store_true", help="Disable Facebook scraping")
    tog.add_argument("--no-web-crawl", action="store_true", help="Disable general web crawling")
    tog.add_argument("--no-face-match", action="store_true", help="Disable face matching")

    # Verbosity
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # Validate inputs
    has_context = any([args.team, args.jersey, args.location, args.sport, args.extra_terms])
    has_photo = args.photo is not None

    if not has_context and not has_photo:
        parser.error(
            "Provide at least one of: --photo, --team, --jersey, --location, --sport, --term"
        )

    if has_photo and not Path(args.photo).exists():
        parser.error(f"Photo file not found: {args.photo}")

    # Build config
    config = PersonFinderConfig(
        team=args.team,
        jersey_number=args.jersey,
        location=args.location,
        sport=args.sport,
        extra_terms=args.extra_terms or None,
        reference_image=args.photo,
        output_dir=args.output,
        max_pages_to_crawl=args.max_pages,
        max_crawl_depth=args.max_depth,
        max_fb_photos=args.max_fb_photos,
        min_face_similarity=args.min_similarity,
        enable_reverse_image_search=not args.no_reverse_image,
        enable_facebook_scraping=not args.no_facebook,
        enable_web_crawling=not args.no_web_crawl,
        enable_face_matching=not args.no_face_match,
    )

    # Run
    finder = PersonFinder(config)
    report = finder.run()

    # Print report
    print(report.summary())

    # Save report to file
    report_path = Path(args.output) / "report.txt"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report.summary())
    print(f"\nReport saved to: {report_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
