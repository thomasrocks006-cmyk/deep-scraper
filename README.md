# deep-scraper

**deep-scraper** finds a person online from a photo and/or contextual information (such as their sports team name, jersey number, and location). It goes far deeper than a typical search engine by combining multiple specialised scraping strategies:

- **Context-based search** – build targeted queries from team name, jersey number, location, and sport; search Bing and Google for candidate pages.
- **Reverse image search** – submit the reference photo to TinEye, Bing Visual Search, and Google Lens to find pages containing the same face.
- **Deep web crawling** – breadth-first crawl of candidate pages (respects `robots.txt`), collecting every image URL with support for lazy-loaded images and CSS background images.
- **Facebook album scraping** – scrape public Facebook pages and photo albums for matching images.
- **Face matching** – compare every downloaded candidate image against the reference photo using [DeepFace](https://github.com/serengil/deepface) (neural-network accuracy) or OpenCV Haar-cascades (lightweight fallback).

> ⚠️ **Ethical use notice** – This tool is intended for legitimate use cases only (e.g., athletes finding their own photos, sports clubs managing player media). Only publicly accessible information is retrieved. Do **not** use this tool to harass, stalk, or invade anyone's privacy. Always respect `robots.txt`, website Terms of Service, and applicable laws.

---

## Requirements

- Python 3.10+
- See `requirements.txt` for dependencies

```bash
pip install -r requirements.txt
```

> For best face-matching accuracy, also install `deepface`:
> ```bash
> pip install deepface
> ```
> Without it, the tool falls back to an OpenCV-based matcher (requires only `opencv-python-headless`, which is already in `requirements.txt`).

---

## Quick start

### Search by context only

```bash
python main.py \
    --team "Sandhurst Dragons" \
    --jersey 26 \
    --location "Bendigo" \
    --sport football
```

### Search by photo only (reverse image search + face matching)

```bash
python main.py --photo path/to/photo.jpg
```

### Full search: photo + context

```bash
python main.py \
    --photo path/to/photo.jpg \
    --team "Sandhurst Dragons" \
    --jersey 26 \
    --location "Bendigo" \
    --sport football \
    --output results/
```

### Disable specific features

```bash
# Skip Facebook scraping and face matching
python main.py --photo photo.jpg --team "Dragons" --no-facebook --no-face-match

# Context-only search (no image features)
python main.py --team "Sandhurst Dragons" --jersey 26 --no-reverse-image --no-face-match
```

---

## CLI reference

| Flag | Description |
|---|---|
| `--team NAME` | Sports team name, e.g. `"Sandhurst Dragons"` |
| `--jersey N` | Jersey / player number |
| `--location PLACE` | City or region, e.g. `"Bendigo"` |
| `--sport SPORT` | Sport name, e.g. `"football"` |
| `--term TERM` | Extra search term (repeatable) |
| `--photo PATH` | Path to reference photo of the person |
| `--output DIR` | Output directory for images and report (default `output/`) |
| `--max-pages N` | Max pages to web-crawl (default 30) |
| `--max-depth N` | Max crawl depth (default 2) |
| `--max-fb-photos N` | Max Facebook photos to fetch (default 100) |
| `--min-similarity F` | Face similarity threshold 0–1 (default 0.40) |
| `--no-reverse-image` | Disable reverse image search |
| `--no-facebook` | Disable Facebook scraping |
| `--no-web-crawl` | Disable general web crawling |
| `--no-face-match` | Disable face matching |
| `-v` / `--verbose` | Enable debug logging |

---

## Programmatic API

```python
from src.person_finder import PersonFinder, PersonFinderConfig

config = PersonFinderConfig(
    team="Sandhurst Dragons",
    jersey_number=26,
    location="Bendigo",
    sport="football",
    reference_image="path/to/photo.jpg",
    output_dir="results/",
)

finder = PersonFinder(config)
report = finder.run()
print(report.summary())
```

The `PersonFinderReport` object contains:
- `context_results` – ranked list of pages from text-based search
- `reverse_image_results` – pages from reverse image search
- `candidate_pages` – all discovered candidate pages with face-similarity scores
- `downloaded_images` – paths to all downloaded images
- `face_matches` – face matches above the similarity threshold, sorted best-first

---

## Project structure

```
deep-scraper/
├── main.py                  # CLI entry point
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── context_search.py    # Bing/Google web search from context clues
│   ├── image_search.py      # TinEye / Bing Visual / Google Lens
│   ├── face_matcher.py      # DeepFace + OpenCV face detection & comparison
│   ├── web_scraper.py       # Deep website crawler & image collector
│   ├── facebook_scraper.py  # Public Facebook page / album scraper
│   ├── person_finder.py     # Pipeline orchestrator
│   └── utils.py             # Shared HTTP, image, and URL utilities
└── tests/
    ├── test_context_search.py
    ├── test_face_matcher.py
    ├── test_person_finder.py
    ├── test_utils.py
    └── test_web_scraper.py
```

---

## Running tests

```bash
pip install pytest
python -m pytest tests/ -v
```
