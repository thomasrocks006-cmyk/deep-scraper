"""Face detection and similarity matching module.

Detects faces in images and computes similarity scores so that candidate
images fetched from the web can be compared against a query (reference) image.

Two backends are provided:
  * ``DeepFaceMatcher``  – uses the DeepFace library for high accuracy.
  * ``OpenCVMatcher``    – uses OpenCV's Haar-cascade detector as a lightweight
                          fallback (no GPU required, lower accuracy).

The public API is ``FaceMatcher``, which automatically selects the best
available backend.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared data structures
# ---------------------------------------------------------------------------

class FaceMatchResult:
    """Result of comparing a candidate image against a reference face."""

    __slots__ = ("image_path", "similarity", "backend", "face_found")

    def __init__(
        self,
        image_path: str | Path,
        similarity: float,
        backend: str,
        face_found: bool = True,
    ) -> None:
        self.image_path = Path(image_path)
        self.similarity = similarity  # 0.0 – 1.0
        self.backend = backend
        self.face_found = face_found

    def __repr__(self) -> str:
        return (
            f"FaceMatchResult(path={self.image_path.name!r}, "
            f"similarity={self.similarity:.3f}, backend={self.backend!r})"
        )


@runtime_checkable
class FaceMatcherBackend(Protocol):
    """Protocol every concrete backend must satisfy."""

    def compare(self, reference: str | Path, candidate: str | Path) -> FaceMatchResult:
        ...

    def detect_faces(self, image_path: str | Path) -> int:
        """Return the number of faces detected in *image_path*."""
        ...


# ---------------------------------------------------------------------------
# DeepFace backend
# ---------------------------------------------------------------------------

class DeepFaceMatcher:
    """High-accuracy face matcher backed by the DeepFace library.

    DeepFace wraps several neural-network models (Facenet512, ArcFace, etc.).
    The library is an optional dependency; if it is not installed, this class
    raises ``ImportError`` at construction time.
    """

    def __init__(self, model_name: str = "Facenet512", detector_backend: str = "opencv") -> None:
        try:
            import deepface  # noqa: F401 – imported for the side-effect of verifying it exists
            self._deepface = deepface
            import deepface.DeepFace as df  # type: ignore[import-untyped]
            self._df = df
        except ImportError as exc:
            raise ImportError(
                "DeepFace is not installed.  Run: pip install deepface"
            ) from exc

        self.model_name = model_name
        self.detector_backend = detector_backend

    def compare(self, reference: str | Path, candidate: str | Path) -> FaceMatchResult:
        """Return a FaceMatchResult for *candidate* vs *reference*."""
        reference = str(reference)
        candidate = str(candidate)
        try:
            result = self._df.verify(
                img1_path=reference,
                img2_path=candidate,
                model_name=self.model_name,
                detector_backend=self.detector_backend,
                enforce_detection=False,
            )
            # DeepFace returns a distance (lower = more similar).
            # Convert to a 0–1 similarity score.
            distance: float = result.get("distance", 1.0)
            threshold: float = result.get("threshold", 0.4)
            # Normalise so that distance == 0 → 1.0, distance == threshold → 0.5
            similarity = max(0.0, 1.0 - distance / max(threshold * 2, 1e-6))
            return FaceMatchResult(
                image_path=candidate,
                similarity=similarity,
                backend="deepface",
                face_found=True,
            )
        except Exception as exc:
            logger.debug("DeepFace comparison failed (%s vs %s): %s", reference, candidate, exc)
            return FaceMatchResult(
                image_path=candidate,
                similarity=0.0,
                backend="deepface",
                face_found=False,
            )

    def detect_faces(self, image_path: str | Path) -> int:
        try:
            faces = self._df.extract_faces(
                img_path=str(image_path),
                detector_backend=self.detector_backend,
                enforce_detection=False,
            )
            return len(faces)
        except Exception:
            return 0


# ---------------------------------------------------------------------------
# OpenCV Haar-cascade backend (lightweight fallback)
# ---------------------------------------------------------------------------

class OpenCVMatcher:
    """Face matcher using OpenCV's frontal-face Haar cascade.

    Similarity is estimated by comparing facial-region histograms; it is far
    less accurate than a neural-network model but has no additional
    dependencies beyond opencv-python-headless.
    """

    def __init__(self) -> None:
        try:
            import cv2  # type: ignore[import-untyped]
            self._cv2 = cv2
        except ImportError as exc:
            raise ImportError(
                "opencv-python-headless is not installed.  Run: pip install opencv-python-headless"
            ) from exc

        cascade_path = (
            self._cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self._cascade = self._cv2.CascadeClassifier(cascade_path)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def compare(self, reference: str | Path, candidate: str | Path) -> FaceMatchResult:
        ref_face = self._largest_face_region(str(reference))
        cand_face = self._largest_face_region(str(candidate))

        if ref_face is None or cand_face is None:
            return FaceMatchResult(
                image_path=candidate,
                similarity=0.0,
                backend="opencv",
                face_found=cand_face is not None,
            )

        similarity = self._histogram_similarity(ref_face, cand_face)
        return FaceMatchResult(
            image_path=candidate,
            similarity=similarity,
            backend="opencv",
            face_found=True,
        )

    def detect_faces(self, image_path: str | Path) -> int:
        img = self._cv2.imread(str(image_path))
        if img is None:
            return 0
        gray = self._cv2.cvtColor(img, self._cv2.COLOR_BGR2GRAY)
        faces = self._cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        return len(faces)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _largest_face_region(self, path: str):
        """Return a cropped grayscale face image (numpy array), or None."""
        img = self._cv2.imread(path)
        if img is None:
            return None
        gray = self._cv2.cvtColor(img, self._cv2.COLOR_BGR2GRAY)
        faces = self._cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        if len(faces) == 0:
            return None
        # Pick largest face by area
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        return gray[y : y + h, x : x + w]

    def _histogram_similarity(self, face_a, face_b) -> float:
        """Compare two grayscale face crops via normalised histogram correlation."""
        cv2 = self._cv2
        size = (64, 64)
        a = cv2.resize(face_a, size)
        b = cv2.resize(face_b, size)

        hist_a = cv2.calcHist([a], [0], None, [256], [0, 256])
        hist_b = cv2.calcHist([b], [0], None, [256], [0, 256])

        cv2.normalize(hist_a, hist_a)
        cv2.normalize(hist_b, hist_b)

        # HISTCMP_CORREL returns values in [-1, 1]; map to [0, 1]
        corr = cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL)
        return float(max(0.0, (corr + 1.0) / 2.0))


# ---------------------------------------------------------------------------
# Auto-selecting public API
# ---------------------------------------------------------------------------

class FaceMatcher:
    """Select the best available backend and expose a unified comparison API.

    Construction order:
      1. DeepFaceMatcher (if deepface is installed)
      2. OpenCVMatcher (fallback)
    """

    def __init__(self, prefer_deepface: bool = True) -> None:
        self._backend: FaceMatcherBackend

        if prefer_deepface:
            try:
                self._backend = DeepFaceMatcher()
                logger.info("FaceMatcher using DeepFace backend")
                return
            except ImportError:
                logger.info("DeepFace not available; falling back to OpenCV")

        try:
            self._backend = OpenCVMatcher()
            logger.info("FaceMatcher using OpenCV backend")
        except ImportError as exc:
            raise RuntimeError(
                "No face-matching backend is available.  "
                "Install deepface or opencv-python-headless."
            ) from exc

    @property
    def backend_name(self) -> str:
        return self._backend.__class__.__name__

    def compare(self, reference: str | Path, candidate: str | Path) -> FaceMatchResult:
        """Compare *candidate* against the *reference* face image."""
        return self._backend.compare(reference, candidate)

    def detect_faces(self, image_path: str | Path) -> int:
        """Return the number of faces detected in *image_path*."""
        return self._backend.detect_faces(image_path)

    def rank_candidates(
        self,
        reference: str | Path,
        candidates: list[str | Path],
        min_similarity: float = 0.3,
    ) -> list[FaceMatchResult]:
        """Compare *reference* against every path in *candidates*.

        Returns results sorted by similarity (highest first), filtered to
        those with ``similarity >= min_similarity``.
        """
        results: list[FaceMatchResult] = []
        for candidate in candidates:
            try:
                result = self.compare(reference, candidate)
                if result.similarity >= min_similarity:
                    results.append(result)
            except Exception as exc:
                logger.debug("Skipping candidate %s: %s", candidate, exc)

        results.sort(key=lambda r: r.similarity, reverse=True)
        return results
