"""Tests for src/face_matcher.py"""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.face_matcher import FaceMatchResult


# ---------------------------------------------------------------------------
# FaceMatchResult
# ---------------------------------------------------------------------------

def test_face_match_result_attributes() -> None:
    r = FaceMatchResult(
        image_path="/tmp/photo.jpg",
        similarity=0.85,
        backend="deepface",
        face_found=True,
    )
    assert r.image_path == Path("/tmp/photo.jpg")
    assert r.similarity == pytest.approx(0.85)
    assert r.backend == "deepface"
    assert r.face_found is True


def test_face_match_result_repr() -> None:
    r = FaceMatchResult(image_path="/tmp/photo.jpg", similarity=0.75, backend="opencv")
    assert "0.750" in repr(r)
    assert "opencv" in repr(r)


def test_face_match_result_no_face_found() -> None:
    r = FaceMatchResult(image_path="/tmp/photo.jpg", similarity=0.0, backend="opencv", face_found=False)
    assert r.face_found is False
    assert r.similarity == 0.0


# ---------------------------------------------------------------------------
# OpenCVMatcher (if opencv is available)
# ---------------------------------------------------------------------------

def _opencv_available() -> bool:
    try:
        import cv2  # noqa: F401
        return True
    except ImportError:
        return False


@pytest.mark.skipif(not _opencv_available(), reason="opencv not installed")
def test_opencv_matcher_detect_faces_invalid_path() -> None:
    from src.face_matcher import OpenCVMatcher
    matcher = OpenCVMatcher()
    count = matcher.detect_faces("/nonexistent/path/image.jpg")
    assert count == 0


@pytest.mark.skipif(not _opencv_available(), reason="opencv not installed")
def test_opencv_matcher_compare_invalid_paths() -> None:
    from src.face_matcher import OpenCVMatcher
    matcher = OpenCVMatcher()
    result = matcher.compare("/nonexistent/ref.jpg", "/nonexistent/cand.jpg")
    assert result.similarity == 0.0
    assert result.face_found is False


@pytest.mark.skipif(not _opencv_available(), reason="opencv not installed")
def test_opencv_matcher_histogram_similarity_same_image() -> None:
    """Comparing identical regions should yield similarity ≥ 0.9."""
    import cv2
    from src.face_matcher import OpenCVMatcher
    matcher = OpenCVMatcher()
    # Create a dummy grayscale face region
    face = np.full((64, 64), 128, dtype=np.uint8)
    sim = matcher._histogram_similarity(face, face)
    assert sim >= 0.9


@pytest.mark.skipif(not _opencv_available(), reason="opencv not installed")
def test_opencv_matcher_histogram_similarity_different_images() -> None:
    """Comparing very different images should yield similarity < 0.8."""
    import cv2
    from src.face_matcher import OpenCVMatcher
    matcher = OpenCVMatcher()
    face_a = np.zeros((64, 64), dtype=np.uint8)       # all black
    face_b = np.full((64, 64), 255, dtype=np.uint8)   # all white
    sim = matcher._histogram_similarity(face_a, face_b)
    assert sim < 0.8


# ---------------------------------------------------------------------------
# FaceMatcher auto-selection
# ---------------------------------------------------------------------------

def test_face_matcher_falls_back_to_opencv_when_deepface_missing(monkeypatch) -> None:
    """FaceMatcher should use OpenCV when DeepFace is not installed."""
    import src.face_matcher as fm_module

    # Make DeepFaceMatcher raise ImportError
    original_df = fm_module.DeepFaceMatcher

    class _FailingDeepFace:
        def __init__(self, *a, **kw):
            raise ImportError("deepface not available")

    monkeypatch.setattr(fm_module, "DeepFaceMatcher", _FailingDeepFace)

    if not _opencv_available():
        pytest.skip("opencv also not installed – cannot test fallback")

    from src.face_matcher import FaceMatcher
    matcher = FaceMatcher(prefer_deepface=True)
    assert "OpenCV" in matcher.backend_name


def test_face_matcher_raises_when_no_backend_available(monkeypatch) -> None:
    import src.face_matcher as fm_module

    class _FailingDeepFace:
        def __init__(self, *a, **kw):
            raise ImportError("deepface not available")

    class _FailingOpenCV:
        def __init__(self, *a, **kw):
            raise ImportError("opencv not available")

    monkeypatch.setattr(fm_module, "DeepFaceMatcher", _FailingDeepFace)
    monkeypatch.setattr(fm_module, "OpenCVMatcher", _FailingOpenCV)

    from src.face_matcher import FaceMatcher
    with pytest.raises(RuntimeError, match="No face-matching backend"):
        FaceMatcher()


@pytest.mark.skipif(not _opencv_available(), reason="opencv not installed")
def test_face_matcher_rank_candidates_empty_list() -> None:
    from src.face_matcher import FaceMatcher
    with tempfile.NamedTemporaryFile(suffix=".jpg") as f:
        # Create minimal valid JPEG-like placeholder
        Path(f.name).write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 100)
        matcher = FaceMatcher(prefer_deepface=False)
        results = matcher.rank_candidates(
            reference=f.name,
            candidates=[],
            min_similarity=0.3,
        )
    assert results == []
