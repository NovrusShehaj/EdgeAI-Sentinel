"""Synthetic image-header fixtures and independent native decoder limits."""

from __future__ import annotations

import subprocess
import sys

import cv2
import numpy as np
import pytest

from edge import image_input
from edge.image_input import ImageInputError, decode_image


@pytest.mark.parametrize(
    "ext,mime", [(".png", "image/png"), (".jpg", "image/jpeg"), (".bmp", "image/bmp")]
)
def test_dimensions_rejected_before_decode(ext, mime, monkeypatch):
    ok, encoded = cv2.imencode(ext, np.zeros((40, 30, 3), dtype=np.uint8))
    assert ok

    def forbidden(*_args, **_kwargs):
        raise AssertionError("oversized image reached OpenCV pixel decode")

    monkeypatch.setattr(image_input.cv2, "imdecode", forbidden)
    with pytest.raises(ImageInputError, match="dimensions"):
        decode_image(encoded.tobytes(), mime, max_side=32, max_pixels=4096)
    with pytest.raises(ImageInputError, match="pixel count"):
        decode_image(encoded.tobytes(), mime, max_side=64, max_pixels=1024)


@pytest.mark.parametrize(
    "ext,mime", [(".png", "image/png"), (".jpg", "image/jpeg"), (".bmp", "image/bmp")]
)
def test_truncated_header_rejected(ext, mime, monkeypatch):
    ok, encoded = cv2.imencode(ext, np.zeros((8, 8, 3), dtype=np.uint8))
    assert ok

    def forbidden(*_args, **_kwargs):
        raise AssertionError("malformed header reached OpenCV pixel decode")

    monkeypatch.setattr(image_input.cv2, "imdecode", forbidden)
    for length in (0, 1, 2, 8, 16, 20):
        with pytest.raises(ImageInputError):
            decode_image(encoded.tobytes()[:length], mime, max_side=32, max_pixels=1024)


def test_native_dimension_backstop_fresh_process():
    # OpenCV reads its limits on initialization, so validate the actual API
    # import order in a fresh isolated process with a tiny synthetic image.
    code = """
import edge.api
import cv2
import numpy as np
image = np.zeros((1, 8193, 3), dtype=np.uint8)
ok, encoded = cv2.imencode('.png', image)
assert ok
try:
    cv2.imdecode(encoded, cv2.IMREAD_COLOR)
except cv2.error as exc:
    assert 'CV_IO_MAX_IMAGE_WIDTH' in str(exc)
else:
    raise AssertionError('Native image width guard did not reject')
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=20
    )
    assert result.returncode == 0, result.stderr


def test_decoded_shape_mismatch_rejected(monkeypatch):
    ok, encoded = cv2.imencode(".png", np.zeros((8, 8, 3), dtype=np.uint8))
    assert ok
    monkeypatch.setattr(
        image_input.cv2, "imdecode", lambda *_args: np.zeros((9, 8, 3), dtype=np.uint8)
    )
    with pytest.raises(ImageInputError, match="match its header"):
        decode_image(encoded.tobytes(), "image/png", max_side=32, max_pixels=1024)
