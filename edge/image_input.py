"""Validate image headers before OpenCV allocates decoded pixels."""

from __future__ import annotations

import os
import zlib

import numpy as np

MAX_DECODE_SIDE = 8192
MAX_DECODE_PIXELS = 16 * 1024 * 1024
MAX_HEADER_SEGMENTS = 4096

# OpenCV imgcodecs has independent native dimension limits, read on library
# initialization. Set hard backstops before importing it on the API entry
# point; configured per-request limits below may be stricter.
os.environ["OPENCV_IO_MAX_IMAGE_WIDTH"] = str(MAX_DECODE_SIDE)
os.environ["OPENCV_IO_MAX_IMAGE_HEIGHT"] = str(MAX_DECODE_SIDE)
os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = str(MAX_DECODE_PIXELS)

import cv2  # noqa: E402

IMAGE_FORMATS = {"image/jpeg", "image/png", "image/bmp"}


class ImageInputError(ValueError):
    """An uploaded image cannot be accepted under the input contract."""


def _invalid_header() -> ImageInputError:
    return ImageInputError("Invalid or unsupported image header")


def _png_size(data: bytes) -> tuple[int, int]:
    if len(data) < 33 or data[:8] != b"\x89PNG\r\n\x1a\n" or data[8:16] != b"\x00\x00\x00\x0dIHDR":
        raise _invalid_header()
    if zlib.crc32(data[12:29]) != int.from_bytes(data[29:33], "big"):
        raise _invalid_header()
    size = (int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big"))
    # Scan chunk framing without expanding payloads. Do not permit animated
    # PNG, duplicate headers, excessive chunk counts or truncated framing.
    position = 33
    saw_data = False
    for _ in range(MAX_HEADER_SEGMENTS):
        if position + 12 > len(data):
            break
        length = int.from_bytes(data[position : position + 4], "big")
        kind = data[position + 4 : position + 8]
        end = position + 12 + length
        if end > len(data) or kind == b"IHDR":
            break
        if kind in {b"acTL", b"fcTL", b"fdAT"}:
            raise ImageInputError("Animated images are not supported")
        if kind == b"IDAT":
            saw_data = True
        if kind == b"IEND":
            if saw_data and not length and end == len(data):
                return size
            break
        position = end
    raise _invalid_header()


# The supported JPEG frame markers are ordinary 8-bit sequential/progressive
# frames. Other SOF variants (lossless, arithmetic, etc.) are not accepted.
_SOF = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
_SUPPORTED_SOF = {0xC0, 0xC1, 0xC2}


def _jpeg_size(data: bytes) -> tuple[int, int]:
    if data[:2] != b"\xff\xd8":
        raise _invalid_header()
    position = 2
    size = None
    for _ in range(MAX_HEADER_SEGMENTS):
        if position >= len(data) or data[position] != 0xFF:
            break
        while position < len(data) and data[position] == 0xFF:
            position += 1
        if position + 3 > len(data):
            break
        marker = data[position]
        position += 1
        if marker in {0x00, 0x01, 0xD8, 0xD9, *range(0xD0, 0xD8)}:
            break
        length = int.from_bytes(data[position : position + 2], "big")
        end = position + length
        if length < 2 or end > len(data):
            break
        if marker in _SOF:
            if marker not in _SUPPORTED_SOF or size is not None or length < 8:
                break
            if data[position + 2] != 8 or data[position + 7] not in {1, 3, 4}:
                break
            if length != 8 + 3 * data[position + 7]:
                break
            height = int.from_bytes(data[position + 3 : position + 5], "big")
            width = int.from_bytes(data[position + 5 : position + 7], "big")
            size = (width, height)
        elif marker == 0xDA:  # Start of scan; dimensions are already fixed.
            if size is not None:
                return size
            break
        position = end
    raise _invalid_header()


def _bmp_size(data: bytes) -> tuple[int, int]:
    if len(data) < 26 or data[:2] != b"BM":
        raise _invalid_header()
    header_size = int.from_bytes(data[14:18], "little")
    pixel_offset = int.from_bytes(data[10:14], "little")
    if not 14 + header_size <= pixel_offset < len(data):
        raise _invalid_header()
    if header_size == 12:  # BITMAPCOREHEADER
        width = int.from_bytes(data[18:20], "little")
        height = int.from_bytes(data[20:22], "little")
        planes = int.from_bytes(data[22:24], "little")
    elif header_size in {40, 52, 56, 108, 124}:  # Windows DIB variants
        width = int.from_bytes(data[18:22], "little", signed=True)
        height = abs(int.from_bytes(data[22:26], "little", signed=True))
        planes = int.from_bytes(data[26:28], "little")
    else:
        raise _invalid_header()
    if planes != 1:
        raise _invalid_header()
    return width, height


_SIZE_READERS = {"image/png": _png_size, "image/jpeg": _jpeg_size, "image/bmp": _bmp_size}


def decode_image(contents: bytes, content_type: str, max_side: int, max_pixels: int) -> np.ndarray:
    """Accept only declared supported formats with bounded dimensions.

    Parse dimensions without allocating image arrays, enforce a per-request
    budget, then decode with fixed native hard limits as a second backstop.
    Reject any mismatch between the parsed and decoded dimensions.
    """
    reader = _SIZE_READERS.get(content_type)
    if reader is None:
        raise _invalid_header()
    width, height = reader(contents)
    max_side = min(max_side, MAX_DECODE_SIDE)
    max_pixels = min(max_pixels, MAX_DECODE_PIXELS)
    if not (0 < width <= max_side and 0 < height <= max_side):
        raise ImageInputError(f"Image dimensions {width}x{height} exceed {max_side}px limit")
    if width * height > max_pixels:
        raise ImageInputError(f"Image pixel count exceeds {max_pixels} pixel limit")
    try:
        # Ignore EXIF orientation so the decoded dimensions match the header.
        image = cv2.imdecode(
            np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
        )
    except cv2.error as exc:
        raise ImageInputError("Could not decode image") from exc
    if image is None or image.shape != (height, width, 3) or image.dtype != np.uint8:
        raise ImageInputError(
            "Could not decode image or decoded dimensions do not match its header"
        )
    return image
