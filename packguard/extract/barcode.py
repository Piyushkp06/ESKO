from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from packguard.config import INVALID_BARCODE_CONFIDENCE
from packguard.models import BBox, BarcodeResult, PageInfo

_LEFT = (
    "0001101",
    "0011001",
    "0010011",
    "0111101",
    "0100011",
    "0110001",
    "0101111",
    "0111011",
    "0110111",
    "0001011",
)
_LEFT_G = (
    "0100111",
    "0110011",
    "0011011",
    "0100001",
    "0011101",
    "0111001",
    "0000101",
    "0010001",
    "0001001",
    "0010111",
)
_RIGHT = (
    "1110010",
    "1100110",
    "1101100",
    "1000010",
    "1011100",
    "1001110",
    "1010000",
    "1000100",
    "1001000",
    "1110100",
)
_PARITY = (
    "LLLLLL",
    "LLGLGG",
    "LLGGLG",
    "LLGGGL",
    "LGLLGG",
    "LGGLLG",
    "LGGGLL",
    "LGLGLG",
    "LGLGGL",
    "LGGLGL",
)


class BarcodeDecodeError(ValueError):
    """Raised when an image region does not contain a decodable EAN/UPC barcode."""


def validate_gs1_mod10(gtin: str) -> bool:
    if len(gtin) not in {8, 12, 13, 14} or not gtin.isdigit():
        return False
    data = gtin[:-1]
    weighted_sum = sum(
        int(digit) * (3 if offset % 2 == 0 else 1)
        for offset, digit in enumerate(reversed(data))
    )
    expected = (10 - weighted_sum % 10) % 10
    return expected == int(gtin[-1])


def encode_ean13_bits(gtin: str) -> str:
    if len(gtin) != 13 or not gtin.isdigit():
        raise ValueError("EAN-13 data must contain exactly 13 digits")
    parity = _PARITY[int(gtin[0])]
    left = "".join(
        (_LEFT if encoding == "L" else _LEFT_G)[int(digit)]
        for digit, encoding in zip(gtin[1:7], parity, strict=True)
    )
    right = "".join(_RIGHT[int(digit)] for digit in gtin[7:])
    return f"101{left}01010{right}101"


def _decode_ean13_bits(bits: str) -> str:
    if len(bits) != 95 or bits[:3] != "101" or bits[45:50] != "01010" or bits[-3:] != "101":
        raise BarcodeDecodeError("EAN-13 guard pattern is missing")

    left_digits: list[str] = []
    parity = ""
    for index in range(6):
        pattern = bits[3 + index * 7 : 10 + index * 7]
        if pattern in _LEFT:
            left_digits.append(str(_LEFT.index(pattern)))
            parity += "L"
        elif pattern in _LEFT_G:
            left_digits.append(str(_LEFT_G.index(pattern)))
            parity += "G"
        else:
            raise BarcodeDecodeError("Invalid left digit pattern")
    try:
        first_digit = str(_PARITY.index(parity))
    except ValueError as exc:
        raise BarcodeDecodeError("Invalid EAN-13 parity pattern") from exc

    right_digits: list[str] = []
    for index in range(6):
        pattern = bits[50 + index * 7 : 57 + index * 7]
        if pattern not in _RIGHT:
            raise BarcodeDecodeError("Invalid right digit pattern")
        right_digits.append(str(_RIGHT.index(pattern)))
    return first_digit + "".join(left_digits + right_digits)


def decode_barcode(
    image_path: Path | str,
    bbox: BBox,
    page: PageInfo,
) -> BarcodeResult:
    if page.width_mm is None or page.width_mm <= 0:
        raise ValueError("Physical page width is required to measure barcode width")
    with Image.open(image_path) as source:
        gray = np.asarray(source.convert("L"), dtype=np.uint8)
    height, width = gray.shape
    x0 = max(0, min(width - 1, round(bbox.x0 * width)))
    x1 = max(x0 + 1, min(width, round(bbox.x1 * width)))
    y0 = max(0, min(height - 1, round(bbox.y0 * height)))
    y1 = max(y0 + 1, min(height, round(bbox.y1 * height)))
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        raise BarcodeDecodeError("Barcode region is empty")

    row_start = int(crop.shape[0] * 0.35)
    row_end = max(row_start + 1, int(crop.shape[0] * 0.65))
    values = np.mean(crop[row_start:row_end, :], axis=0)
    threshold = (float(np.percentile(values, 5)) + float(np.percentile(values, 95))) / 2
    black = values < threshold
    indices = np.flatnonzero(black)
    if indices.size == 0:
        raise BarcodeDecodeError("No barcode bars found in region")
    first, last = int(indices[0]), int(indices[-1])
    span = last - first + 1
    bit_indexes = np.minimum(
        len(values) - 1,
        first + np.floor((np.arange(95) + 0.5) * span / 95).astype(int),
    )
    bits = "".join("1" if black[index] else "0" for index in bit_indexes)
    gtin = _decode_ean13_bits(bits)
    is_upc = gtin.startswith("0")
    return BarcodeResult(
        gtin=gtin[1:] if is_upc else gtin,
        format="UPC-A" if is_upc else "EAN-13",
        bbox=bbox,
        width_mm=page.width_mm * (bbox.x1 - bbox.x0),
        check_digit_valid=validate_gs1_mod10(gtin),
        confidence=(
            0.98
            if validate_gs1_mod10(gtin)
            else INVALID_BARCODE_CONFIDENCE
        ),
    )
