"""Local OCR with spatial evidence for paper remittance pages."""

from functools import lru_cache
from threading import Lock

import cv2
import numpy as np
import pymupdf

from src.validation.remittance import Evidence


_OCR_LOCK = Lock()


def pdf_spans(page: pymupdf.Page, number: int) -> list[Evidence]:
    flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    return [Evidence(span["text"].strip(), number, tuple(span["bbox"]), "pdf_text")
            for block in page.get_text("dict", flags=flags)["blocks"] if block["type"] == 0
            for line in block["lines"] for span in line["spans"] if span["text"].strip()]


def _skew(gray: np.ndarray) -> float:
    edges = cv2.Canny(gray, 60, 170)
    width = gray.shape[1]
    lines = cv2.HoughLinesP(edges, 1, np.pi / 720, 60, minLineLength=width // 12, maxLineGap=width // 60)
    if lines is None:
        return 0.0
    deltas = lines.reshape(-1, 4)[:, 2:] - lines.reshape(-1, 4)[:, :2]
    angles = (np.degrees(np.arctan2(deltas[:, 1], deltas[:, 0])) + 45) % 90 - 45
    lengths = np.linalg.norm(deltas, axis=1)
    weights, bins = np.histogram(angles, bins=np.arange(-45.5, 46.0, 1), weights=lengths)
    best = (bins[weights.argmax()] + bins[weights.argmax() + 1]) / 2
    near = np.abs(angles - best) <= 1.3
    return float(np.average(angles[near], weights=lengths[near])) if lengths[near].sum() > width // 2 else 0.0


def _rotate(gray: np.ndarray, angle: float) -> tuple[np.ndarray, np.ndarray]:
    height, width = gray.shape
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1)
    if abs(angle) < 0.3:
        return gray, cv2.getRotationMatrix2D((0, 0), 0, 1)
    cosine, sine = abs(matrix[0, 0]), abs(matrix[0, 1])
    out_w, out_h = int(width * cosine + height * sine + 1), int(width * sine + height * cosine + 1)
    matrix[:, 2] += ((out_w - width) / 2, (out_h - height) / 2)
    return cv2.warpAffine(gray, matrix, (out_w, out_h), flags=cv2.INTER_CUBIC, borderValue=255), matrix


def prepare_scan(image: bytes, *, repair: bool = False, orientation: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Return an OCR copy and the transform mapping original pixels to the copy."""
    gray = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError("Unreadable raster image")
    deskewed, transform = _rotate(gray, orientation + _skew(gray))
    if repair:
        # Flatten uneven lighting without opening/eroding the printed glyphs.
        background = cv2.GaussianBlur(deskewed, (0, 0), 13)
        deskewed = cv2.divide(deskewed, np.maximum(background, 1), scale=225)
        deskewed = cv2.fastNlMeansDenoising(deskewed, None, 4, 7, 15)
        # Near-binary fax pages benefit from a local threshold. Keep grayscale for other scans.
        if np.mean((gray < 12) | (gray > 243)) > 0.72:
            deskewed = cv2.adaptiveThreshold(deskewed, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 12)
    ratio = min(2.0, 1850 / max(deskewed.shape))
    if ratio > 1.1:
        deskewed = cv2.resize(deskewed, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_CUBIC)
        transform *= ratio
    return deskewed, transform


@lru_cache(maxsize=1)
def _ocr_engine():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1, text_score=0.48,
                    det_limit_side_len=2048, det_limit_type="max", use_cls=True)


def image_spans(image: bytes, page: int, *, repair: bool = False, orientation: int = 0) -> list[Evidence]:
    gray, transform = prepare_scan(image, repair=repair, orientation=orientation)
    with _OCR_LOCK:
        detected, _ = _ocr_engine()(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    if not detected:
        return []
    inverse = cv2.invertAffineTransform(transform)
    return [Evidence(text.strip(), page, _bbox(polygon), "ocr_alternate" if repair or orientation else "ocr", float(score),
                     original_box=_bbox(cv2.transform(np.asarray([polygon], dtype=np.float32), inverse)[0]))
            for polygon, text, score in detected if text.strip()]


def _bbox(polygon: list) -> tuple[float, float, float, float]:
    points = np.asarray(polygon)
    return (*map(float, points.min(axis=0)), *map(float, points.max(axis=0)))


def recognize_crop(gray: np.ndarray) -> list[str]:
    """Read an ambiguous code using grayscale and sharpened crops without eroding strokes."""
    if not gray.size:
        return []
    readings = []
    for scale in (1.75, 2.25, 2.75):
        enlarged = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        sharpened = cv2.addWeighted(enlarged, 1.8, cv2.GaussianBlur(enlarged, (0, 0), 1), -0.8, 0)
        for candidate in (enlarged, sharpened):
            padded = cv2.copyMakeBorder(candidate, 3, 3, 7, 7, cv2.BORDER_CONSTANT, value=255)
            with _OCR_LOCK:
                result, _ = _ocr_engine()(cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR), use_det=False, use_rec=True, use_cls=False)
            if result and result[0][1] >= 0.60:
                readings.append(result[0][0].strip().upper())
    return readings
