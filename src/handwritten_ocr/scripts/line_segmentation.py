"""Local line extraction for ruled handwritten diary pages.

The original page is never modified.  This module writes reviewable crops and
a manifest so recognition can be run one line at a time.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


def _group_adjacent_rows(rows: np.ndarray) -> list[tuple[int, int]]:
    """Turn a list of detected row numbers into contiguous row ranges."""
    if rows.size == 0:
        return []

    groups: list[tuple[int, int]] = []
    start = previous = int(rows[0])
    for row in rows[1:]:
        row = int(row)
        if row > previous + 1:
            groups.append((start, previous))
            start = row
        previous = row
    groups.append((start, previous))
    return groups


def _body_box(width: int, height: int) -> tuple[int, int, int, int]:
    """Exclude page borders, the printed header, and the calendar/footer.

    These ratios suit the current diary-page format.  They are deliberately
    visible configuration, not hidden assumptions: inspect the crops before
    batch OCR and adjust them for a different diary format.
    """
    return (
        round(width * 0.09),
        round(height * 0.115),
        round(width * 0.88),
        round(height * 0.845),
    )


def _find_rule_rows(gray: np.ndarray) -> list[int]:
    """Find printed horizontal ruling lines in a cropped diary body."""
    inverted = cv2.bitwise_not(gray)
    thresholded = cv2.threshold(
        inverted, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
    )[1]
    rule_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (max(80, gray.shape[1] // 6), 1)
    )
    horizontal = cv2.morphologyEx(thresholded, cv2.MORPH_OPEN, rule_kernel)
    row_strength = (horizontal > 0).sum(axis=1)
    candidates = np.flatnonzero(row_strength >= gray.shape[1] * 0.35)
    groups = _group_adjacent_rows(candidates)
    centres = [round((start + end) / 2) for start, end in groups]

    # Diary ruling is regular.  Once the footer/calendar begins, it produces
    # many short horizontal marks; retain the initial, regular sequence only.
    regular: list[int] = []
    for centre in centres:
        if not regular:
            regular.append(centre)
            continue
        gap = centre - regular[-1]
        if gap < 85:  # duplicate detection of the same printed rule
            continue
        if gap > 180:  # transition away from the regular ruled writing area
            break
        regular.append(centre)
    return regular


def extract_ruled_page_lines(
    image_path: Path,
    output_dir: Path,
    *,
    min_line_height: int = 35,
    padding: int = 18,
) -> list[dict[str, object]]:
    """Save ordered line crops and return their page-coordinate manifests.

    On this diary format, handwriting sits on a printed rule. Each crop is
    therefore centred on one detected rule and bounded by the midpoints to its
    neighbouring rules. Blank bands are skipped. The function intentionally
    performs no OCR and never alters the original file.
    """
    image_path = Path(image_path)
    output_dir = Path(output_dir)
    page = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if page is None:
        raise ValueError(f"Could not read image: {image_path}")

    page_height, page_width = page.shape[:2]
    left, top, right, bottom = _body_box(page_width, page_height)
    body = page[top:bottom, left:right]
    gray = cv2.cvtColor(body, cv2.COLOR_BGR2GRAY)
    rule_rows = _find_rule_rows(gray)
    if len(rule_rows) < 2:
        raise RuntimeError("Could not detect enough ruled lines; review crop settings.")

    output_dir.mkdir(parents=True, exist_ok=True)
    # These are deterministic generated artifacts for this page. Clearing only
    # this naming pattern prevents stale crops from a previous segmentation
    # setting from being mistaken for current results.
    for stale_crop in output_dir.glob("line_*.png"):
        stale_crop.unlink()
    manifests: list[dict[str, object]] = []
    line_number = 0
    # The first handwritten sentence on this page can sit above the first
    # reliably detected rule. Preserve that preamble as its own review crop.
    bands: list[tuple[int, int]] = [(0, round(rule_rows[0] / 2))]
    for rule_index, rule_row in enumerate(rule_rows):
        previous_rule = rule_rows[rule_index - 1] if rule_index else 0
        next_rule = rule_rows[rule_index + 1] if rule_index + 1 < len(rule_rows) else gray.shape[0]
        bands.append((round((previous_rule + rule_row) / 2), round((rule_row + next_rule) / 2)))

    for crop_top, crop_bottom in bands:
        if crop_bottom - crop_top < min_line_height:
            continue

        # Skip blank ruled intervals without reading or interpreting the text.
        interval = gray[crop_top:crop_bottom]
        ink_pixels = (interval < 145).sum()
        if ink_pixels < interval.size * 0.006:
            continue

        line_number += 1
        saved_top = max(0, crop_top - padding)
        saved_bottom = min(body.shape[0], crop_bottom + padding)
        filename = f"line_{line_number:03d}.png"
        crop_path = output_dir / filename
        if not cv2.imwrite(str(crop_path), body[saved_top:saved_bottom]):
            raise RuntimeError(f"Could not write line crop: {crop_path}")

        manifests.append(
            {
                "line_number": line_number,
                "crop_file": filename,
                "bbox": {
                    "left": left,
                    "top": top + saved_top,
                    "width": right - left,
                    "height": saved_bottom - saved_top,
                },
            }
        )

    if not manifests:
        raise RuntimeError("No non-empty handwriting lines were extracted.")

    manifest_path = output_dir / "line_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "source_image": image_path.name,
                "crop_strategy": "bands_centred_on_detected_printed_rules",
                "body_box": {"left": left, "top": top, "right": right, "bottom": bottom},
                "lines": manifests,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifests
