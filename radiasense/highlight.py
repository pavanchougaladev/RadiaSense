"""Model-suggested review-region highlighting.

The visual model is asked for approximate ``review_regions`` with a normalised
``box_2d``. This module validates those boxes and draws a labelled overlay on a
copy of the uploaded image.

The boxes are attention cues from a general-purpose vision-language model. They
are not lesion boundaries, not a segmentation, and not a diagnosis. Boxes the
model itself describes as normal or unremarkable are discarded so that the
overlay does not imply a finding where none was suggested.
"""

from __future__ import annotations

import base64
import io
import json
import re
from typing import Any

from PIL import Image, ImageDraw, ImageFont

MAX_REGIONS = 4
MIN_AREA_FRACTION = 0.002
MAX_AREA_FRACTION = 0.9
MAX_SIDE = 1400

NOTE = (
    "Review regions suggested by the visual model. They are approximate attention "
    "cues, not a lesion boundary, not a segmentation, and not a diagnosis."
)

PALETTE = [
    (239, 68, 68),    # red
    (56, 189, 248),   # sky
    (34, 197, 94),    # green
    (245, 158, 11),   # amber
]

NEGATIVE_PATTERNS = (
    r"^\s*(normal|unremarkable|baseline|no finding|none|no abnormality)\b",
    r"\bwithin normal limits\b",
    r"\bnormal (size|sized|contour|appearance|silhouette|position|calibre|caliber|configuration|limits)\b",
    r"\bunremarkable\b",
    r"\bnot suspicious\b",
    r"\bfor (reference|comparison)\b",
    r"\bbaseline\b",
    r"\bintact\b",
)
_NEGATIVE = re.compile("|".join(NEGATIVE_PATTERNS), re.IGNORECASE)


def extract_json(response: Any) -> Any:
    """Parse a JSON object from a model response that may include prose/fences."""
    if isinstance(response, (dict, list)):
        return response
    if not isinstance(response, str):
        return None
    text = response.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except (ValueError, TypeError):
            return None
    return None


def _numbers(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        numbers = [float(item) for item in value]
    except (TypeError, ValueError):
        return None
    if any(number != number or number in (float("inf"), float("-inf")) for number in numbers):
        return None
    return numbers


def _to_pixels(
    raw: Any, width: int, height: int
) -> tuple[int, int, int, int] | None:
    """Convert a ``[ymin, xmin, ymax, xmax]`` box to pixel ``(x0, y0, x1, y1)``.

    Accepts the Gemini 0-1000 convention as well as 0-1 fractions and absolute
    pixel coordinates.
    """
    numbers = _numbers(raw)
    if numbers is None:
        return None
    ymin, xmin, ymax, xmax = numbers
    upper = max(numbers)
    if upper <= 1.0:
        pass
    elif upper <= 1000.0:
        ymin, xmin, ymax, xmax = (value / 1000.0 for value in numbers)
    elif upper <= max(width, height) * 1.05:
        ymin, ymax = ymin / height, ymax / height
        xmin, xmax = xmin / width, xmax / width
    else:
        ymin, xmin, ymax, xmax = (value / 1000.0 for value in numbers)

    ymin, ymax = sorted((ymin, ymax))
    xmin, xmax = sorted((xmin, xmax))

    x0 = int(round(max(0.0, min(1.0, xmin)) * width))
    x1 = int(round(max(0.0, min(1.0, xmax)) * width))
    y0 = int(round(max(0.0, min(1.0, ymin)) * height))
    y1 = int(round(max(0.0, min(1.0, ymax)) * height))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return x0, y0, x1, y1


def _region_text(region: dict) -> str:
    parts = [
        str(region.get("label", "")),
        str(region.get("note", "")),
        str(region.get("description", "")),
    ]
    return " ".join(part for part in parts if part).strip().lower()


def _is_negative(text: str) -> bool:
    return bool(_NEGATIVE.search(text))


def parse_regions(payload: Any, width: int, height: int) -> list[dict]:
    """Validate and normalise ``review_regions`` from a model response."""
    if not isinstance(payload, dict):
        return []
    raw_regions = payload.get("review_regions")
    if raw_regions is None:
        raw_regions = payload.get("regions")
    if raw_regions is None:
        raw_regions = payload.get("findings")
    if not isinstance(raw_regions, list):
        return []

    regions: list[dict] = []
    image_area = float(width * height)
    for raw in raw_regions:
        if isinstance(raw, str):
            continue
        if not isinstance(raw, dict):
            continue
        box = None
        for key in ("box_2d", "box", "bbox", "bounding_box"):
            box = _to_pixels(raw.get(key), width, height)
            if box is not None:
                break
        if box is None:
            continue

        x0, y0, x1, y1 = box
        area_fraction = ((x1 - x0) * (y1 - y0)) / image_area
        if not (MIN_AREA_FRACTION <= area_fraction <= MAX_AREA_FRACTION):
            continue

        text = _region_text(raw)
        if _is_negative(text):
            continue

        label = str(raw.get("label") or raw.get("description") or "Review region").strip()
        note = str(raw.get("note") or "").strip()
        regions.append(
            {
                "label": label[:80],
                "note": note[:240],
                "box_2d": [y0, x0, y1, x1],
                "box_px": [x0, y0, x1, y1],
                "area_fraction": round(area_fraction, 4),
            }
        )
        if len(regions) >= MAX_REGIONS:
            break
    return regions


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _shorten(text: str, limit: int = 34) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def annotate(image: Image.Image, regions: list[dict]) -> Image.Image:
    """Draw translucent, labelled boxes for validated review regions."""
    base = image.convert("RGBA")
    width, height = base.size
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _font(max(13, min(width, height) // 38))
    stroke = max(3, min(width, height) // 220)

    for index, region in enumerate(regions):
        x0, y0, x1, y1 = region["box_px"]
        color = PALETTE[index % len(PALETTE)]
        draw.rectangle([x0, y0, x1, y1], fill=color + (34,), outline=color + (255,), width=stroke)

        text = f"{index + 1}  {_shorten(region['label'])}"
        try:
            left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        except ValueError:
            left, top, right, bottom = 0, 0, len(text) * 8, 16
        text_w, text_h = right - left, bottom - top
        pad_x, pad_y = max(6, font.size // 2), max(4, font.size // 4)
        chip_w, chip_h = text_w + pad_x * 2, text_h + pad_y * 2
        chip_x = min(max(2, x0), max(2, width - chip_w - 2))
        chip_y = y0 - chip_h - 6
        if chip_y < 2:
            chip_y = min(height - chip_h - 2, y0 + 6)
        draw.rounded_rectangle(
            [chip_x, chip_y, chip_x + chip_w, chip_y + chip_h],
            radius=max(4, chip_h // 4),
            fill=color + (220,),
        )
        draw.text(
            (chip_x + pad_x - left, chip_y + pad_y - top),
            text,
            font=font,
            fill=(255, 255, 255, 255),
        )

    return Image.alpha_composite(base, overlay).convert("RGB")


def encode_image(image: Image.Image, max_side: int = MAX_SIDE) -> str:
    """Encode an image as a data URL, downscaling very large studies."""
    image = image.convert("RGB")
    width, height = image.size
    longest = max(width, height)
    if longest > max_side:
        scale = max_side / longest
        image = image.resize(
            (max(1, int(width * scale)), max(1, int(height * scale))),
            Image.Resampling.LANCZOS,
        )
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return "data:image/png;base64," + encoded


class FindingHighlightAgent:
    """Build an annotated image from the visual model's review regions."""

    def build(self, image: Image.Image, vlm: dict | None) -> dict:
        base = {
            "agent": "FindingHighlightAgent",
            "available": False,
            "regions": [],
        }
        if not isinstance(vlm, dict) or not vlm.get("available"):
            base["note"] = (
                "Region highlighting needs the visual model. Configure GEMINI_API_KEY "
                "and rerun the analysis to see suggested regions."
            )
            return base

        payload = extract_json(vlm.get("response"))
        regions = parse_regions(payload, image.width, image.height)
        if not regions:
            base["available"] = True
            base["source"] = "visual_model_review_regions"
            base["note"] = (
                "The visual model did not flag a specific review region for this image. "
                "That does not mean the image is normal."
            )
            return base

        annotated = annotate(image, regions)
        base.update(
            {
                "available": True,
                "source": "visual_model_review_regions",
                "image": encode_image(annotated),
                "regions": regions,
                "note": NOTE,
            }
        )
        return base
