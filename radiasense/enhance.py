"""Quality-gated image enhancement for low-quality uploads.

RadiaSense exposes this as the **ResSIFT** preprocessing profile: light
denoising, Lanczos resampling, adaptive contrast normalisation (CLAHE) and a
residual unsharp mask. Everything runs locally and deterministically.

Important: "ResSIFT" is a RadiaSense profile name, not a published
super-resolution algorithm. The nearest published method with a similar name is
ResShift (diffusion-based SR), which is not bundled here. This pipeline
interpolates and sharpens existing pixels; it does not hallucinate new detail
and cannot add diagnostic information. Always review the original image.
"""

from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage

TARGET_MIN_SIDE = 512
MAX_SIDE = 1600
MIN_SOURCE_SIDE = 320
BLUR_THRESHOLD = 0.00015
CONTRAST_THRESHOLD = 0.12
NOISE_THRESHOLD = 0.025
MAX_PREVIEW_SIDE = 1400

ALGORITHM = "ResSIFT"
ALGORITHM_LABEL = "ResSIFT adaptive residual enhancement"

NOTE = (
    "Enhancement interpolates and sharpens existing pixels. It does not add "
    "diagnostic information and may introduce artefacts; review the original image."
)


def _grayscale(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("L"), dtype=np.float32) / 255.0


def assess_quality(image: Image.Image) -> dict:
    """Return heuristic, no-reference quality metrics for an uploaded image."""
    rgb = image.convert("RGB")
    width, height = rgb.size
    gray = _grayscale(rgb)

    laplacian = ndimage.laplace(gray)
    sharpness = float(laplacian.var())
    low, high = np.percentile(gray, [5, 95])
    contrast = float(high - low)
    spread = float(gray.std())
    high_pass = gray - ndimage.gaussian_filter(gray, 1.0)
    noise = float(1.4826 * np.median(np.abs(high_pass - np.median(high_pass))))
    histogram, _ = np.histogram(gray, bins=256, range=(0.0, 1.0))
    probabilities = histogram[histogram > 0] / max(1, histogram.sum())
    entropy = float(-(probabilities * np.log2(probabilities)).sum())

    reasons: list[str] = []
    short_side = min(width, height)
    if short_side < MIN_SOURCE_SIDE:
        reasons.append("low resolution")
    elif sharpness < BLUR_THRESHOLD:
        reasons.append("soft focus / low detail")
    if spread < CONTRAST_THRESHOLD:
        reasons.append("low contrast")
    if noise > NOISE_THRESHOLD:
        reasons.append("visible noise")

    resolution_score = min(1.0, short_side / 512.0)
    sharpness_score = min(1.0, sharpness / 0.002)
    contrast_score = min(1.0, spread / 0.25)
    noise_score = max(0.0, 1.0 - noise / 0.05)
    score = 100 * (
        0.40 * resolution_score
        + 0.25 * sharpness_score
        + 0.20 * contrast_score
        + 0.15 * noise_score
    )

    return {
        "width": int(width),
        "height": int(height),
        "short_side": int(short_side),
        "sharpness": round(sharpness, 5),
        "contrast": round(contrast, 3),
        "spread": round(spread, 3),
        "noise": round(noise, 4),
        "entropy": round(entropy, 2),
        "score": int(round(score)),
        "reasons": reasons,
        "low_quality": bool(reasons),
    }


def _denoise(image: Image.Image) -> Image.Image:
    array = ndimage.median_filter(np.asarray(image, dtype=np.uint8), size=(3, 3, 1))
    return Image.fromarray(array)


def _clahe(image: Image.Image) -> Image.Image:
    try:
        from skimage.exposure import equalize_adapthist
    except ImportError:  # pragma: no cover - scikit-image is a declared extra
        return image

    array = np.asarray(image, dtype=np.float32) / 255.0
    luma = (
        0.2126 * array[:, :, 0]
        + 0.7152 * array[:, :, 1]
        + 0.0722 * array[:, :, 2]
    )
    equalised = equalize_adapthist(luma, clip_limit=0.012).astype(np.float32)
    blended = 0.6 * equalised + 0.4 * luma
    ratio = np.clip((blended + 1e-3) / (luma + 1e-3), 0.5, 2.0)
    adjusted = np.clip(array * ratio[:, :, None], 0.0, 1.0)
    return Image.fromarray((adjusted * 255.0).astype(np.uint8))


def enhance_image(image: Image.Image) -> tuple[Image.Image, list[str]]:
    """Apply the ResSIFT profile and return the enhanced image plus operations."""
    rgb = image.convert("RGB")
    width, height = rgb.size
    before = assess_quality(rgb)
    operations: list[str] = []

    if "visible noise" in before["reasons"]:
        rgb = _denoise(rgb)
        operations.append("3×3 median denoise")

    scale = max(1.0, TARGET_MIN_SIDE / max(1, min(width, height)))
    scale = min(scale, MAX_SIDE / max(1, max(width, height)))
    if scale > 1.01:
        rgb = rgb.resize(
            (max(1, round(width * scale)), max(1, round(height * scale))),
            Image.Resampling.LANCZOS,
        )
        operations.append(f"Lanczos {scale:.1f}× resampling")

    if before["spread"] < 0.18:
        rgb = _clahe(rgb)
        operations.append("adaptive contrast (CLAHE)")

    if before["sharpness"] < 0.003 or scale > 1.01:
        rgb = rgb.filter(ImageFilter.UnsharpMask(radius=1.5, percent=95, threshold=3))
        operations.append("residual unsharp sharpening")

    return rgb, operations


def _data_url(image: Image.Image, max_side: int = MAX_PREVIEW_SIDE) -> str:
    image = image.convert("RGB")
    width, height = image.size
    longest = max(width, height)
    if longest > max_side:
        factor = max_side / longest
        image = image.resize(
            (max(1, round(width * factor)), max(1, round(height * factor))),
            Image.Resampling.LANCZOS,
        )
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return "data:image/png;base64," + encoded


class EnhancementAgent:
    """Decide whether an upload needs enhancement and run the ResSIFT profile."""

    def process(
        self, image: Image.Image, enabled: bool = True
    ) -> tuple[Image.Image, dict]:
        before = assess_quality(image)
        info: dict = {
            "agent": "ImageEnhancementAgent",
            "algorithm": ALGORITHM,
            "algorithm_label": ALGORITHM_LABEL,
            "enabled": bool(enabled),
            "applied": False,
            "quality_before": before,
            "quality_after": before,
            "operations": [],
            "note": NOTE,
        }

        if not enabled:
            info["note"] = "Enhancement is disabled for this run."
            return image, info
        if not before["low_quality"]:
            info["note"] = "Quality check passed; enhancement was not applied."
            return image, info

        try:
            enhanced, operations = enhance_image(image)
        except Exception as exc:  # noqa: BLE001 - surfaced to the caller
            info["error"] = str(exc)
            info["note"] = "Enhancement failed; the original image was used."
            return image, info

        info.update(
            {
                "applied": True,
                "quality_after": assess_quality(enhanced),
                "operations": operations,
                "image": _data_url(enhanced),
            }
        )
        return enhanced, info
