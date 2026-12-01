from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

import radiasense.enhance as enhance
from radiasense.enhance import EnhancementAgent, assess_quality, enhance_image


def _low_quality_image(seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    base = np.full((160, 160), 120, dtype=np.float32)
    base[40:120, 40:120] += 20
    noisy = np.clip(base + rng.normal(0, 16, base.shape), 0, 255)
    return Image.fromarray(noisy.astype("uint8")).convert("RGB")


def _high_quality_image() -> Image.Image:
    yy, xx = np.mgrid[0:512, 0:512]
    checker = (((xx // 32 + yy // 32) % 2) * 255).astype("uint8")
    return Image.fromarray(np.dstack([checker, checker, checker])).convert("RGB")


def _quality(low_quality: bool) -> dict:
    return {
        "low_quality": low_quality,
        "reasons": ["low resolution"] if low_quality else [],
        "score": 40 if low_quality else 98,
    }


def test_assess_quality_flags_low_resolution_noise_and_contrast():
    quality = assess_quality(_low_quality_image())

    assert quality["low_quality"] is True
    assert quality["short_side"] == 160
    assert "low resolution" in quality["reasons"]
    assert "visible noise" in quality["reasons"]


def test_assess_quality_accepts_a_clean_image():
    quality = assess_quality(_high_quality_image())

    assert quality["low_quality"] is False
    assert quality["reasons"] == []


def test_process_applies_resift_to_low_quality_upload():
    image = _low_quality_image()
    enhanced, info = EnhancementAgent().process(image, enabled=True)

    assert info["agent"] == "ImageEnhancementAgent"
    assert info["algorithm"] == "ResSIFT"
    assert info["applied"] is True
    assert info["operations"]
    assert "denoise" in " ".join(info["operations"]).lower()
    assert "resampling" in " ".join(info["operations"]).lower()

    # The short side is lifted to the working resolution and quality improves.
    assert min(enhanced.size) >= enhance.TARGET_MIN_SIDE
    assert enhanced.mode == "RGB"
    assert info["quality_after"]["score"] > info["quality_before"]["score"]
    assert info["image"].startswith("data:image/png;base64,")


def test_process_skips_clean_images():
    image = _high_quality_image()
    result, info = EnhancementAgent().process(image, enabled=True)

    assert result is image
    assert info["applied"] is False
    assert info["operations"] == []
    assert "quality check passed" in info["note"].lower()


def test_process_respects_disabled_flag():
    image = _low_quality_image()
    result, info = EnhancementAgent().process(image, enabled=False)

    assert result is image
    assert info["enabled"] is False
    assert info["applied"] is False
    assert "disabled" in info["note"].lower()


def test_process_falls_back_to_original_on_error(monkeypatch: pytest.MonkeyPatch):
    image = _low_quality_image()
    monkeypatch.setattr(enhance, "assess_quality", lambda _image: _quality(True))
    monkeypatch.setattr(
        enhance, "enhance_image", lambda _image: (_ for _ in ()).throw(RuntimeError("boom"))
    )

    result, info = EnhancementAgent().process(image, enabled=True)

    assert result is image
    assert info["applied"] is False
    assert info["error"] == "boom"
    assert "original image was used" in info["note"]


def test_enhance_image_returns_rgb_output():
    enhanced, operations = enhance_image(_low_quality_image())

    assert enhanced.mode == "RGB"
    assert min(enhanced.size) >= enhance.TARGET_MIN_SIDE
    assert operations
