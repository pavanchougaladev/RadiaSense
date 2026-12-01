from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from radiasense.classifiers import BrainMRIClassifier, _weights_path


def test_missing_weights_returns_unavailable(monkeypatch, tmp_path):
    monkeypatch.setenv("RADIASENSE_BRAIN_MODEL", str(tmp_path / "missing.pth"))
    result = BrainMRIClassifier().predict(Image.new("RGB", (224, 224)))

    assert result["available"] is False
    assert "note" in result


@pytest.mark.skipif(not _weights_path().exists(), reason="brain tumour weights not installed")
def test_prediction_shape_and_gradcam():
    image = Image.fromarray(
        np.random.default_rng(0).integers(0, 255, (128, 128, 3), dtype=np.uint8)
    )
    result = BrainMRIClassifier().predict(image)

    assert result["available"] is True
    assert result["predicted_label"] in {
        "Glioma", "Meningioma", "No tumor", "Pituitary tumor"
    }
    probabilities = [item["probability"] for item in result["probabilities"]]
    assert len(probabilities) == 4
    assert abs(sum(probabilities) - 1.0) < 1e-4
    assert result["gradcam"].startswith("data:image/png;base64,")
