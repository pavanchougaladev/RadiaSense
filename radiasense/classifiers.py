"""Experimental brain-MRI classifiers.

Inspired by two public projects:

* DA-workshop-101/Alzheimer-Stages-Classification-using-Deep-Learning (MIT):
  probability output, confidence score and Grad-CAM overlay.
* KhalidAlHabbash/Brain-MRI-Cancer-Classification: the 4-layer CNN architecture
  and the glioma / meningioma / no-tumor / pituitary class mapping.

Only the tumor task ships with a supported checkpoint layout. Alzheimer staging
is intentionally left out until weights with a clear licence are available.
These models are research artefacts, not clinical tools.
"""

from __future__ import annotations

import base64
import io
import os
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / "models" / "brain_tumor_cnn.pth"

CLASS_NAMES = ["glioma", "meningioma", "no_tumor", "pituitary"]
CLASS_LABELS = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "no_tumor": "No tumor",
    "pituitary": "Pituitary tumor",
}
CAVEAT = (
    "Experimental classifier trained on a public research dataset. "
    "It is not validated, not a diagnosis, and must not guide clinical care."
)


class BrainTumorCNN(nn.Module):
    """4-layer CNN ported from KhalidAlHabbash/Brain-MRI-Cancer-Classification."""

    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=0)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=0)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=0)
        self.bn4 = nn.BatchNorm2d(128)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=3)
        self.pool2 = nn.MaxPool2d(kernel_size=3, stride=2)
        self.fc1 = nn.Linear(8 * 8 * 128, 512)
        self.fc2 = nn.Linear(512, num_classes)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        x = self.pool2(self.relu(self.bn3(self.conv3(x))))
        x = self.relu(self.bn4(self.conv4(x)))
        x = torch.flatten(x, 1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


def _weights_path() -> Path:
    value = os.getenv("RADIASENSE_BRAIN_MODEL")
    return Path(value) if value else DEFAULT_WEIGHTS


def _load_state(path: Path) -> dict:
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # older torch
        state = torch.load(path, map_location="cpu")
    if isinstance(state, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    if not isinstance(state, dict):
        raise ValueError("checkpoint does not contain a state dict")
    return {k.removeprefix("module."): v for k, v in state.items()}


def _jet_colormap(cam: np.ndarray) -> np.ndarray:
    """Small dependency-free jet-style colormap for a [0, 1] map."""
    r = np.clip(1.5 - np.abs(4.0 * cam - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * cam - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * cam - 1.0), 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)


class BrainMRIClassifier:
    """Lazy, thread-safe tumour classifier with Grad-CAM support."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model: BrainTumorCNN | None = None
        self._error: str | None = None
        self._load_attempted = False
        self._transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def availability(self) -> dict:
        path = _weights_path()
        return {
            "task": "tumor",
            "label": "Brain tumour type",
            "available": path.exists(),
            "weights": str(path),
            "classes": [CLASS_LABELS[name] for name in CLASS_NAMES],
            "note": None if path.exists() else (
                "Tumour weights not installed. Run "
                "`python scripts/fetch_models.py --brain-tumor`."
            ),
        }

    def _ensure_loaded(self) -> None:
        if self._load_attempted:
            return
        self._load_attempted = True
        path = _weights_path()
        if not path.exists():
            self._error = f"Weights not found at {path}"
            return
        try:
            model = BrainTumorCNN(len(CLASS_NAMES))
            model.load_state_dict(_load_state(path))
            model.eval()
            self._model = model
        except Exception as exc:  # noqa: BLE001 - surfaced to the caller
            self._error = f"Could not load weights: {exc}"

    def predict(self, image: Image.Image) -> dict:
        self._ensure_loaded()
        if self._model is None:
            return {
                "agent": "BrainMRIClassificationAgent",
                "task": "tumor",
                "available": False,
                "note": self._error or "Classifier unavailable.",
                "caveat": CAVEAT,
            }

        tensor = self._transform(image.convert("RGB")).unsqueeze(0)
        with self._lock, torch.enable_grad():
            activations: dict[str, torch.Tensor] = {}

            def capture(module, inputs, output):
                output.retain_grad()
                activations["value"] = output

            handle = self._model.conv4.register_forward_hook(capture)
            try:
                logits = self._model(tensor)
                probabilities = torch.softmax(logits, dim=1)[0]
                index = int(torch.argmax(probabilities))
                self._model.zero_grad()
                logits[0, index].backward()
                act_full = activations["value"]
                act = act_full[0]
                grad = act_full.grad[0]
                weights = grad.mean(dim=(1, 2))
                cam = torch.relu((weights[:, None, None] * act).sum(dim=0))
                cam = cam.detach()
                cam = torch.nn.functional.interpolate(
                    cam[None, None], size=(224, 224), mode="bilinear", align_corners=False
                )[0, 0].cpu().numpy()
                if cam.max() > 0:
                    cam = cam / cam.max()
                heat = _jet_colormap(cam)
            finally:
                handle.remove()

        base = np.asarray(image.convert("RGB").resize((224, 224)), dtype=np.float32) / 255.0
        overlay = np.clip(0.55 * base + 0.45 * heat, 0.0, 1.0)
        buffer = io.BytesIO()
        Image.fromarray((overlay * 255).astype(np.uint8)).save(buffer, format="PNG")
        gradcam = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")

        probs = probabilities.detach().cpu().numpy().tolist()
        name = CLASS_NAMES[index]
        return {
            "agent": "BrainMRIClassificationAgent",
            "task": "tumor",
            "available": True,
            "model": _weights_path().name,
            "predicted_class": name,
            "predicted_label": CLASS_LABELS[name],
            "confidence": float(probs[index]),
            "probabilities": [
                {"class": key, "label": CLASS_LABELS[key], "probability": float(value)}
                for key, value in zip(CLASS_NAMES, probs)
            ],
            "gradcam": gradcam,
            "caveat": CAVEAT,
        }


_classifier = BrainMRIClassifier()


def get_brain_classifier() -> BrainMRIClassifier:
    return _classifier


def classify_brain_mri(image: Image.Image, task: str = "tumor") -> dict:
    if task != "tumor":
        return {
            "agent": "BrainMRIClassificationAgent",
            "task": task,
            "available": False,
            "note": "Only the tumour-type task is available in this build.",
            "caveat": CAVEAT,
        }
    return _classifier.predict(image)
