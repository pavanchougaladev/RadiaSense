"""DICOM / NIfTI volume inspection and 3D surface preview.

Inspired by Anato3D (DICOM -> volume -> surface). This is a deliberately small
subset: load a series or volume, window it, show orthogonal slices and extract
one isosurface for interactive viewing. It does **not** segment organs, produce
watertight clinical meshes, or measure anatomy.

Everything runs locally in the dashboard process. No patient data leaves the
machine unless the caller explicitly posts it to the API.
"""

from __future__ import annotations

import base64
import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


class VolumeError(ValueError):
    """Raised when a volume cannot be loaded or rendered."""


@dataclass
class Volume:
    data: np.ndarray  # (z, y, x), float32
    spacing_mm: tuple[float, float, float]  # (z, y, x)
    modality: str
    source: str


def _png_b64(array: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(array)).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _normalise(data: np.ndarray, high_percentile: float) -> np.ndarray:
    low = float(np.percentile(data, 1))
    high = float(np.percentile(data, high_percentile))
    if high <= low:
        high = low + 1.0
    return np.clip((data - low) / (high - low), 0.0, 1.0)


def _read_dicom_zip(payload: bytes, filename: str) -> Volume:
    import pydicom
    from pydicom.errors import InvalidDicomError

    try:
        archive = zipfile.ZipFile(io.BytesIO(payload))
    except zipfile.BadZipFile as exc:
        raise VolumeError("The uploaded ZIP archive could not be opened.") from exc

    slices: list[tuple[str, object]] = []
    with archive:
        infos = [info for info in archive.infolist() if not info.is_dir()]
        if len(infos) > 4000:
            raise VolumeError("The archive contains too many files for a series preview.")
        if sum(info.file_size for info in infos) > 1_500_000_000:
            raise VolumeError("The uncompressed archive is too large for a preview.")
        for info in infos:
            name = info.filename
            try:
                dataset = pydicom.dcmread(io.BytesIO(archive.read(name)), force=False)
            except (InvalidDicomError, OSError, ValueError):
                continue
            if not hasattr(dataset, "PixelData"):
                continue
            if not hasattr(dataset, "Rows") or not hasattr(dataset, "Columns"):
                continue
            slices.append((name, dataset))

    if len(slices) < 2:
        raise VolumeError("No DICOM image series found. Upload a ZIP containing the full series.")

    def projection(item: tuple[str, object]) -> float | None:
        name, dataset = item
        orientation = getattr(dataset, "ImageOrientationPatient", None)
        position = getattr(dataset, "ImagePositionPatient", None)
        if orientation is not None and position is not None and len(orientation) == 6 and len(position) == 3:
            row = np.asarray(orientation[:3], dtype=float)
            column = np.asarray(orientation[3:], dtype=float)
            normal = np.cross(row, column)
            norm = float(np.linalg.norm(normal))
            if norm > 1e-6:
                return float(np.dot(np.asarray(position, dtype=float), normal / norm))
        instance = getattr(dataset, "InstanceNumber", None)
        if instance is not None:
            try:
                return float(instance)
            except (TypeError, ValueError):
                return None
        return None

    projections = [projection(item) for item in slices]
    if any(value is None for value in projections):
        slices.sort(key=lambda item: str(item[0]))
    else:
        order = np.argsort(np.asarray(projections, dtype=float))
        slices = [slices[int(index)] for index in order]

    reference = slices[0][1]
    expected = (int(reference.Rows), int(reference.Columns))
    arrays: list[np.ndarray] = []
    positions: list[float] = []
    for name, dataset in slices:
        if (int(dataset.Rows), int(dataset.Columns)) != expected:
            continue
        try:
            pixels = dataset.pixel_array
        except Exception:  # noqa: BLE001 - unsupported transfer syntax
            continue
        slope = float(getattr(dataset, "RescaleSlope", 1.0) or 1.0)
        intercept = float(getattr(dataset, "RescaleIntercept", 0.0) or 0.0)
        arrays.append(pixels.astype(np.float32) * slope + intercept)
        value = projection((name, dataset))
        if value is not None:
            positions.append(value)

    if len(arrays) < 2:
        raise VolumeError("The series contains fewer than two compatible slices.")

    data = np.stack(arrays, axis=0)
    pixel_spacing = getattr(reference, "PixelSpacing", None) or [1.0, 1.0]
    dy = float(pixel_spacing[0])
    dx = float(pixel_spacing[1])
    if len(positions) == len(arrays) and len(positions) > 1:
        steps = np.abs(np.diff(np.sort(np.asarray(positions, dtype=float))))
        dz = float(np.median(steps)) if len(steps) else 1.0
    else:
        dz = float(getattr(reference, "SliceThickness", 1.0) or 1.0)
    if dz <= 0:
        dz = 1.0

    modality = str(getattr(reference, "Modality", "CT") or "CT").upper()
    return Volume(data=data, spacing_mm=(dz, dy, dx), modality=modality, source=filename)


def _read_nifti(payload: bytes, filename: str) -> Volume:
    try:
        import nibabel as nib
    except ImportError as exc:  # pragma: no cover - dependency hint
        raise VolumeError("NIfTI support requires `nibabel`.") from exc

    import os
    import tempfile

    suffix = ".nii.gz" if filename.lower().endswith(".gz") else ".nii"
    handle, path = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(payload)
        image = nib.load(path)
        data = image.get_fdata(dtype=np.float32)
        zooms = image.header.get_zooms()[:3]
    except Exception as exc:  # noqa: BLE001 - third-party parser
        raise VolumeError(f"Could not read the NIfTI volume: {exc}") from exc
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass

    if data.ndim == 4:
        data = data[..., 0]
    if data.ndim != 3:
        raise VolumeError("Only 3D NIfTI volumes are supported.")

    # NIfTI is commonly (x, y, z); the viewer expects (z, y, x).
    data = np.transpose(data, (2, 1, 0))
    spacing = (float(zooms[2]), float(zooms[1]), float(zooms[0]))
    modality = "MR" if ("mr" in filename.lower() or "t1" in filename.lower()) else "CT"
    return Volume(data=data, spacing_mm=spacing, modality=modality, source=filename)


def load_volume(filename: str, payload: bytes) -> Volume:
    lower = filename.lower()
    if lower.endswith(".zip"):
        return _read_dicom_zip(payload, filename)
    if lower.endswith(".nii") or lower.endswith(".nii.gz"):
        return _read_nifti(payload, filename)
    if lower.endswith(".dcm"):
        raise VolumeError("Upload the whole series as a ZIP, not a single DICOM file.")
    raise VolumeError("Use a DICOM series ZIP (.zip) or a NIfTI volume (.nii / .nii.gz).")


def mpr_images(data: np.ndarray, high_percentile: float) -> dict[str, str]:
    normalised = _normalise(data, high_percentile)
    z, y, x = normalised.shape
    axial = (normalised[z // 2] * 255).astype(np.uint8)
    coronal = (np.rot90(normalised[:, y // 2, :]) * 255).astype(np.uint8)
    sagittal = (np.rot90(normalised[:, :, x // 2]) * 255).astype(np.uint8)
    return {
        "axial": _png_b64(axial),
        "coronal": _png_b64(coronal),
        "sagittal": _png_b64(sagittal),
    }


def build_surface(
    data: np.ndarray,
    spacing_mm: tuple[float, float, float],
    threshold: float = 0.5,
    max_dim: int = 80,
    high_percentile: float = 99.0,
) -> dict:
    from scipy import ndimage
    from skimage import measure

    normalised = _normalise(data, high_percentile)
    step = max(1, int(np.ceil(max(normalised.shape) / max_dim)))
    volume = normalised[::step, ::step, ::step]
    if min(volume.shape) < 2:
        raise VolumeError("The volume is too small to extract a surface.")

    smoothed = ndimage.gaussian_filter(volume, sigma=0.8)
    level = float(np.clip(threshold, 0.02, 0.98))
    if not (float(smoothed.min()) < level < float(smoothed.max())):
        raise VolumeError("No surface at this threshold. Move the slider toward brighter tissue.")

    spacing = tuple(value * step for value in spacing_mm)
    vertices, faces, _normals, _values = measure.marching_cubes(
        smoothed, level=level, spacing=spacing
    )
    if len(faces) == 0:
        raise VolumeError("No surface triangles were generated at this threshold.")

    return {
        "vertices": vertices.astype(np.float32).tolist(),
        "faces": faces.astype(np.int32).tolist(),
        "stats": {
            "vertices": int(len(vertices)),
            "faces": int(len(faces)),
            "downsample": int(step),
            "threshold": level,
            "shape": [int(v) for v in volume.shape],
        },
    }


def mesh_figure(mesh: dict):
    import plotly.graph_objects as go

    vertices = np.asarray(mesh["vertices"], dtype=float)
    faces = np.asarray(mesh["faces"], dtype=int)
    figure = go.Figure(
        data=[
            go.Mesh3d(
                x=vertices[:, 2],
                y=vertices[:, 1],
                z=vertices[:, 0],
                i=faces[:, 0],
                j=faces[:, 1],
                k=faces[:, 2],
                color="#38bdf8",
                opacity=0.85,
                flatshading=True,
                lighting={"ambient": 0.45, "diffuse": 0.7, "specular": 0.15},
            )
        ]
    )
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        scene={
            "aspectmode": "data",
            "xaxis_title": "x (mm)",
            "yaxis_title": "y (mm)",
            "zaxis_title": "z (mm)",
            "xaxis": {"backgroundcolor": "rgba(0,0,0,0)"},
            "yaxis": {"backgroundcolor": "rgba(0,0,0,0)"},
            "zaxis": {"backgroundcolor": "rgba(0,0,0,0)"},
        },
    )
    return figure


def analyze_volume(
    filename: str,
    payload: bytes,
    threshold: float = 0.5,
    max_dim: int = 80,
    high_percentile: float = 99.0,
) -> dict:
    volume = load_volume(filename, payload)
    mesh = build_surface(
        volume.data,
        volume.spacing_mm,
        threshold=threshold,
        max_dim=max_dim,
        high_percentile=high_percentile,
    )
    z, y, x = volume.data.shape
    return {
        "source": str(Path(filename).name),
        "modality": volume.modality,
        "shape": [int(z), int(y), int(x)],
        "spacing_mm": [round(float(value), 3) for value in volume.spacing_mm],
        "mpr": mpr_images(volume.data, high_percentile),
        "mesh": mesh,
        "note": (
            "Isosurface preview only. No organ segmentation, no clinical measurements, "
            "and no watertight-mesh guarantee."
        ),
    }
