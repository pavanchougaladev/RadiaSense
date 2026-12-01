from __future__ import annotations

import io
import zipfile

import numpy as np
import pydicom
import pytest
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

from radiasense.volume import VolumeError, analyze_volume, load_volume


def _sphere(shape=(32, 48, 48), value=1.0):
    grid = np.indices(shape)
    center = [(size - 1) / 2 for size in shape]
    radius = min(shape) / 3
    squared = sum((grid[i] - center[i]) ** 2 for i in range(3))
    return np.where(squared <= radius**2, value, 0.0).astype(np.float32)


def test_nifti_volume_round_trip(tmp_path):
    nib = pytest.importorskip("nibabel")
    data = _sphere()
    path = tmp_path / "sphere.nii.gz"
    nib.save(nib.Nifti1Image(data, np.diag([1.0, 1.2, 2.0, 1.0])), path)

    result = analyze_volume("sphere.nii.gz", path.read_bytes(), threshold=0.4, max_dim=48)

    assert result["shape"] == [data.shape[2], data.shape[1], data.shape[0]]
    assert result["spacing_mm"] == [2.0, 1.2, 1.0]
    assert set(result["mpr"]) == {"axial", "coronal", "sagittal"}
    assert result["mesh"]["stats"]["faces"] > 0
    assert result["mpr"]["axial"].startswith("data:image/png;base64,")


def _dicom_series_zip(slices: int = 12, size: int = 48) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for index in range(slices):
            meta = FileMetaDataset()
            meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
            meta.MediaStorageSOPInstanceUID = generate_uid()
            meta.TransferSyntaxUID = ExplicitVRLittleEndian
            dataset = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
            dataset.SOPClassUID = SecondaryCaptureImageStorage
            dataset.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
            dataset.Modality = "CT"
            dataset.Rows = dataset.Columns = size
            dataset.PixelSpacing = [0.8, 0.8]
            dataset.SliceThickness = 2.5
            dataset.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
            dataset.ImagePositionPatient = [0, 0, float(index) * 2.5]
            dataset.InstanceNumber = index + 1
            dataset.RescaleIntercept = -1024
            dataset.RescaleSlope = 1
            dataset.SamplesPerPixel = 1
            dataset.PhotometricInterpretation = "MONOCHROME2"
            dataset.BitsAllocated = 16
            dataset.BitsStored = 16
            dataset.HighBit = 15
            dataset.PixelRepresentation = 0
            plane = np.zeros((size, size), dtype=np.uint16)
            if 3 <= index <= slices - 4:
                plane[16:32, 16:32] = 1800
            dataset.PixelData = plane.tobytes()
            out = io.BytesIO()
            dataset.save_as(out, write_like_original=False)
            archive.writestr(f"slice_{index:03d}.dcm", out.getvalue())
    return buffer.getvalue()


def test_dicom_zip_volume():
    payload = _dicom_series_zip()
    result = analyze_volume("series.zip", payload, threshold=0.3, max_dim=48)

    assert result["modality"] == "CT"
    assert result["shape"] == [12, 48, 48]
    assert result["spacing_mm"] == [2.5, 0.8, 0.8]
    assert result["mesh"]["stats"]["faces"] > 0


def test_rejects_unknown_extension():
    with pytest.raises(VolumeError):
        load_volume("scan.dcm", b"not-a-series")
