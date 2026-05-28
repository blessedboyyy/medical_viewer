from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pydicom


@dataclass
class DicomVolume:
    volume: np.ndarray
    spacing: tuple[float, float, float]
    series_uid: str
    slice_count: int


def _read_metadata(path: Path):
    try:
        ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)

        if not hasattr(ds, "Rows") or not hasattr(ds, "Columns"):
            return None

        return ds

    except Exception:
        return None


def _slice_position(ds) -> float:
    try:
        image_position = np.array(ds.ImagePositionPatient, dtype=float)
        image_orientation = np.array(ds.ImageOrientationPatient, dtype=float)

        row_direction = image_orientation[:3]
        col_direction = image_orientation[3:]
        normal = np.cross(row_direction, col_direction)

        return float(np.dot(image_position, normal))

    except Exception:
        pass

    try:
        return float(ds.SliceLocation)
    except Exception:
        pass

    try:
        return float(ds.InstanceNumber)
    except Exception:
        return 0.0


def _get_spacing(sorted_datasets) -> tuple[float, float, float]:
    first = sorted_datasets[0]

    try:
        pixel_spacing = [float(x) for x in first.PixelSpacing]
        y_spacing = pixel_spacing[0]
        x_spacing = pixel_spacing[1]
    except Exception:
        y_spacing = 1.0
        x_spacing = 1.0

    positions = [_slice_position(ds) for ds in sorted_datasets]

    if len(positions) > 1:
        diffs = np.diff(sorted(positions))
        diffs = np.abs(diffs)
        diffs = diffs[diffs > 1e-6]

        if len(diffs) > 0:
            z_spacing = float(np.median(diffs))
        else:
            z_spacing = 1.0
    else:
        try:
            z_spacing = float(first.SpacingBetweenSlices)
        except Exception:
            try:
                z_spacing = float(first.SliceThickness)
            except Exception:
                z_spacing = 1.0

    return z_spacing, y_spacing, x_spacing


def _pixel_array_in_physical_units(ds) -> np.ndarray:
    array = ds.pixel_array.astype(np.float32)

    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))

    return array * slope + intercept


def load_dicom_series(folder: str, downsample: int = 1) -> DicomVolume:
    folder_path = Path(folder)

    if not folder_path.exists():
        raise FileNotFoundError(f"Folder does not exist: {folder}")

    all_files = [p for p in folder_path.rglob("*") if p.is_file()]

    groups: dict[str, list[Path]] = {}

    for path in all_files:
        ds = _read_metadata(path)

        if ds is None:
            continue

        series_uid = str(getattr(ds, "SeriesInstanceUID", "UNKNOWN_SERIES"))
        groups.setdefault(series_uid, []).append(path)

    if not groups:
        raise ValueError("No DICOM image files found in selected folder.")

    selected_series_uid = max(groups.keys(), key=lambda uid: len(groups[uid]))
    selected_paths = groups[selected_series_uid]

    datasets = []

    for path in selected_paths:
        try:
            ds = pydicom.dcmread(str(path), force=True)

            if not hasattr(ds, "PixelData"):
                continue

            datasets.append(ds)

        except Exception:
            continue

    if not datasets:
        raise ValueError("No readable DICOM slices with pixel data found.")

    datasets.sort(key=_slice_position)

    first_shape = datasets[0].pixel_array.shape

    slices = []

    for ds in datasets:
        array = _pixel_array_in_physical_units(ds)

        if array.shape != first_shape:
            continue

        slices.append(array)

    if not slices:
        raise ValueError("No compatible DICOM slices found.")

    volume = np.stack(slices, axis=0).astype(np.float32)
    spacing = _get_spacing(datasets)

    if downsample > 1:
        volume = volume[::downsample, ::downsample, ::downsample]
        spacing = (
            spacing[0] * downsample,
            spacing[1] * downsample,
            spacing[2] * downsample,
        )

    return DicomVolume(
        volume=volume,
        spacing=spacing,
        series_uid=selected_series_uid,
        slice_count=len(slices),
    )