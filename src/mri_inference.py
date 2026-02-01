"""Utility functions to analyze cardiac MRI slices for failure risk."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, Tuple

import h5py
import numpy as np
from PIL import Image


SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
SUPPORTED_HDF_EXTS = {".h5", ".hdf", ".hdf5"}
SUPPORTED_EXTS = SUPPORTED_IMAGE_EXTS | SUPPORTED_HDF_EXTS


class MRIProcessingError(ValueError):
    """Raised when an MRI file cannot be interpreted."""


def analyze_mri_upload(file_storage) -> Dict[str, Any]:
    """
    Analyze an uploaded MRI slice/volume and return an estimated failure score.

    Args:
        file_storage: Flask FileStorage-like object.

    Returns:
        Dict with failure percentage, risk level, confidence, and insights.
    """

    if file_storage is None:
        raise MRIProcessingError("No file supplied for analysis.")

    filename = (file_storage.filename or "upload").strip()
    if not filename:
        raise MRIProcessingError("Filename missing. Please re-upload the MRI file.")

    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTS:
        raise MRIProcessingError(
            "Unsupported file type. Please upload .h5/.hdf5 or standard image files (PNG/JPG/BMP/TIFF)."
        )

    image_array, meta = _load_array_from_file(file_storage, extension)
    normalized = _normalize_image(image_array)
    metrics = _compute_intensity_metrics(normalized)

    failure_score = _score_failure_probability(metrics, meta)
    risk_level = _risk_bucket(failure_score)
    confidence = _confidence_score(meta)

    return {
        "failure_percentage": round(failure_score * 100, 2),
        "risk_level": risk_level,
        "confidence": round(confidence * 100, 2),
        "insights": {
            "mean_intensity": round(metrics["mean_intensity"], 3),
            "intensity_std": round(metrics["std_intensity"], 3),
            "activity_ratio": round(metrics["active_ratio"], 3),
            "edge_strength": round(metrics["edge_strength"], 3),
            "scar_ratio": None if meta["scar_ratio"] is None else round(meta["scar_ratio"], 3),
            "structure_ratio": None if meta["structure_ratio"] is None else round(meta["structure_ratio"], 3),
        },
        "summary": _build_summary_text(risk_level, failure_score, meta),
    }


def _load_array_from_file(file_storage, extension: str) -> Tuple[np.ndarray, Dict[str, float | None]]:
    """Load the MRI data into a 2D float32 array."""

    file_storage.stream.seek(0)
    raw_bytes = io.BytesIO(file_storage.read())
    file_storage.stream.seek(0)

    if extension in SUPPORTED_IMAGE_EXTS:
        image = Image.open(raw_bytes).convert("L")
        array = np.asarray(image, dtype=np.float32)
        return array, {"scar_ratio": None, "structure_ratio": None}

    if extension in SUPPORTED_HDF_EXTS:
        with h5py.File(raw_bytes, "r") as h5_file:
            dataset_name = "image"
            if dataset_name not in h5_file:
                dataset_name = next(iter(h5_file.keys()))

            array = np.array(h5_file[dataset_name][()], dtype=np.float32)
            scar_ratio = _safe_ratio(h5_file.get("scribble"))
            structure_ratio = _safe_ratio(h5_file.get("label"))

    else:
        raise MRIProcessingError("Unsupported MRI file format.")

    if array.ndim > 2:
        # Collapse volumes by taking the middle slice to keep computation fast.
        mid_index = array.shape[0] // 2
        array = array[mid_index]

    if array.ndim != 2:
        raise MRIProcessingError("Unable to convert MRI into a 2D slice for analysis.")

    return array, {"scar_ratio": scar_ratio, "structure_ratio": structure_ratio}


def _safe_ratio(dataset) -> float | None:
    if dataset is None:
        return None
    data = np.asarray(dataset[()])
    if data.size == 0:
        return None
    return float(np.count_nonzero(data) / data.size)


def _normalize_image(image: np.ndarray) -> np.ndarray:
    image = np.nan_to_num(image.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    image = image - image.min()
    max_val = image.max()
    if max_val > 0:
        image /= max_val
    return image


def _compute_intensity_metrics(image: np.ndarray) -> Dict[str, float]:
    mean_intensity = float(image.mean())
    std_intensity = float(image.std())
    active_ratio = float(np.count_nonzero(image > 0.2) / image.size)

    grad_y, grad_x = np.gradient(image)
    edge_strength = float(np.mean(np.abs(grad_x)) + np.mean(np.abs(grad_y))) / 2.0

    return {
        "mean_intensity": mean_intensity,
        "std_intensity": std_intensity,
        "active_ratio": active_ratio,
        "edge_strength": edge_strength,
    }


def _score_failure_probability(metrics: Dict[str, float], meta: Dict[str, float | None]) -> float:
    score = (
        0.35 * metrics["mean_intensity"]
        + 0.25 * metrics["active_ratio"]
        + 0.2 * metrics["edge_strength"]
        + 0.2 * (1.0 - metrics["std_intensity"])
    )

    if meta["scar_ratio"] is not None:
        score = 0.5 * score + 0.5 * min(meta["scar_ratio"] * 1.3, 1.0)

    if meta["structure_ratio"] is not None:
        score += 0.1 * max(0.0, 0.4 - meta["structure_ratio"])

    return float(np.clip(score, 0.0, 1.0))


def _confidence_score(meta: Dict[str, float | None]) -> float:
    confidence = 0.55
    if meta["structure_ratio"] is not None:
        confidence += 0.2
    if meta["scar_ratio"] is not None:
        confidence += 0.2
    return min(confidence, 0.95)


def _risk_bucket(score: float) -> str:
    if score < 0.33:
        return "Low Risk"
    if score < 0.66:
        return "Medium Risk"
    return "High Risk"


def _build_summary_text(risk_level: str, score: float, meta: Dict[str, float | None]) -> str:
    parts = [
        f"Failure likelihood estimated at {round(score * 100, 1)}%, indicating {risk_level.lower()}."
    ]
    if meta["scar_ratio"] is not None:
        parts.append(f"Scribble mask suggests {round(meta['scar_ratio'] * 100, 1)}% scarred tissue.")
    if meta["structure_ratio"] is not None:
        parts.append(f"Functional myocardium occupies {round(meta['structure_ratio'] * 100, 1)}% of the slice.")
    return " ".join(parts)
