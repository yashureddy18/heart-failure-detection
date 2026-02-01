"""Utilities for preparing the ACDC MRI dataset for classification."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import h5py
import numpy as np
from PIL import Image
from torch.utils.data import Dataset


@dataclass
class MRIConfig:
    """Configuration describing how to interpret the MRI volumes."""

    volumes_dir: Path
    lv_label: int = 3
    ef_threshold: float = 0.4

    def validate(self) -> None:
        if not self.volumes_dir.exists():
            raise FileNotFoundError(f"MRI volumes directory not found: {self.volumes_dir}")


def _parse_patient_id(path: Path) -> str:
    if "_frame" in path.stem:
        return path.stem.split("_frame")[0]
    return path.stem


def _load_lv_volume(path: Path, lv_label: int) -> float:
    with h5py.File(path, "r") as f:
        label = f["label"][()]
    return float((label == lv_label).sum())


def _normalize_slice(slice_2d: np.ndarray) -> Image.Image:
    arr = slice_2d.astype(np.float32)
    arr -= arr.min()
    max_val = arr.max()
    if max_val > 0:
        arr /= max_val
    return Image.fromarray((arr * 255).clip(0, 255).astype(np.uint8)).convert("RGB")


def build_slice_samples(config: MRIConfig) -> Tuple[List[Dict], List[Dict]]:
    """Generate slice-level samples and patient-level EF summaries."""

    config.validate()
    volume_paths = sorted(Path(config.volumes_dir).glob("*.h5"))
    if not volume_paths:
        raise RuntimeError("No MRI volume files found.")

    patients: Dict[str, Dict[str, List[Path]]] = {}
    for path in volume_paths:
        patient_id = _parse_patient_id(path)
        patients.setdefault(patient_id, {"frames": []})["frames"].append(path)

    samples: List[Dict] = []
    summaries: List[Dict] = []

    for patient_id, record in patients.items():
        frame_infos: List[Tuple[Path, float]] = []
        for frame_path in record["frames"]:
            volume = _load_lv_volume(frame_path, config.lv_label)
            frame_infos.append((frame_path, volume))

        if not frame_infos:
            continue

        ed_path, ed_volume = max(frame_infos, key=lambda item: item[1])
        es_path, es_volume = min(frame_infos, key=lambda item: item[1])
        ef = 0.0 if ed_volume == 0 else float(np.clip((ed_volume - es_volume) / ed_volume, 0.0, 1.0))
        label = 1 if ef < config.ef_threshold else 0

        summaries.append(
            {
                "patient_id": patient_id,
                "ef": ef,
                "label": label,
                "ed_volume": ed_volume,
                "es_volume": es_volume,
                "num_frames": len(frame_infos),
            }
        )

        for frame_path, _ in frame_infos:
            with h5py.File(frame_path, "r") as f:
                image_volume = f["image"][()]
            for slice_idx in range(image_volume.shape[0]):
                samples.append(
                    {
                        "path": frame_path,
                        "slice_index": slice_idx,
                        "patient_id": patient_id,
                        "label": label,
                        "ef": ef,
                    }
                )

    return samples, summaries


def split_by_patient(samples: Sequence[Dict], train_split: float, seed: int = 42) -> Tuple[List[Dict], List[Dict]]:
    """Split slice samples by patient ID to avoid leakage."""

    patient_ids = sorted({sample["patient_id"] for sample in samples})
    rng = random.Random(seed)
    rng.shuffle(patient_ids)
    cutoff = max(1, int(len(patient_ids) * train_split))
    train_ids = set(patient_ids[:cutoff])

    train_samples = [sample for sample in samples if sample["patient_id"] in train_ids]
    val_samples = [sample for sample in samples if sample["patient_id"] not in train_ids]
    if not train_samples or not val_samples:
        raise RuntimeError("Train/val split failed; adjust train_split ratio.")
    return train_samples, val_samples


class MRISliceDataset(Dataset):
    """PyTorch Dataset that loads MRI slices on demand."""

    def __init__(self, samples: Sequence[Dict], transform=None) -> None:
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):  # type: ignore[override]
        sample = self.samples[idx]
        with h5py.File(sample["path"], "r") as f:
            image_volume = f["image"][()]
        slice_2d = image_volume[sample["slice_index"]]
        image = _normalize_slice(slice_2d)
        if self.transform:
            image = self.transform(image)
        label = int(sample["label"])
        return image, label
