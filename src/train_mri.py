"""Training pipeline for MRI-based heart failure classification."""

from __future__ import annotations

import argparse
import json
import math
import time
import typing as t
from pathlib import Path
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from torch.utils.data import DataLoader
from torchvision import models, transforms

from .mri_dataset import MRIConfig, MRISliceDataset, build_slice_samples, split_by_patient

SUPPORTED_BACKBONES = {
    "resnet18",
    "vgg16",
    "mobilenet_v3_large",
    "inception_v3",
    "efficientnet_b0",
}

BACKBONE_ALIASES = {
    "resnet": "resnet18",
    "resmit": "resnet18",
    "mobilenet": "mobilenet_v3_large",
    "moblem": "mobilenet_v3_large",
    "inception": "inception_v3",
    "inciption": "inception_v3",
    "efficientnet": "efficientnet_b0",
    "cffici": "efficientnet_b0",
}

DEFAULT_IMAGE_SIZES = {
    "resnet18": 224,
    "vgg16": 224,
    "mobilenet_v3_large": 224,
    "efficientnet_b0": 224,
    "inception_v3": 299,
}

GRADCAM_TARGETS = {
    "resnet18": "layer4",
    "vgg16": "features.28",
    "mobilenet_v3_large": "features.11",
    "inception_v3": "Mixed_7c",
    "efficientnet_b0": "features.6",
}


def resolve_backbone_name(name: str) -> str:
    key = name.lower()
    resolved = BACKBONE_ALIASES.get(key, key)
    if resolved not in SUPPORTED_BACKBONES:
        raise ValueError(
            f"Backbone '{name}' is not supported. Expected one of: "
            f"{', '.join(sorted(SUPPORTED_BACKBONES))}"
        )
    return resolved


def get_backbone_image_size(backbone: str, training_cfg: t.Dict) -> int:
    overrides: t.Dict[str, int] = training_cfg.get("image_size_overrides", {})
    if backbone in overrides:
        return int(overrides[backbone])
    return int(DEFAULT_IMAGE_SIZES.get(backbone, training_cfg.get("image_size", 224)))


def update_backbone_summary(summary_path: Path, entry: t.Dict[str, t.Any]) -> None:
    data: t.List[t.Dict[str, t.Any]] = []
    if summary_path.exists():
        try:
            with summary_path.open("r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, list):
                    data = loaded
        except json.JSONDecodeError:
            data = []
    data = [row for row in data if row.get("backbone") != entry["backbone"]]
    data.append(entry)
    data.sort(key=lambda item: item.get("backbone", ""))
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_config(config_path: str | Path = "config/config.yaml") -> t.Dict:
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found at {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dirs(paths: t.Dict[str, str]) -> t.Dict[str, Path]:
    resolved = {key: Path(value) for key, value in paths.items()}
    for key in ["model_dir", "reports_dir"]:
        resolved[key].mkdir(parents=True, exist_ok=True)
    return resolved


def build_datasets(
    cfg: t.Dict,
    image_size: int,
) -> t.Tuple[MRISliceDataset, MRISliceDataset, t.List[t.Dict]]:
    mri_cfg_raw = cfg["mri"]
    mri_cfg = MRIConfig(
        volumes_dir=Path(mri_cfg_raw["volumes_dir"]),
        lv_label=mri_cfg_raw.get("lv_label", 3),
        ef_threshold=mri_cfg_raw.get("ef_threshold", 0.4),
    )

    samples, summaries = build_slice_samples(mri_cfg)

    train_split = cfg["mri_training"].get("train_split", 0.8)
    train_samples, val_samples = split_by_patient(samples, train_split=train_split)

    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    val_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    return (
        MRISliceDataset(train_samples, transform=train_transform),
        MRISliceDataset(val_samples, transform=val_transform),
        summaries,
    )


def build_model(backbone: str, device: torch.device, use_pretrained: bool = True) -> nn.Module:
    if use_pretrained:
        if backbone == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT
        elif backbone == "vgg16":
            weights = models.VGG16_Weights.DEFAULT
        elif backbone == "mobilenet_v3_large":
            weights = models.MobileNet_V3_Large_Weights.DEFAULT
        elif backbone == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT
        elif backbone == "inception_v3":
            weights = models.Inception_V3_Weights.DEFAULT
        else:  # pragma: no cover - guarded elsewhere
            weights = None
    else:
        weights = None

    if backbone == "resnet18":
        model = models.resnet18(weights=weights)
        num_features = model.fc.in_features
        model.fc = nn.Linear(num_features, 2)
    elif backbone == "vgg16":
        model = models.vgg16(weights=weights)
        num_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(num_features, 2)
    elif backbone == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=weights)
        num_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(num_features, 2)
    elif backbone == "efficientnet_b0":
        model = models.efficientnet_b0(weights=weights)
        num_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(num_features, 2)
    elif backbone == "inception_v3":
        model = models.inception_v3(weights=weights, aux_logits=False)
        num_features = model.fc.in_features
        model.fc = nn.Linear(num_features, 2)
    else:  # pragma: no cover - guarded by resolve_backbone_name
        raise ValueError(f"Unsupported backbone '{backbone}'")
    return model.to(device)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> t.Tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    start = time.time()
    for batch_idx, (inputs, labels) in enumerate(loader, start=1):
        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * inputs.size(0)
        _, predicted = torch.max(outputs, dim=1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

        if batch_idx % 10 == 0 or batch_idx == len(loader):
            percent = (batch_idx / len(loader)) * 100
            print(
                f"    Batch {batch_idx:03d}/{len(loader):03d} ({percent:5.1f}%): "
                f"loss={loss.item():.4f}"
            )

    epoch_loss = running_loss / len(loader.dataset)
    accuracy = correct / total if total else 0.0
    duration = time.time() - start
    print(f"    ↳ Train epoch loss={epoch_loss:.4f}, acc={accuracy:.4f}, took {duration:.1f}s")
    return epoch_loss, accuracy


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> t.Dict[str, float]:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, dim=1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
    accuracy = correct / total if total else 0.0
    return {"accuracy": accuracy, "samples": total}


class GradCAMHook:
    """Lightweight Grad-CAM helper attached to a target layer."""

    def __init__(self, model: nn.Module, layer_name: str) -> None:
        modules = dict(model.named_modules())
        if layer_name not in modules:
            raise ValueError(f"Layer '{layer_name}' not found in model.")
        self.layer = modules[layer_name]
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self.forward_handle = self.layer.register_forward_hook(self._forward_hook)
        self.backward_handle = self.layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, _, __, output):
        self.activations = output.detach()

    def _backward_hook(self, _, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, sample_idx: int = 0) -> torch.Tensor:
        if self.activations is None or self.gradients is None:
            raise RuntimeError("GradCAM hooks did not capture activations/gradients.")
        gradients = self.gradients[sample_idx : sample_idx + 1]
        activations = self.activations[sample_idx : sample_idx + 1]
        weights = torch.mean(gradients, dim=[2, 3], keepdim=True)
        cam = torch.relu(torch.sum(weights * activations, dim=1))
        cam = cam.squeeze(0)
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam

    def close(self) -> None:
        self.forward_handle.remove()
        self.backward_handle.remove()


def save_gradcam_preview(
    model: nn.Module,
    device: torch.device,
    loader: DataLoader,
    output_path: Path,
    layer_name: str,
) -> None:
    model.eval()
    hook = GradCAMHook(model, layer_name=layer_name)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    channel_mean = mean[0]
    channel_std = std[0]

    try:
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            inputs.requires_grad_(True)

            outputs = model(inputs)
            preds = torch.argmax(outputs, dim=1)
            score = outputs[0, preds[0]]
            model.zero_grad()
            score.backward(retain_graph=True)

            cam = hook.generate(sample_idx=0)
            cam = cam.unsqueeze(0).unsqueeze(0)
            cam = torch.nn.functional.interpolate(
                cam,
                size=inputs.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            cam = cam.squeeze(0).squeeze(0).cpu().numpy()

            image = inputs[0].detach()
            image = image * channel_std + channel_mean
            image = image.clamp(0, 1).cpu().permute(1, 2, 0).numpy()

            plt.figure(figsize=(4, 4))
            plt.imshow(image)
            plt.imshow(cam, cmap="inferno", alpha=0.4)
            plt.axis("off")
            plt.title(f"Pred: {int(preds[0].item())} • Label: {int(labels[0].item())}")
            plt.tight_layout()
            plt.savefig(output_path, dpi=200)
            plt.close()
            break
    finally:
        hook.close()


def gather_predictions(model: nn.Module, loader: DataLoader, device: torch.device) -> t.Tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_labels: t.List[np.ndarray] = []
    all_probs: t.List[np.ndarray] = []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)[:, 1]
            all_labels.append(labels.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
    if not all_labels:
        return np.empty(0), np.empty(0)
    return np.concatenate(all_labels), np.concatenate(all_probs)


def compute_binary_metrics(labels: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> t.Dict[str, float]:
    if labels.size == 0:
        return {key: 0.0 for key in ["accuracy", "precision", "recall", "f1", "auc", "kappa", "mcc"]}
    preds = (probs >= threshold).astype(int)
    tp = int(((preds == 1) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    total = labels.size

    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    auc = _binary_auc(labels, probs)

    pe = 0.0
    if total:
        pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (total * total)
    kappa = (accuracy - pe) / (1 - pe) if (1 - pe) else 0.0

    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn - fp * fn) / denom) if denom else 0.0

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc,
        "kappa": kappa,
        "mcc": mcc,
    }


def _binary_auc(labels: np.ndarray, probs: np.ndarray) -> float:
    labels = labels.astype(int)
    pos = labels.sum()
    neg = labels.size - pos
    if pos == 0 or neg == 0:
        return 1.0
    order = np.argsort(probs)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, labels.size + 1, dtype=float)
    pos_ranks = ranks[labels == 1]
    auc = (pos_ranks.sum() - pos * (pos + 1) / 2) / (pos * neg)
    return float(auc)


def train_mri_model(
    config_path: str | Path = "config/config.yaml",
    backbone_name: str | None = None,
) -> t.Dict[str, t.Any]:
    cfg = load_config(config_path)
    paths = ensure_dirs(cfg["paths"])
    training_cfg = cfg["mri_training"]

    resolved_backbone = resolve_backbone_name(backbone_name or training_cfg.get("backbone", "resnet18"))
    image_size = get_backbone_image_size(resolved_backbone, training_cfg)

    train_dataset, val_dataset, summaries = build_datasets(cfg, image_size)

    batch_size = training_cfg.get("batch_size", 16)
    num_workers = training_cfg.get("num_workers", 2)
    requested_device = training_cfg.get("device", "cuda")
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA requested but not available. Falling back to CPU.")
        requested_device = "cpu"
    device = torch.device(requested_device)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model = build_model(resolved_backbone, device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=training_cfg.get("learning_rate", 3e-4),
        weight_decay=training_cfg.get("weight_decay", 1e-4),
    )

    num_epochs = training_cfg.get("num_epochs", 10)
    best_accuracy = 0.0
    metrics_history: t.List[t.Dict[str, t.Any]] = []

    print(
        f"[{resolved_backbone}] Prepared datasets: {len(train_dataset)} train slices • "
        f"{len(val_dataset)} val slices ({len(summaries)} patients total)"
    )

    checkpoint_path = paths["model_dir"] / f"mri_failure_classifier_{resolved_backbone}.pt"

    for epoch in range(1, num_epochs + 1):
        print(f"\n[{resolved_backbone}] Epoch {epoch}/{num_epochs}")
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = evaluate(model, val_loader, device)
        metrics = {
            "backbone": resolved_backbone,
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            **val_metrics,
        }
        metrics_history.append(metrics)
        print(
            f"    ↳ Val acc={val_metrics['accuracy']:.4f} "
            f"(samples={val_metrics['samples']}), best={best_accuracy:.4f}"
        )

        if val_metrics["accuracy"] > best_accuracy:
            best_accuracy = val_metrics["accuracy"]
            torch.save(model.state_dict(), checkpoint_path)

    if checkpoint_path.exists():
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    else:
        print("Warning: best model checkpoint not found; using final epoch weights.")

    labels_np, probs_np = gather_predictions(model, val_loader, device)
    summary_metrics = compute_binary_metrics(labels_np, probs_np)

    metrics_path = paths["reports_dir"] / f"mri_training_metrics_{resolved_backbone}.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_history, f, indent=2)

    summaries_path = paths["reports_dir"] / f"mri_patient_summaries_{resolved_backbone}.json"
    with summaries_path.open("w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)

    gradcam_layer = GRADCAM_TARGETS.get(resolved_backbone, "layer4")
    gradcam_path = paths["reports_dir"] / f"mri_gradcam_{resolved_backbone}.png"
    save_gradcam_preview(model, device, val_loader, gradcam_path, gradcam_layer)

    summary_entry = {
        "timestamp": datetime.utcnow().isoformat(timespec="seconds"),
        "backbone": resolved_backbone,
        "accuracy": round(summary_metrics["accuracy"], 4),
        "auc": round(summary_metrics["auc"], 4),
        "recall": round(summary_metrics["recall"], 4),
        "precision": round(summary_metrics["precision"], 4),
        "f1": round(summary_metrics["f1"], 4),
        "kappa": round(summary_metrics["kappa"], 4),
        "mcc": round(summary_metrics["mcc"], 4),
        "best_val_accuracy": round(best_accuracy, 4),
        "history_path": str(metrics_path),
        "gradcam_path": str(gradcam_path),
        "checkpoint_path": str(checkpoint_path),
    }

    summary_path = paths["reports_dir"] / "mri_backbone_metrics.json"
    update_backbone_summary(summary_path, summary_entry)

    print(f"[{resolved_backbone}] Training complete. Best accuracy: {best_accuracy:.4f}")
    print(f"[{resolved_backbone}] Metrics saved to: {metrics_path}")
    print(f"[{resolved_backbone}] Patient summaries saved to: {summaries_path}")
    print(f"[{resolved_backbone}] Grad-CAM preview saved to: {gradcam_path}")

    return summary_entry


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MRI slice classifiers for multiple backbones.")
    parser.add_argument("--config", default="config/config.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--backbones",
        nargs="*",
        help="Optional list of backbone names or aliases (e.g., resnet18, vgg16, moblem). "
        "Defaults to the backbone defined in the config.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    requested_backbones = args.backbones or [None]
    all_results = []
    for backbone in requested_backbones:
        try:
            result = train_mri_model(args.config, backbone)
            all_results.append(result)
        except Exception as exc:  # pragma: no cover - surfaced to CLI
            print(f"[ERROR] Training failed for backbone '{backbone}': {exc}")
            raise

    print("\nBackbone summary:")
    print(json.dumps(all_results, indent=2))


if __name__ == "__main__":
    main()
