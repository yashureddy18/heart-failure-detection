"""Automated tabular modeling using PyCaret for the heart-disease dataset."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import pandas as pd
import yaml

MODEL_SHORTLIST = [
    "lr",   # Logistic Regression
    "rf",   # Random Forest
    "gbc",  # Gradient Boosting
    "ada",  # AdaBoost
    "dt",   # Decision Tree
    "rbfsvm",  # RBF SVM (supports predict_proba)
    "lightgbm",  # LightGBM (covers requested LIM)
]  # classifiers with predict_proba

def ensure_sklearn_compat() -> None:
    """Add missing utilities expected by older PyCaret releases."""
    import sklearn.utils  # type: ignore

    if not hasattr(sklearn.utils, "_print_elapsed_time"):
        from contextlib import contextmanager
        from time import time

        @contextmanager
        def _print_elapsed_time(name: str, message: str | None = None):  # type: ignore
            start = time()
            yield
            _ = time() - start  # pycaret ignores return value

        sklearn.utils._print_elapsed_time = _print_elapsed_time  # type: ignore[attr-defined]


def load_config(config_path: str | Path = "config/config.yaml") -> Dict:
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found at {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dirs(paths: Dict[str, str]) -> None:
    Path(paths["model_dir"]).mkdir(parents=True, exist_ok=True)
    Path(paths["reports_dir"]).mkdir(parents=True, exist_ok=True)


def run_pycaret_workflow(config: Dict) -> None:
    ensure_sklearn_compat()
    from pycaret.classification import (
        blend_models,
        compare_models,
        finalize_model,
        predict_model,
        pull,
        save_model,
        setup,
    )

    paths = config["paths"]
    ensure_dirs(paths)

    dataset_path = Path(paths["raw_data"])
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")

    df = pd.read_csv(dataset_path)
    target_cfg = config["training"]
    target = target_cfg["target"]
    if target not in df.columns:
        for alt in target_cfg.get("target_alternatives", []):
            if alt in df.columns:
                target = alt
                break
        else:
            raise ValueError("Target column not present in dataset.")

    clf_setup = setup(
        data=df,
        target=target,
        train_size=1 - target_cfg.get("test_size", 0.2),
        session_id=target_cfg.get("random_state", 42),
        fold=target_cfg.get("hyperparameter_search", {}).get("cv", 5),
        use_gpu=False,
        n_jobs=1,
        remove_multicollinearity=True,
        normalize=True,
    )

    try:
        best_model = compare_models(
            n_select=1,
            include=MODEL_SHORTLIST,
            sort="Accuracy",
            errors="raise",
            verbose=True,
        )
        leaderboard_df = pull().copy()
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "PyCaret compare_models failed. Check dataset schema or shortlist."
        ) from exc

    if isinstance(best_model, list):
        if not best_model:
            raise RuntimeError("PyCaret did not return any candidate models.")
        best_model = best_model[0]

    try:
        final_model = finalize_model(best_model)
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("PyCaret finalize_model failed.") from exc

    _ = predict_model(final_model)
    metrics_df = pull().copy()

    reports_dir = Path(paths["reports_dir"])
    metrics_path = reports_dir / "pycaret_metrics.json"
    leaderboard_records = (
        leaderboard_df.where(pd.notnull(leaderboard_df), None)
        .to_dict(orient="records")
    )
    metrics_records = (
        metrics_df.where(pd.notnull(metrics_df), None).to_dict(orient="records")
    )
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(
            {"leaderboard": leaderboard_records, "holdout_metrics": metrics_records},
            f,
            indent=2,
        )

    model_dir = Path(paths["model_dir"])
    model_path = save_model(final_model, model_dir / "pycaret_best")

    print(f"PyCaret metrics saved to: {metrics_path}")
    print(f"Best blended model saved to: {model_path}")


if __name__ == "__main__":
    cfg = load_config()
    run_pycaret_workflow(cfg)
