"""Training script for heart failure prediction with XAI explanations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
import numpy as np
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, roc_curve, auc
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_config(config_path: str | Path = "config/config.yaml") -> Dict:
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found at {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_directories(paths: Dict[str, str]) -> None:
    keys = ["processed_dir", "model_dir", "reports_dir", "figures_dir"]
    for key in keys:
        Path(paths[key]).mkdir(parents=True, exist_ok=True)


def load_dataset(raw_path: str | Path) -> pd.DataFrame:
    raw_path = Path(raw_path)
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {raw_path}. Please download it from Kaggle first."
        )
    return pd.read_csv(raw_path)


def get_target_column(df: pd.DataFrame, target: str, alternatives: List[str]) -> str:
    if target in df.columns:
        return target
    for alt in alternatives:
        if alt in df.columns:
            return alt
    raise ValueError(
        "Target column not found. Update config.training.target or target_alternatives."
    )


def build_preprocessing_pipeline(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include="number").columns.tolist()
    categorical_features = [col for col in X.columns if col not in numeric_features]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )


def build_model(config: Dict) -> Pipeline:
    training_cfg = config["training"]
    classifier_cfg = training_cfg.get("classifier", {})

    preprocessing = build_preprocessing_pipeline

    def _build_pipeline(X: pd.DataFrame) -> Pipeline:
        return Pipeline(
            steps=[
                ("preprocess", build_preprocessing_pipeline(X)),
                (
                    "classifier",
                    GradientBoostingClassifier(
                        n_estimators=classifier_cfg.get("n_estimators", 300),
                        learning_rate=classifier_cfg.get("learning_rate", 0.05),
                        max_depth=classifier_cfg.get("max_depth", 3),
                        min_samples_leaf=classifier_cfg.get("min_samples_leaf", 1),
                        subsample=classifier_cfg.get("subsample", 1.0),
                        max_features=classifier_cfg.get("max_features"),
                        random_state=training_cfg.get("random_state", 42),
                    ),
                ),
            ]
        )

    return _build_pipeline


def run_hyperparameter_search(
    model: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    training_cfg: Dict,
) -> tuple[Pipeline, RandomizedSearchCV | None]:
    search_cfg = training_cfg.get("hyperparameter_search", {})
    if not search_cfg.get("enabled"):
        return model, None

    param_distributions = {
        "classifier__n_estimators": [100, 200, 300, 400, 500],
        "classifier__learning_rate": [0.01, 0.03, 0.05, 0.1, 0.15],
        "classifier__max_depth": [2, 3, 4, 5],
        "classifier__min_samples_leaf": [1, 2, 3, 4],
        "classifier__subsample": [0.7, 0.8, 0.9, 1.0],
        "classifier__max_features": ["sqrt", "log2", None],
    }

    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_distributions,
        n_iter=search_cfg.get("n_iter", 20),
        scoring=search_cfg.get("scoring", "roc_auc"),
        cv=search_cfg.get("cv", 5),
        n_jobs=-1,
        random_state=training_cfg.get("random_state", 42),
        verbose=1,
        refit=True,
    )
    search.fit(X_train, y_train)
    print("Best hyperparameters found via RandomizedSearchCV:")
    print(search.best_params_)
    return search.best_estimator_, search


def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> Dict:
    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
    }
    if hasattr(model.named_steps["classifier"], "predict_proba"):
        proba = model.predict_proba(X_test)
        if proba.shape[1] >= 2:
            metrics["roc_auc"] = roc_auc_score(y_test, proba[:, 1])
    return metrics


def save_metrics(metrics: Dict, reports_dir: Path) -> Path:
    metrics_path = reports_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics_path


def save_model(model: Pipeline, model_dir: Path) -> Path:
    model_path = model_dir / "disease_prediction_model.joblib"
    joblib.dump(model, model_path)
    return model_path


def generate_shap_artifacts(
    model: Pipeline,
    X_train: pd.DataFrame,
    figures_dir: Path,
    reports_dir: Path,
    shap_cfg: Dict,
) -> tuple[Path, Path, pd.DataFrame]:
    classifier = model.named_steps["classifier"]
    preprocess = model.named_steps["preprocess"]
    transformed_train = preprocess.transform(X_train)

    feature_names = preprocess.get_feature_names_out()
    transformed_df = pd.DataFrame(transformed_train, columns=feature_names)

    random_state = shap_cfg.get("random_state", 42)
    sample_size = min(shap_cfg.get("shap_sample_size", 200), transformed_df.shape[0])
    shap_sample_df = shap.utils.sample(transformed_df, sample_size, random_state=random_state)

    explainer = shap.TreeExplainer(classifier)
    shap_values = explainer.shap_values(shap_sample_df)
    
    # Handle multi-dimensional SHAP values (for multi-class or binary classification)
    if isinstance(shap_values, list):
        # For multi-class, take the positive class
        shap_values_to_plot = np.array(shap_values[1])
    else:
        shap_values_to_plot = np.array(shap_values)
    
    # If 3D (samples, features, classes), take mean across classes for visualization
    if shap_values_to_plot.ndim == 3:
        shap_values_to_plot = shap_values_to_plot.mean(axis=2)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values_to_plot,
        shap_sample_df,
        show=False,
        plot_type="bar",
    )
    shap_filename = shap_cfg.get("shap_plot", "shap_summary.png")
    shap_path = figures_dir / shap_filename
    plt.tight_layout()
    plt.savefig(shap_path, dpi=300)
    plt.close()
    
    # Compute mean absolute SHAP values for feature importance
    mean_abs_shap = np.abs(shap_values_to_plot).mean(axis=0)
    importance_df = pd.DataFrame(
        {
            "feature": list(shap_sample_df.columns),
            "mean_abs_shap": mean_abs_shap,
        }
    ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    shap_json_name = shap_cfg.get(
        "shap_importance_json", "shap_feature_importance.json"
    )
    shap_json_path = reports_dir / shap_json_name
    shap_json_path.parent.mkdir(parents=True, exist_ok=True)
    with shap_json_path.open("w", encoding="utf-8") as f:
        json.dump(importance_df.to_dict(orient="records"), f, indent=2)

    return shap_path, shap_json_path, importance_df


def generate_roc_plot(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    figures_dir: Path,
    xai_cfg: Dict,
) -> Path | None:
    classifier = model.named_steps["classifier"]
    if not hasattr(classifier, "predict_proba"):
        return None
    proba = model.predict_proba(X_test)
    if proba.shape[1] < 2:
        return None

    fpr, tpr, _ = roc_curve(y_test, proba[:, 1])
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random baseline")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)

    roc_filename = xai_cfg.get("roc_plot", "roc_curve.png")
    roc_path = figures_dir / roc_filename
    plt.tight_layout()
    plt.savefig(roc_path, dpi=300)
    plt.close()
    return roc_path


def main() -> None:
    config = load_config()
    paths_cfg = config["paths"]
    ensure_directories(paths_cfg)

    df = load_dataset(paths_cfg["raw_data"])
    training_cfg = config["training"]
    target_col = get_target_column(
        df,
        training_cfg["target"],
        training_cfg.get("target_alternatives", []),
    )

    X = df.drop(columns=[target_col])
    y = df[target_col]

    pipeline_builder = build_model(config)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=training_cfg.get("test_size", 0.2),
        random_state=training_cfg.get("random_state", 42),
        stratify=y,
    )

    model = pipeline_builder(X_train)
    model, search = run_hyperparameter_search(model, X_train, y_train, training_cfg)
    if search is None:
        model.fit(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)

    reports_dir = Path(paths_cfg["reports_dir"])
    model_dir = Path(paths_cfg["model_dir"])
    figures_dir = Path(paths_cfg["figures_dir"])

    metrics_path = save_metrics(metrics, reports_dir)
    model_path = save_model(model, model_dir)
    shap_path, shap_json_path, importance_df = generate_shap_artifacts(
        model,
        X_train,
        figures_dir,
        reports_dir,
        config.get("xai", {}),
    )
    roc_path = generate_roc_plot(
        model,
        X_test,
        y_test,
        figures_dir,
        config.get("xai", {}),
    )

    xai_cfg = config.get("xai", {})
    top_k = xai_cfg.get("shap_top_features", 5)
    top_features = importance_df.head(top_k)

    if search is not None:
        print(f"Best CV score ({search.scoring}): {search.best_score_:.4f}")

    print(f"Model saved to: {model_path}")
    print(f"Metrics saved to: {metrics_path}")
    print(f"SHAP summary saved to: {shap_path}")
    print(f"SHAP feature importance JSON saved to: {shap_json_path}")
    if roc_path is not None:
        print(f"ROC curve saved to: {roc_path}")
    print("Top SHAP feature contributors (mean |SHAP|):")
    for row in top_features.itertuples(index=False):
        print(f"  - {row.feature}: {row.mean_abs_shap:.4f}")


if __name__ == "__main__":
    main()
