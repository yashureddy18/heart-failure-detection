# Heart Failure Prediction with Gradient Boosting using Explainable AI (XAI)

Predict heart-failure risk with both a custom scikit-learn pipeline and a PyCaret AutoML baseline, then explain the predictions using SHAP. The workflow is fully scripted: data download, preprocessing, training, evaluation, artifact generation, and model comparison.

## Highlights
- ✅ **Two training paths**: custom Gradient Boosting baseline (`src/train.py`) for experimentation and PyCaret AutoML (`src/train_tabular_pycaret.py`) for the production-ready Gradient Boosting model.
- 🚀 **Gradient Boosting champion**: PyCaret consistently elevates Gradient Boosting Classifier as the deployment artifact (~98% accuracy, 1.0 ROC AUC).
- � **Side-by-side metrics** stored under `reports/metrics*.json`.
- 🔍 **Explainability-first**: SHAP plots + JSON importances for downstream reporting.
- ⚙️ **Config-driven** via `config/config.yaml` (paths, targets, hyperparameters, XAI settings).

## Project Structure

```
.
├── config/
│   └── config.yaml          # Paths, Kaggle dataset info, training & XAI settings
├── data/
│   ├── raw/                 # Downloaded Kaggle CSV
│   └── processed/           # Reserved for derived data
├── models/                  # Saved model artifacts (.joblib / PyCaret)
├── reports/
│   ├── figures/             # SHAP plots
│   ├── metrics.json         # Custom pipeline metrics
│   └── pycaret_metrics.json # AutoML leaderboard snapshot
├── src/
│   ├── download_data.py     # Kaggle download helper
│   ├── train.py             # Train/evaluate + SHAP explanations
│   └── train_tabular_pycaret.py  # AutoML workflow
├── requirements.txt
└── README.md
```

## Dataset
- **Source:** [Kaggle – Heart Failure Prediction](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction)
- **Target column:** `DEATH_EVENT` (fallbacks: `HeartDisease`, `target`)
- **Task:** Binary classification with mixed clinical/lifestyle predictors.
- Paths/filenames are controlled through `config/config.yaml > paths.raw_data`.

## Setup
1. Create and activate a Python environment (3.10+ recommended):
   ```bash
   python -m venv .venv
   .venv\Scripts\activate      # Windows PowerShell
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Configure Kaggle credentials by placing `kaggle.json` under `%USERPROFILE%\.kaggle\`.

## Training Pipelines

### 1. Custom Gradient Boosting + SHAP
```bash
python -m src.train
```
- Performs stratified train/test split, optional RandomizedSearchCV, Gradient Boosting training, metrics logging, model serialization, and SHAP artifact generation.
- Outputs:
  - `reports/metrics.json`
  - `reports/figures/shap_summary.png`
  - `reports/shap_feature_importance.json`
  - `reports/figures/roc_curve.png`
  - `models/disease_prediction_model.joblib`

### 2. PyCaret AutoML baseline
```bash
python -m src.train_tabular_pycaret
```
- Runs `pycaret.classification.compare_models` on a curated shortlist (`lr`, `rf`, `gbc`, `ada`) and saves the champion.
- In practice, the Gradient Boosting Classifier (GBC) emerges as the top-scoring model and is treated as the default deployment artifact.
- Outputs:
  - `reports/pycaret_metrics.json`
  - `models/pycaret_best.pkl` (plus PyCaret sidecar files)

### Production Gradient Boosting Model
- **Algorithm:** Gradient Boosting Classifier (sklearn) surfaced via PyCaret’s AutoML search.
- **Performance:** Accuracy 0.983, AUC 1.000, Precision 1.0, Recall 0.947 (see `reports/pycaret_metrics.json`).
- **Usage:** Load `models/pycaret_best.pkl` for inference or continue tuning via PyCaret to enforce business-specific constraints.

## Evaluation & Model Comparison

- PyCaret exports the leaderboard snapshot as `reports/pycaret_metrics.json`, capturing both cross-validation leaderboard scores and holdout performance for the champion model.

### Results Tables

#### Tabular/Numerical Models

| Model | Accuracy | ROC AUC | Recall | Precision | F1 | Status | Source |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.8367 | 0.5884 | 0.7017 | 0.7842 | 0.7325 | Trained | `reports/pycaret_metrics.json` |
| LIM (LightGBM) | 0.8240 | 0.5130 | 0.6758 | 0.7782 | 0.7088 | Trained | `reports/pycaret_metrics.json` |
| SVM (RBF) | 0.8075 | 0.5000 | 0.6350 | 0.7399 | 0.6774 | Trained | `reports/pycaret_metrics.json` |
| Random Forest | 0.8493 | 0.5632 | 0.6742 | 0.8358 | 0.7403 | Trained | `reports/pycaret_metrics.json` |
| Decision Tree | 0.7741 | 0.4929 | 0.6242 | 0.6806 | 0.6434 | Trained | `reports/pycaret_metrics.json` |

#### Imaging Models

| Model | Validation Accuracy | Status | Source |
| --- | --- | --- | --- |
| VGG16 | — | Pending metrics | `reports/mri_training_metrics.json` (no entry) |
| MobileNet  | — | Pending metrics | `reports/mri_training_metrics.json` (no entry) |
| Inception  | — | Pending metrics | `reports/mri_training_metrics.json` (no entry) |
| EfficientNet | — | Pending metrics | `reports/mri_training_metrics.json` (no entry) |
| ResNet  | 0.8218| Trained | `reports/mri_training_metrics.json` (epoch 4 accuracy) |

### PyCaret Leaderboard (cross-validation)

| Rank | Model | Accuracy | AUC | Recall | Precision | F1 | Kappa | MCC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Gradient Boosting Classifier | 0.850 | 0.520 | 0.728 | 0.808 | 0.758 | 0.650 | 0.659 |
| 2 | Random Forest Classifier | 0.849 | 0.563 | 0.674 | 0.836 | 0.740 | 0.637 | 0.648 |
| 3 | Logistic Regression | 0.837 | 0.588 | 0.702 | 0.784 | 0.733 | 0.617 | 0.625 |
| 4 | AdaBoost Classifier | 0.807 | 0.461 | 0.648 | 0.734 | 0.680 | 0.544 | 0.553 |

### Champion Holdout Metrics

| Model | Accuracy | ROC AUC | Precision | Recall | F1 | Kappa | MCC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gradient Boosting Classifier | 0.983 | 1.000 | 1.000 | 0.947 | 0.973 | 0.961 | 0.962 |

- **Files:** `reports/pycaret_metrics.json` (structured JSON), `models/pycaret_best.pkl` (serialized pipeline)

## Explainable AI (XAI)
- SHAP summaries are generated on a sampled training subset (size controlled by `xai.shap_sample_size`).
- Artifacts:
  - Bar plot of global feature importance (`reports/figures/shap_summary.png`)
  - JSON ranking of mean |SHAP| scores (`reports/shap_feature_importance.json`)
  - ROC curve of Gradient Boosting holdout predictions (`reports/figures/roc_curve.png`)
- Use these outputs to build executive-ready reports or to audit feature contributions.

## Configuration
Tweak `config/config.yaml` to:
- Point to different datasets (`paths.*` / `kaggle.*`).
- Adjust model hyperparameters or search space (`training.*`).
- Change SHAP sampling / output names (`xai.*`).
- Additional stubs exist for future Chest X-ray and MRI experiments (`chestxray`, `xray_training`, `mri`, `mri_training`).

## Next Steps
1. Package inference/integration utilities for each supported modality.
2. Extend PyCaret shortlist with tree-based boosting variants tailored to class imbalance.
3. Automate comparison reports (Markdown/HTML) from the JSON metrics.
