"""Flask web app for heart failure prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify

from .mri_inference import MRIProcessingError, analyze_mri_upload

app = Flask(__name__, template_folder="templates")

# Load model at startup
MODEL_PATH = Path("models/disease_prediction_model.joblib")
model = joblib.load(MODEL_PATH)

# Feature names and descriptions aligned with Heart Failure dataset
FEATURES: Dict[str, Dict] = {
    "age": {
        "label": "Age (years)",
        "type": "number",
        "min": 1,
        "max": 120,
        "placeholder": "e.g., 52",
    },
    "sex": {
        "label": "Sex at Birth",
        "type": "select",
        "options": {"1": "Male", "0": "Female"},
    },
    "anaemia": {
        "label": "Anaemia",
        "type": "select",
        "options": {"1": "Yes", "0": "No"},
    },
    "diabetes": {
        "label": "Diabetes",
        "type": "select",
        "options": {"1": "Yes", "0": "No"},
    },
    "high_blood_pressure": {
        "label": "High Blood Pressure",
        "type": "select",
        "options": {"1": "Yes", "0": "No"},
    },
    "smoking": {
        "label": "Smoking",
        "type": "select",
        "options": {"1": "Yes", "0": "No"},
    },
    "creatinine_phosphokinase": {
        "label": "Creatinine Phosphokinase (mcg/L)",
        "type": "number",
        "min": 10,
        "max": 10000,
        "placeholder": "e.g., 250",
    },
    "ejection_fraction": {
        "label": "Ejection Fraction (%)",
        "type": "number",
        "min": 5,
        "max": 80,
        "placeholder": "e.g., 35",
    },
    "platelets": {
        "label": "Platelets (kiloplatelets/mL)",
        "type": "number",
        "min": 25000,
        "max": 850000,
        "placeholder": "e.g., 263000",
        "step": 1000,
    },
    "serum_creatinine": {
        "label": "Serum Creatinine (mg/dL)",
        "type": "number",
        "min": 0.1,
        "max": 10,
        "placeholder": "e.g., 1.3",
        "step": 0.01,
    },
    "serum_sodium": {
        "label": "Serum Sodium (mEq/L)",
        "type": "number",
        "min": 100,
        "max": 160,
        "placeholder": "e.g., 137",
    },
    "time": {
        "label": "Follow-up Time (days)",
        "type": "number",
        "min": 1,
        "max": 300,
        "placeholder": "e.g., 120",
    },
}


@app.route("/")
def index():
    """Render main page."""
    return render_template("index.html", features=FEATURES)


@app.route("/predict", methods=["POST"])
def predict():
    """Make prediction based on user input."""
    try:
        data = request.json
        if not isinstance(data, dict):
            raise ValueError("Invalid payload. Please submit JSON data.")

        input_data = {
            "age": float(data["age"]),
            "anaemia": float(data["anaemia"]),
            "creatinine_phosphokinase": float(data["creatinine_phosphokinase"]),
            "diabetes": float(data["diabetes"]),
            "ejection_fraction": float(data["ejection_fraction"]),
            "high_blood_pressure": float(data["high_blood_pressure"]),
            "platelets": float(data["platelets"]),
            "serum_creatinine": float(data["serum_creatinine"]),
            "serum_sodium": float(data["serum_sodium"]),
            "sex": float(data["sex"]),
            "smoking": float(data["smoking"]),
            "time": float(data["time"]),
        }

        df = pd.DataFrame([input_data])

        prediction = model.predict(df)[0]
        probabilities = model.predict_proba(df)[0]
        disease_prob = float(probabilities[1])

        result = {
            "success": True,
            "mode": "tabular",
            "prediction": "Heart Failure Detected" if prediction == 1 else "No Heart Failure",
            "prediction_code": int(prediction),
            "probability_no_disease": round(float(probabilities[0]) * 100, 2),
            "probability_disease": round(disease_prob * 100, 2),
            "confidence": round(float(max(probabilities)) * 100, 2),
            "risk_level": get_risk_level(disease_prob),
            "summary": build_clinical_summary(disease_prob, input_data),
        }

        return jsonify(result)

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


@app.route("/analyze_mri", methods=["POST"])
def analyze_mri():
    """Analyze uploaded MRI slice/volume and derive a heuristic failure risk."""
    file = request.files.get("mri_file")
    try:
        analysis = analyze_mri_upload(file)
        response = {"success": True, "mode": "mri", **analysis}
        return jsonify(response)
    except MRIProcessingError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except Exception:
        return (
            jsonify(
                {
                    "success": False,
                    "error": "Unexpected error while reading MRI file. Please retry.",
                }
            ),
            500,
        )


def get_risk_level(disease_prob: float) -> str:
    """Categorize risk level."""
    if disease_prob < 0.3:
        return "Low Risk"
    elif disease_prob < 0.6:
        return "Medium Risk"
    else:
        return "High Risk"


def build_clinical_summary(probability: float, inputs: Dict[str, float]) -> str:
    """Generate a short narrative for the clinical tabular prediction."""
    risk = get_risk_level(probability)
    ef = inputs["ejection_fraction"]
    creatinine = inputs["serum_creatinine"]
    sodium = inputs["serum_sodium"]

    fragments = [
        f"Predicted {risk.lower()} with {round(probability * 100, 1)}% failure likelihood."
    ]

    if ef < 35:
        fragments.append("Low ejection fraction adds to systolic strain.")
    if creatinine > 1.5:
        fragments.append("Elevated serum creatinine suggests renal stress.")
    if sodium < 135:
        fragments.append("Hyponatremia observed; monitor fluid balance.")

    followup = int(inputs["time"])
    if followup > 120:
        fragments.append(
            f"Extended follow-up ({followup} days) recorded, consider longitudinal monitoring."
        )

    return " ".join(fragments)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
