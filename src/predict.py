"""Prediction script for heart failure prediction model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import joblib
import pandas as pd
import numpy as np


def load_model(model_path: str | Path) -> object:
    """Load trained model from disk."""
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}")
    return joblib.load(model_path)


def predict_single(
    model: object, input_data: Dict[str, float]
) -> Dict[str, float | str]:
    """
    Make a prediction for a single patient.
    
    Args:
        model: Trained model pipeline
        input_data: Dictionary with patient features
        
    Returns:
        Dictionary with prediction and probabilities
    """
    # Create DataFrame from input
    df = pd.DataFrame([input_data])
    
    # Get prediction and probabilities
    prediction = model.predict(df)[0]
    probabilities = model.predict_proba(df)[0]
    
    return {
        "prediction": "Disease" if prediction == 1 else "No Disease",
        "prediction_code": int(prediction),
        "probability_no_disease": float(probabilities[0]),
        "probability_disease": float(probabilities[1]),
        "confidence": float(max(probabilities)),
    }


def interactive_prediction() -> None:
    """Interactive mode for user input."""
    model = load_model("models/disease_prediction_model.joblib")
    
    # Define all features
    features = [
        "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
        "thalach", "exang", "oldpeak", "slope", "ca", "thal"
    ]
    
    print("\n" + "="*60)
    print("HEART FAILURE PREDICTION SYSTEM")
    print("="*60)
    print("\nEnter patient information (or 'q' to quit):\n")
    
    while True:
        input_data = {}
        
        try:
            for feature in features:
                prompt = f"{feature.upper()}: "
                value = input(prompt).strip()
                
                if value.lower() == 'q':
                    print("\nExiting...")
                    return
                
                try:
                    input_data[feature] = float(value)
                except ValueError:
                    print(f"Invalid input for {feature}. Please enter a number.")
                    break
            else:
                # All inputs valid, make prediction
                result = predict_single(model, input_data)
                
                print("\n" + "-"*60)
                print("PREDICTION RESULT:")
                print("-"*60)
                print(f"Prediction: {result['prediction']}")
                print(f"Probability of No Failure: {result['probability_no_disease']:.2%}")
                print(f"Probability of Failure: {result['probability_disease']:.2%}")
                print(f"Confidence: {result['confidence']:.2%}")
                print("-"*60 + "\n")
                
        except KeyboardInterrupt:
            print("\n\nExiting...")
            return


def example_prediction() -> None:
    """Run example predictions with sample data."""
    model = load_model("models/disease_prediction_model.joblib")
    
    # Example patients
    examples = {
        "Patient 1 (Low Risk)": {
            "age": 45,
            "sex": 1,
            "cp": 0,
            "trestbps": 130,
            "chol": 200,
            "fbs": 0,
            "restecg": 0,
            "thalach": 150,
            "exang": 0,
            "oldpeak": 0.5,
            "slope": 2,
            "ca": 0,
            "thal": 1,
        },
        "Patient 2 (High Risk)": {
            "age": 65,
            "sex": 0,
            "cp": 3,
            "trestbps": 160,
            "chol": 280,
            "fbs": 1,
            "restecg": 1,
            "thalach": 100,
            "exang": 1,
            "oldpeak": 3.0,
            "slope": 0,
            "ca": 3,
            "thal": 3,
        },
        "Patient 3 (Medium Risk)": {
            "age": 55,
            "sex": 1,
            "cp": 2,
            "trestbps": 145,
            "chol": 240,
            "fbs": 0,
            "restecg": 1,
            "thalach": 120,
            "exang": 1,
            "oldpeak": 1.5,
            "slope": 1,
            "ca": 1,
            "thal": 2,
        },
    }
    
    print("\n" + "="*70)
    print("EXAMPLE PREDICTIONS")
    print("="*70)
    
    for patient_name, patient_data in examples.items():
        result = predict_single(model, patient_data)
        
        print(f"\n{patient_name}:")
        print(f"  Input: {patient_data}")
        print(f"  Prediction: {result['prediction']}")
        print(f"  Disease Probability: {result['probability_disease']:.2%}")
        print(f"  Confidence: {result['confidence']:.2%}")
    
    print("\n" + "="*70 + "\n")


def main() -> None:
    """Main entry point."""
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--example":
        example_prediction()
    else:
        interactive_prediction()


if __name__ == "__main__":
    main()
