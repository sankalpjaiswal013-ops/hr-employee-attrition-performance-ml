"""Model loading and single-employee inference utilities for HR Intelligence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"


def load_models() -> tuple[Any, Any, dict]:
    """Load persisted attrition and performance pipelines plus metadata."""
    clf = joblib.load(MODELS_DIR / "attrition_model.joblib")
    reg = joblib.load(MODELS_DIR / "performance_model.joblib")
    meta = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    return clf, reg, meta


def compute_tenure_quartile(years_at_company: float) -> str:
    """Map years_at_company to the quartile label used during training."""
    if years_at_company <= 1.5:
        return "Low"
    if years_at_company <= 3.0:
        return "Medium"
    if years_at_company <= 5.5:
        return "High"
    return "Very High"


def predict_single_employee(raw_inputs: dict[str, Any]) -> dict[str, Any]:
    """Build engineered features and run both attrition & performance pipelines."""
    clf, reg, meta = load_models()
    row = dict(raw_inputs)
    row["role_to_company_tenure_ratio"] = row["years_in_current_role"] / (row["years_at_company"] + 1.0)
    row["income_per_tenure_year"] = row["monthly_income"] / (row["years_at_company"] + 1.0)
    row["tenure_quartile"] = compute_tenure_quartile(float(row["years_at_company"]))
    row["days_since_reference"] = int(row["years_at_company"] * 365.25)

    schema_cols = meta["feature_schema"]["raw_input_features"]
    X_one = pd.DataFrame([{c: row[c] for c in schema_cols}])

    prob = float(clf.predict_proba(X_one)[0, 1])
    perf = float(reg.predict(X_one)[0])

    risk_thresh = float(meta["attrition_model"]["decision_threshold"])
    perf_thresh = float(meta["performance_model"]["high_potential_threshold"])

    risk_cat = "High" if prob >= risk_thresh else "Low"
    perf_cat = "High" if perf >= perf_thresh else "Low"

    if risk_cat == "High" and perf_cat == "High":
        segment, action = "High Risk / High Potential", "Priority retention"
    elif risk_cat == "High" and perf_cat == "Low":
        segment, action = "High Risk / Low Potential", "Review retention investment"
    elif risk_cat == "Low" and perf_cat == "High":
        segment, action = "Low Risk / High Potential", "Career development"
    else:
        segment, action = "Low Risk / Low Potential", "Regular monitoring"

    return {
        "attrition_probability": round(prob, 4),
        "attrition_prediction": "Yes" if prob >= risk_thresh else "No",
        "predicted_performance": round(max(0.0, min(100.0, perf)), 2),
        "risk_category": risk_cat,
        "performance_category": perf_cat,
        "combined_segment": segment,
        "suggested_hr_action": action,
    }
