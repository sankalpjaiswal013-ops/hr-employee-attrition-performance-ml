"""Model loading and single-employee inference utilities for HR Intelligence.

Includes a pure-JSON/NumPy portable fallback so inference works across any Python/scikit-learn
version (e.g., Streamlit Cloud Python 3.14) even if joblib pickles were trained on Python 3.11.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"


def load_metadata() -> dict:
    """Load model_metadata.json without unpickling estimators."""
    return json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))


def load_models() -> tuple[Any, Any, dict]:
    """Load persisted attrition and performance pipelines, falling back to portable JSON."""
    meta = load_metadata()
    try:
        clf = joblib.load(MODELS_DIR / "attrition_model.joblib")
        reg = joblib.load(MODELS_DIR / "performance_model.joblib")
        return clf, reg, meta
    except Exception:
        portable = json.loads((MODELS_DIR / "portable_models.json").read_text(encoding="utf-8"))
        return portable, portable, meta


def compute_tenure_quartile(years_at_company: float) -> str:
    """Map years_at_company to the quartile label used during training."""
    if years_at_company <= 1.5:
        return "Low"
    if years_at_company <= 3.0:
        return "Medium"
    if years_at_company <= 5.5:
        return "High"
    return "Very High"


def _portable_predict(portable: dict, row: dict[str, Any]) -> tuple[float, float]:
    """Pure-NumPy inference matching ColumnTransformer(drop='first') + RF + LinearRegression."""
    num_vals = np.array([float(row[c]) for c in portable["numeric_features"]], dtype=float)

    ohe_vals = []
    for col, cats in zip(portable["categorical_features"], portable["ohe_categories"]):
        val = str(row[col])
        for cat in cats[1:]:  # drop='first'
            ohe_vals.append(1.0 if val == str(cat) else 0.0)
    ohe_arr = np.array(ohe_vals, dtype=float)

    x_rf = np.concatenate([num_vals, ohe_arr])
    tree_probs = []
    for t in portable["rf_trees"]:
        node = 0
        left, right, feat, thresh = t["left"], t["right"], t["feat"], t["thresh"]
        while left[node] != -1:
            node = left[node] if x_rf[feat[node]] <= thresh[node] else right[node]
        tree_probs.append(t["prob"][node])
    attr_prob = float(np.mean(tree_probs))

    mean = np.array(portable["reg_num_mean"], dtype=float)
    scale = np.array(portable["reg_num_scale"], dtype=float)
    num_scaled = (num_vals - mean) / scale
    x_reg = np.concatenate([num_scaled, ohe_arr])
    coef = np.array(portable["reg_coef"], dtype=float)
    perf = float(np.dot(x_reg, coef) + portable["reg_intercept"])
    return attr_prob, perf


def predict_single_employee(raw_inputs: dict[str, Any]) -> dict[str, Any]:
    """Build engineered features and run both attrition & performance models."""
    clf, reg, meta = load_models()
    row = dict(raw_inputs)
    row["role_to_company_tenure_ratio"] = row["years_in_current_role"] / (row["years_at_company"] + 1.0)
    row["income_per_tenure_year"] = row["monthly_income"] / (row["years_at_company"] + 1.0)
    row["tenure_quartile"] = compute_tenure_quartile(float(row["years_at_company"]))
    row["days_since_reference"] = int(row["years_at_company"] * 365.25)

    if isinstance(clf, dict):
        prob, perf = _portable_predict(clf, row)
    else:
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
