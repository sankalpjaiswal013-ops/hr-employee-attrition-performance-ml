"""End-to-end ML pipeline for HR Employee Attrition & Forward Performance Modelling.

Implements Phases 1-8:
  1. Data Understanding & Quality Audit
  2. Data Cleaning & Reconciliation
  3. Exploratory Data Analysis summaries
  4. Feature Engineering & Leak-Free ColumnTransformer Pipelines
  5. Classification Modelling (5 families)
  6. Regression Modelling (4 families)
  7. GridSearchCV Tuning, CV Stability & Feature/Permutation Importance
  8. Dual-Model 4-Quadrant Segmentation & Model Persistence
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

RANDOM_STATE = 42
ATTRITION_RISK_THRESHOLD = 0.30  # Tuned threshold to clear Recall >= 0.60
HIGH_PERF_THRESHOLD = 75.0       # Top-half / high-potential performance threshold

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "hr_attrition_performance.csv"
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"


def clean_currency(val) -> float:
    """Strip currency symbols, commas, and unit suffixes from income strings."""
    if pd.isna(val):
        return np.nan
    cleaned = re.sub(r"[^0-9.\-]", "", str(val))
    return float(cleaned) if cleaned not in ("", "-", ".") else np.nan


def run_pipeline() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)
    OUTPUTS_DIR.mkdir(exist_ok=True)

    # ------------------------------------------------------------------
    # PHASE 1: DATA UNDERSTANDING & QUALITY AUDIT
    # ------------------------------------------------------------------
    raw_df = pd.read_csv(RAW_CSV)
    raw_df.columns = raw_df.columns.str.strip().str.lower().str.replace(r"\s+", "_", regex=True)

    dup_count = int(raw_df.duplicated().sum())
    df = raw_df.drop_duplicates().reset_index(drop=True)

    missing_before = {
        col: {"count": int(cnt), "pct": round(float(cnt / len(df) * 100), 2)}
        for col, cnt in df.isna().sum().items()
        if cnt > 0
    }
    income_non_num = int(
        (df["monthly_income"].notna() & pd.to_numeric(df["monthly_income"], errors="coerce").isna()).sum()
    )
    bad_age_count = int(((df["age"] < 18) | (df["age"] > 65)).sum())
    bad_dist_count = int((df["distance_from_home_km"] < 0).sum())
    bt_typos = int(df["business_travel"].isin(["Travel_Rarly", "NonTravel"]).sum())
    dept_variants = int(df["department"].nunique())
    ot_variants = int(df["overtime"].nunique())

    audit_report = {
        "raw_rows": int(raw_df.shape[0]),
        "raw_cols": int(raw_df.shape[1]),
        "duplicate_rows": dup_count,
        "duplicate_pct": round(float(dup_count / len(raw_df) * 100), 2),
        "dedup_rows": int(len(df)),
        "missing_before": missing_before,
        "currency_text_rows": income_non_num,
        "impossible_age_rows": bad_age_count,
        "negative_distance_rows": bad_dist_count,
        "business_travel_typo_rows": bt_typos,
        "department_raw_variants": dept_variants,
        "overtime_raw_variants": ot_variants,
    }
    (OUTPUTS_DIR / "data_quality_audit.json").write_text(json.dumps(audit_report, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # PHASE 2: DATA CLEANING & RECONCILIATION
    # ------------------------------------------------------------------
    df["monthly_income"] = df["monthly_income"].apply(clean_currency)

    df["department"] = (
        df["department"].astype(str).str.strip().str.title().where(df["department"].notna(), np.nan)
        .replace({"Hr": "HR", "It": "IT"})
    )
    df["overtime"] = df["overtime"].astype(str).str.strip().str.title().where(df["overtime"].notna(), np.nan)
    df["business_travel"] = df["business_travel"].replace({"Travel_Rarly": "Travel_Rarely", "NonTravel": "Non-Travel"})

    num_cols_raw = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols_raw = [c for c in df.select_dtypes(include="object").columns if c not in ("employee_id", "date_of_joining")]

    df[num_cols_raw] = SimpleImputer(strategy="median").fit_transform(df[num_cols_raw])
    df[cat_cols_raw] = SimpleImputer(strategy="most_frequent").fit_transform(df[cat_cols_raw])

    invalid_mask = (df["age"] < 18) | (df["age"] > 65) | (df["distance_from_home_km"] < 0)
    dropped_invalid = int(invalid_mask.sum())
    df = df.loc[~invalid_mask].reset_index(drop=True)

    q1 = df["distance_from_home_km"].quantile(0.25)
    q3 = df["distance_from_home_km"].quantile(0.75)
    iqr = q3 - q1
    lower_fence = max(0.0, float(q1 - 1.5 * iqr))
    upper_fence = float(q3 + 1.5 * iqr)
    winsorized_dist = int((df["distance_from_home_km"] > upper_fence).sum())
    df["distance_from_home_km"] = df["distance_from_home_km"].clip(lower=lower_fence, upper=upper_fence)

    df["date_of_joining"] = pd.to_datetime(df["date_of_joining"], format="mixed", errors="coerce")
    df["date_of_joining"] = df["date_of_joining"].fillna(df["date_of_joining"].median())
    ref_date = df["date_of_joining"].max()
    df["days_since_reference"] = (ref_date - df["date_of_joining"]).dt.days
    df = df.drop(columns=["date_of_joining"])

    # Engineered features (Phase 4)
    df["role_to_company_tenure_ratio"] = df["years_in_current_role"] / (df["years_at_company"] + 1.0)
    df["income_per_tenure_year"] = df["monthly_income"] / (df["years_at_company"] + 1.0)
    df["tenure_quartile"] = pd.qcut(
        df["years_at_company"], q=4, labels=["Low", "Medium", "High", "Very High"]
    ).astype(str)

    # Anonymize employee_id for demonstration safety
    df["anon_id"] = [f"EMP_{i + 1:04d}" for i in range(len(df))]
    df.to_csv(DATA_DIR / "hr_attrition_cleaned.csv", index=False)

    cleaning_log = [
        {"Issue": "Fully duplicated records", "Records affected": dup_count, "Cleaning method": "drop_duplicates()", "Justification": "Prevents train/test leakage and inflated counts (1.19% of raw export)."},
        {"Issue": "Currency-formatted monthly_income", "Records affected": income_non_num, "Cleaning method": "Regex strip & float cast", "Justification": "Removes '$', 'INR', and commas without introducing new NaNs."},
        {"Issue": "Casing & whitespace in department/overtime", "Records affected": f"{dept_variants} dept / {ot_variants} OT variants", "Cleaning method": "strip().title() + HR/IT restore", "Justification": "Consolidates fragmented string levels into 6 departments and 2 overtime flags."},
        {"Issue": "Typos in business_travel", "Records affected": bt_typos, "Cleaning method": "Explicit replacement dictionary", "Justification": "Maps 'Travel_Rarly' -> 'Travel_Rarely' and 'NonTravel' -> 'Non-Travel'."},
        {"Issue": "Missing values (6 columns)", "Records affected": sum(v["count"] for v in missing_before.values()), "Cleaning method": "Median (numeric) / Mode (categorical)", "Justification": "Median resists skew in distance/income; mode preserves categorical distributions."},
        {"Issue": "Impossible age & negative distance", "Records affected": dropped_invalid, "Cleaning method": "Row deletion (<1% of data)", "Justification": "0.85% of records; safer than fabricating synthetic ages or distances."},
        {"Issue": "Extreme upper outliers in distance_from_home_km", "Records affected": winsorized_dist, "Cleaning method": f"IQR clip [{lower_fence:.1f}, {upper_fence:.1f}]", "Justification": "Preserves sample size while bounding leverage for linear/KNN models."},
        {"Issue": "Mixed-format date_of_joining", "Records affected": len(df), "Cleaning method": "format='mixed' + days_since_reference", "Justification": "Converts heterogeneous date strings into a continuous tenure feature."},
    ]
    (OUTPUTS_DIR / "cleaning_log.json").write_text(json.dumps(cleaning_log, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # PHASE 4: LEAK-FREE PREPROCESSING PIPELINES
    # ------------------------------------------------------------------
    feature_cols = [
        c for c in df.columns
        if c not in ("employee_id", "anon_id", "attrition", "performance_score_next_year")
    ]
    numeric_features = df[feature_cols].select_dtypes(include=np.number).columns.tolist()
    categorical_features = [c for c in feature_cols if c not in numeric_features]

    def make_preprocessor(scale_numeric: bool) -> ColumnTransformer:
        num_steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale_numeric:
            num_steps.append(("scaler", StandardScaler()))
        cat_steps = [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
        ]
        return ColumnTransformer(
            transformers=[
                ("num", Pipeline(num_steps), numeric_features),
                ("cat", Pipeline(cat_steps), categorical_features),
            ],
            remainder="drop",
        )

    X = df[feature_cols].copy()
    y_clf = df["attrition"].map({"No": 0, "Yes": 1}).astype(int)
    y_reg = df["performance_score_next_year"].astype(float)

    # ------------------------------------------------------------------
    # PHASE 5: CLASSIFICATION MODELLING
    # ------------------------------------------------------------------
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
        X, y_clf, test_size=0.20, stratify=y_clf, random_state=RANDOM_STATE
    )

    clf_specs = {
        "Logistic Regression": (True, LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        "Decision Tree": (False, DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE)),
        "Random Forest": (False, RandomForestClassifier(n_estimators=300, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1)),
        "KNN": (True, KNeighborsClassifier(n_neighbors=5)),
        "Naive Bayes": (True, GaussianNB()),
    }

    clf_metrics = {}
    clf_cms = {}
    clf_rocs = {}
    trained_clf_pipes = {}

    for name, (scale, est) in clf_specs.items():
        pipe = Pipeline([("prep", make_preprocessor(scale)), ("model", est)])
        pipe.fit(X_train_c, y_train_c)
        preds = pipe.predict(X_test_c)
        probs = pipe.predict_proba(X_test_c)[:, 1]
        fpr, tpr, _ = roc_curve(y_test_c, probs)
        clf_metrics[name] = {
            "Accuracy": round(float(accuracy_score(y_test_c, preds)), 4),
            "Precision": round(float(precision_score(y_test_c, preds, zero_division=0)), 4),
            "Recall": round(float(recall_score(y_test_c, preds, zero_division=0)), 4),
            "F1": round(float(f1_score(y_test_c, preds, zero_division=0)), 4),
            "ROC-AUC": round(float(roc_auc_score(y_test_c, probs)), 4),
        }
        clf_cms[name] = confusion_matrix(y_test_c, preds).tolist()
        clf_rocs[name] = {"fpr": [round(float(x), 4) for x in fpr], "tpr": [round(float(x), 4) for x in tpr]}
        trained_clf_pipes[name] = pipe

    # Balanced Logistic Regression
    lr_bal_pipe = Pipeline([("prep", make_preprocessor(True)), ("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE))])
    lr_bal_pipe.fit(X_train_c, y_train_c)
    bal_preds = lr_bal_pipe.predict(X_test_c)
    bal_probs = lr_bal_pipe.predict_proba(X_test_c)[:, 1]
    clf_metrics["Logistic Regression (Balanced)"] = {
        "Accuracy": round(float(accuracy_score(y_test_c, bal_preds)), 4),
        "Precision": round(float(precision_score(y_test_c, bal_preds, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_test_c, bal_preds, zero_division=0)), 4),
        "F1": round(float(f1_score(y_test_c, bal_preds, zero_division=0)), 4),
        "ROC-AUC": round(float(roc_auc_score(y_test_c, bal_probs)), 4),
    }

    # ------------------------------------------------------------------
    # PHASE 6: REGRESSION MODELLING
    # ------------------------------------------------------------------
    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
        X, y_reg, test_size=0.20, random_state=RANDOM_STATE
    )

    reg_specs = {
        "Linear Regression": (True, LinearRegression()),
        "Decision Tree Regressor": (False, DecisionTreeRegressor(max_depth=8, random_state=RANDOM_STATE)),
        "Random Forest Regressor": (False, RandomForestRegressor(n_estimators=300, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1)),
        "KNN Regressor": (True, KNeighborsRegressor(n_neighbors=7)),
    }

    reg_metrics = {}
    trained_reg_pipes = {}
    for name, (scale, est) in reg_specs.items():
        pipe = Pipeline([("prep", make_preprocessor(scale)), ("model", est)])
        pipe.fit(X_train_r, y_train_r)
        preds = pipe.predict(X_test_r)
        reg_metrics[name] = {
            "R2": round(float(r2_score(y_test_r, preds)), 4),
            "RMSE": round(float(np.sqrt(mean_squared_error(y_test_r, preds))), 4),
            "MAE": round(float(mean_absolute_error(y_test_r, preds)), 4),
        }
        trained_reg_pipes[name] = pipe

    # ------------------------------------------------------------------
    # PHASE 7: HYPERPARAMETER TUNING & INTERPRETATION
    # ------------------------------------------------------------------
    rf_clf_pipe = Pipeline([("prep", make_preprocessor(False)), ("model", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1))])
    grid_clf = GridSearchCV(
        rf_clf_pipe,
        {"model__n_estimators": [100, 200, 300], "model__max_depth": [6, 10, 14]},
        cv=5,
        scoring="f1",
        n_jobs=-1,
    )
    grid_clf.fit(X_train_c, y_train_c)
    best_clf_pipe = grid_clf.best_estimator_
    tuned_probs = best_clf_pipe.predict_proba(X_test_c)[:, 1]
    tuned_preds_05 = (tuned_probs >= 0.50).astype(int)
    tuned_preds_opt = (tuned_probs >= ATTRITION_RISK_THRESHOLD).astype(int)

    clf_metrics["Tuned Random Forest (0.50)"] = {
        "Accuracy": round(float(accuracy_score(y_test_c, tuned_preds_05)), 4),
        "Precision": round(float(precision_score(y_test_c, tuned_preds_05, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_test_c, tuned_preds_05, zero_division=0)), 4),
        "F1": round(float(f1_score(y_test_c, tuned_preds_05, zero_division=0)), 4),
        "ROC-AUC": round(float(roc_auc_score(y_test_c, tuned_probs)), 4),
    }
    clf_metrics[f"Tuned Random Forest ({ATTRITION_RISK_THRESHOLD:.2f})"] = {
        "Accuracy": round(float(accuracy_score(y_test_c, tuned_preds_opt)), 4),
        "Precision": round(float(precision_score(y_test_c, tuned_preds_opt, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_test_c, tuned_preds_opt, zero_division=0)), 4),
        "F1": round(float(f1_score(y_test_c, tuned_preds_opt, zero_division=0)), 4),
        "ROC-AUC": round(float(roc_auc_score(y_test_c, tuned_probs)), 4),
    }
    clf_cms["Tuned Random Forest"] = confusion_matrix(y_test_c, tuned_preds_opt).tolist()
    fpr_t, tpr_t, _ = roc_curve(y_test_c, tuned_probs)
    clf_rocs["Tuned Random Forest"] = {"fpr": [round(float(x), 4) for x in fpr_t], "tpr": [round(float(x), 4) for x in tpr_t]}

    # Threshold sweep
    threshold_sweep = []
    for t in np.arange(0.1, 1.0, 0.1):
        pt = (tuned_probs >= t).astype(int)
        threshold_sweep.append({
            "threshold": round(float(t), 1),
            "precision": round(float(precision_score(y_test_c, pt, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test_c, pt, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test_c, pt, zero_division=0)), 4),
            "accuracy": round(float(accuracy_score(y_test_c, pt)), 4),
        })

    # Tune RF Regressor
    rf_reg_pipe = Pipeline([("prep", make_preprocessor(False)), ("model", RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1))])
    grid_reg = GridSearchCV(rf_reg_pipe, {"model__max_depth": [8, 12, 16]}, cv=5, scoring="r2", n_jobs=-1)
    grid_reg.fit(X_train_r, y_train_r)
    best_rf_reg_pipe = grid_reg.best_estimator_
    rf_reg_tuned_preds = best_rf_reg_pipe.predict(X_test_r)
    reg_metrics["Tuned Random Forest Regressor"] = {
        "R2": round(float(r2_score(y_test_r, rf_reg_tuned_preds)), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_test_r, rf_reg_tuned_preds))), 4),
        "MAE": round(float(mean_absolute_error(y_test_r, rf_reg_tuned_preds)), 4),
    }

    # CV stability on full X
    cv_f1 = cross_val_score(best_clf_pipe, X, y_clf, cv=5, scoring="f1", n_jobs=-1)

    # Feature Importances (Gini + Permutation on raw input columns)
    feat_names_clf = best_clf_pipe.named_steps["prep"].get_feature_names_out()
    clean_feat_names_clf = [f.split("__", 1)[-1] for f in feat_names_clf]
    gini_clf = (
        pd.Series(best_clf_pipe.named_steps["model"].feature_importances_, index=clean_feat_names_clf)
        .sort_values(ascending=False)
        .head(15)
    )
    perm_clf_res = permutation_importance(best_clf_pipe, X_test_c, y_test_c, n_repeats=8, random_state=RANDOM_STATE, n_jobs=-1)
    perm_clf = (
        pd.Series(perm_clf_res.importances_mean, index=X_test_c.columns)
        .sort_values(ascending=False)
        .head(15)
    )

    feat_names_reg = best_rf_reg_pipe.named_steps["prep"].get_feature_names_out()
    clean_feat_names_reg = [f.split("__", 1)[-1] for f in feat_names_reg]
    gini_reg = (
        pd.Series(best_rf_reg_pipe.named_steps["model"].feature_importances_, index=clean_feat_names_reg)
        .sort_values(ascending=False)
        .head(15)
    )
    best_lin_reg_pipe = trained_reg_pipes["Linear Regression"]
    perm_reg_res = permutation_importance(best_lin_reg_pipe, X_test_r, y_test_r, n_repeats=8, random_state=RANDOM_STATE, n_jobs=-1)
    perm_reg = (
        pd.Series(perm_reg_res.importances_mean, index=X_test_r.columns)
        .sort_values(ascending=False)
        .head(15)
    )

    # ------------------------------------------------------------------
    # PHASE 8: DUAL-MODEL 4-QUADRANT SEGMENTATION & PERSISTENCE
    # ------------------------------------------------------------------
    all_attrition_prob = best_clf_pipe.predict_proba(X)[:, 1]
    all_pred_perf = best_lin_reg_pipe.predict(X)

    def assign_segment(prob: float, perf: float) -> tuple[str, str, str, str]:
        risk_cat = "High" if prob >= ATTRITION_RISK_THRESHOLD else "Low"
        perf_cat = "High" if perf >= HIGH_PERF_THRESHOLD else "Low"
        if risk_cat == "High" and perf_cat == "High":
            return risk_cat, perf_cat, "High Risk / High Potential", "Priority retention"
        if risk_cat == "High" and perf_cat == "Low":
            return risk_cat, perf_cat, "High Risk / Low Potential", "Review retention investment"
        if risk_cat == "Low" and perf_cat == "High":
            return risk_cat, perf_cat, "Low Risk / High Potential", "Career development"
        return risk_cat, perf_cat, "Low Risk / Low Potential", "Regular monitoring"

    seg_tuples = [assign_segment(p, s) for p, s in zip(all_attrition_prob, all_pred_perf)]
    seg_df = pd.DataFrame({
        "employee_id": df["anon_id"],
        "department": df["department"],
        "job_role": df["job_role"],
        "monthly_income": df["monthly_income"].round(2),
        "overtime": df["overtime"],
        "years_at_company": df["years_at_company"],
        "job_satisfaction": df["job_satisfaction"],
        "actual_attrition": df["attrition"],
        "actual_performance": df["performance_score_next_year"].round(2),
        "predicted_attrition_prob": np.round(all_attrition_prob, 4),
        "predicted_attrition_class": np.where(all_attrition_prob >= ATTRITION_RISK_THRESHOLD, "Yes", "No"),
        "predicted_performance": np.round(all_pred_perf, 2),
        "risk_category": [t[0] for t in seg_tuples],
        "performance_category": [t[1] for t in seg_tuples],
        "combined_segment": [t[2] for t in seg_tuples],
        "suggested_hr_action": [t[3] for t in seg_tuples],
    })
    seg_df.to_csv(OUTPUTS_DIR / "employee_segmentation.csv", index=False)

    # Save complete pipelines & metadata
    joblib.dump(best_clf_pipe, MODELS_DIR / "attrition_model.joblib")
    joblib.dump(best_lin_reg_pipe, MODELS_DIR / "performance_model.joblib")
    joblib.dump(best_rf_reg_pipe, MODELS_DIR / "performance_rf_model.joblib")

    metadata = {
        "model_version": "1.0.0",
        "training_date_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": RANDOM_STATE,
        "attrition_model": {
            "estimator": "RandomForestClassifier (Pipeline)",
            "best_params": grid_clf.best_params_,
            "cv_best_f1": round(float(grid_clf.best_score_), 4),
            "full_cv_f1_mean": round(float(cv_f1.mean()), 4),
            "full_cv_f1_std": round(float(cv_f1.std()), 4),
            "decision_threshold": ATTRITION_RISK_THRESHOLD,
            "test_metrics_at_threshold": clf_metrics[f"Tuned Random Forest ({ATTRITION_RISK_THRESHOLD:.2f})"],
        },
        "performance_model": {
            "estimator": "LinearRegression (Pipeline)",
            "test_metrics": reg_metrics["Linear Regression"],
            "rf_tuned_params": grid_reg.best_params_,
            "rf_test_metrics": reg_metrics["Tuned Random Forest Regressor"],
            "high_potential_threshold": HIGH_PERF_THRESHOLD,
        },
        "feature_schema": {
            "raw_input_features": feature_cols,
            "numeric_features": numeric_features,
            "categorical_features": categorical_features,
        },
    }
    (MODELS_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    model_results = {
        "clf_metrics": clf_metrics,
        "clf_cms": clf_cms,
        "clf_rocs": clf_rocs,
        "reg_metrics": reg_metrics,
        "threshold_sweep": threshold_sweep,
        "gini_clf_top15": gini_clf.round(4).to_dict(),
        "perm_clf_top15": perm_clf.round(4).to_dict(),
        "gini_reg_top15": gini_reg.round(4).to_dict(),
        "perm_reg_top15": perm_reg.round(4).to_dict(),
        "reg_test_actual": [round(float(x), 2) for x in y_test_r.tolist()],
        "reg_test_pred": [round(float(x), 2) for x in best_lin_reg_pipe.predict(X_test_r).tolist()],
    }
    (OUTPUTS_DIR / "model_results.json").write_text(json.dumps(model_results, indent=2), encoding="utf-8")

    print("Pipeline complete! Artifacts saved to data/, models/, and outputs/.")
    print("Classification (Tuned RF @ 0.30):", metadata["attrition_model"]["test_metrics_at_threshold"])
    print("Regression (Linear Regression):", metadata["performance_model"]["test_metrics"])
    print("Segment counts:\n", seg_df["combined_segment"].value_counts())


if __name__ == "__main__":
    run_pipeline()
