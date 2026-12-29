# HR Intelligence — Employee Attrition & Forward Performance Modelling

**III Year Engineering — Advanced Machine Learning Capstone**  
*Fortune-500 Manufacturing Client Scenario (HCLTech People Analytics CoE)*

🌐 **Live Web App:** [HR Intelligence — Attrition & Performance (Streamlit)](https://sankalpjaiswal013-ops-hr-employee-attrition-perf-codeapp-vcqere.streamlit.app/)

## Overview
This project solves a dual-target HR analytics problem:
1. **Classification (`attrition`):** Predicts employee flight risk (`Yes`/`No`) for monthly HRBP intervention.
2. **Regression (`performance_score_next_year`):** Forecasts next-cycle performance (`0–100`) so retention budgets focus on **High-Risk / High-Potential** employees.

## Project Structure
- `hr_attrition_performance.csv` — Raw HRIS export (5,566 rows × 27 columns)
- `hr_ML_Project_QUESTIONS.ipynb` — Original 102-question capstone notebook
- `data/hr_attrition_cleaned.csv` — Reconciled dataset (5,453 rows, 0 missing values)
- `code/` — Application & pipeline source code (`app.py`, `train_pipeline.py`, `predict.py`)
- `models/` — Persisted Scikit-learn `Pipeline`s & `.pkl` models (`attrition_model.joblib`, `performance_model.joblib`, `model_metadata.json`)
- `outputs/` — Segmentation CSV, audit/cleaning logs, `graphs/`, `screenshots/`, and HTML exports
- `technical_notebooks/` — Complete 102-question technical documentation & answer-cell notebook (`.ipynb` & `.html`)

## Quick Start
```powershell
# 1. Re-run end-to-end ML pipeline (optional; artifacts already generated)
python code/train_pipeline.py

# 2. Launch the interactive Streamlit web application
streamlit run code/app.py
```

## Key Results
- **Attrition (Tuned Random Forest @ 0.30 threshold):** Accuracy `87.53%`, ROC-AUC `0.8954`, Recall `0.7108`, F1 `0.6808`
- **Performance (Linear Regression):** $R^2$ `0.3951`, RMSE `8.0705`, MAE `6.3967`
- **High-Risk / High-Potential Segment:** `520` employees flagged for priority retention
