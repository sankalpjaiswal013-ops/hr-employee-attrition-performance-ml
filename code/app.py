"""HR INTELLIGENCE — Employee Attrition & Performance Analytics (Streamlit App)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict import load_metadata, predict_single_employee

ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = ROOT / "data" / "hr_attrition_cleaned.csv"
SEG_CSV = ROOT / "outputs" / "employee_segmentation.csv"
AUDIT_JSON = ROOT / "outputs" / "data_quality_audit.json"
CLEAN_LOG_JSON = ROOT / "outputs" / "cleaning_log.json"
RESULTS_JSON = ROOT / "outputs" / "model_results.json"
AGG_JSON = ROOT / "outputs" / "aggregated_dashboard_data.json"
GRAPHS_DIR = ROOT / "outputs" / "graphs"

st.set_page_config(
    page_title="HR Intelligence — Attrition & Performance",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle enterprise SaaS styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .hero-banner {
        background: linear-gradient(135deg, #0f4c81 0%, #1e3a5f 100%);
        color: #ffffff;
        padding: 1.4rem 1.8rem;
        border-radius: 12px;
        margin-bottom: 1.25rem;
    }
    .hero-banner h1 { margin: 0; font-size: 1.65rem; font-weight: 700; color: #ffffff; }
    .hero-banner p { margin: 0.35rem 0 0 0; font-size: 0.95rem; color: #dbeafe; }
    .badge-priority { background:#fee2e2; color:#991b1b; padding:4px 10px; border-radius:999px; font-weight:600; font-size:0.85rem; }
    .badge-review { background:#fef3c7; color:#92400e; padding:4px 10px; border-radius:999px; font-weight:600; font-size:0.85rem; }
    .badge-develop { background:#dcfce7; color:#166534; padding:4px 10px; border-radius:999px; font-weight:600; font-size:0.85rem; }
    .badge-monitor { background:#e2e8f0; color:#334155; padding:4px 10px; border-radius:999px; font-weight:600; font-size:0.85rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

SEGMENT_COLORS = {
    "High Risk / High Potential": "#dc2626",
    "High Risk / Low Potential": "#d97706",
    "Low Risk / High Potential": "#15803d",
    "Low Risk / Low Potential": "#64748b",
}


@st.cache_data
def load_datasets() -> tuple[pd.DataFrame | None, pd.DataFrame | None, dict, list, dict, dict]:
    df = pd.read_csv(DATA_CSV) if DATA_CSV.exists() else None
    seg = pd.read_csv(SEG_CSV) if SEG_CSV.exists() else None
    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    clean_log = json.loads(CLEAN_LOG_JSON.read_text(encoding="utf-8"))
    results = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    agg = json.loads(AGG_JSON.read_text(encoding="utf-8"))
    return df, seg, audit, clean_log, results, agg


df, seg_df, audit_data, clean_log_data, results_data, agg_data = load_datasets()
model_meta = load_metadata()
RISK_THRESH = float(model_meta["attrition_model"]["decision_threshold"])
PERF_THRESH = float(model_meta["performance_model"]["high_potential_threshold"])
HAS_CSV_DATA = (df is not None) and (seg_df is not None)

# Sidebar Navigation
with st.sidebar:
    st.markdown("## HR INTELLIGENCE")
    st.caption("Employee Attrition & Performance Analytics")
    st.divider()
    pages = [
        "Executive Overview",
        "Employee Analytics",
        "Attrition Intelligence",
        "Performance Forecasting",
        "Employee Risk Segmentation",
        "Model Performance",
        "Feature Importance",
        "Prediction Studio",
        "Data Quality & Insights",
        "About the Project",
    ]
    page = st.radio("Navigation", pages, label_visibility="collapsed")
    st.divider()
    st.info(
        f"Risk Cutoff: **P(Attrition) >= {RISK_THRESH:.2f}**\n\n"
        f"High-Potential Cutoff: **Perf >= {PERF_THRESH:.0f}**",
        icon=":material/tune:",
    )
    st.caption("Note: Predictions are statistical estimates, not confirmed outcomes.")


def render_banner(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="hero-banner"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def require_csv_data() -> bool:
    if not HAS_CSV_DATA:
        st.info(
            "Confidential employee-level CSV files are excluded from this public deployment. "
            "Use **Prediction Studio**, **Model Performance**, **Feature Importance**, and **Data Quality & Insights** "
            "which run directly from the persisted models and aggregated metrics.",
            icon=":material/lock:",
        )
        return False
    return True


# ======================================================================
# PAGE 1 — EXECUTIVE OVERVIEW
# ======================================================================
if page == "Executive Overview":
    render_banner(
        "Executive Overview",
        "Unified attrition risk and forward performance intelligence across 5,453 reconciled employees.",
    )

    k = agg_data["kpis"]
    total_emp = k["total_employees"]
    actual_attr_rate = k["observed_attrition_rate"]
    high_risk_cnt = k["high_risk_count"]
    high_perf_cnt = k["high_perf_count"]
    priority_cnt = k["priority_count"]
    avg_pred_perf = k["avg_pred_perf"]

    with st.container(horizontal=True):
        st.metric("Total Employees Analysed", f"{total_emp:,}", border=True)
        st.metric("Observed Attrition Rate", f"{actual_attr_rate:.1f}%", border=True)
        st.metric("High Attrition Risk", f"{high_risk_cnt:,}", f"{high_risk_cnt/total_emp*100:.1f}% of workforce", border=True)
        st.metric("High-Potential Employees", f"{high_perf_cnt:,}", f"{high_perf_cnt/total_emp*100:.1f}% of workforce", border=True)
        st.metric("High-Risk / High-Potential", f"{priority_cnt:,}", "Priority retention", border=True)
        st.metric("Avg Predicted Performance", f"{avg_pred_perf:.1f} / 100", border=True)

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.subheader("Department-wise Attrition & High-Risk Rate")
            dept_stats = pd.DataFrame(agg_data["dept_summary"])
            fig = px.bar(
                dept_stats.melt(id_vars="department", value_vars=["observed_attrition_pct", "flagged_high_risk_pct"]),
                x="department",
                y="value",
                color="variable",
                barmode="group",
                labels={"value": "Rate (%)", "department": "Department", "variable": "Metric"},
            )
            fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), legend=dict(orientation="h", y=1.12))
            st.plotly_chart(fig, width="stretch")

    with c2:
        with st.container(border=True):
            st.subheader("Workforce Segmentation Breakdown")
            seg_counts = pd.DataFrame(list(agg_data["seg_counts"].items()), columns=["Segment", "Count"])
            fig2 = px.bar(
                seg_counts,
                x="Count",
                y="Segment",
                orientation="h",
                color="Segment",
                color_discrete_map=SEGMENT_COLORS,
                text="Count",
            )
            fig2.update_layout(showlegend=False, margin=dict(t=10, b=10, l=10, r=10))
            st.plotly_chart(fig2, width="stretch")

    with st.container(border=True):
        st.subheader("Key Executive Insights")
        st.markdown(
            f"""
            - **Targeted Retention Efficiency:** Rather than spreading retention budget across all **{total_emp:,}** employees (or all **{high_risk_cnt:,}** flight risks), dual-model segmentation isolates **{priority_cnt:,} High-Risk / High-Potential employees** ({priority_cnt/total_emp*100:.1f}%) for **Priority retention**.
            - **Primary Attrition Drivers:** Compensation (`monthly_income`, `income_per_tenure_year`), tenure (`years_at_company`), and `overtime` dominate attrition risk.
            - **Primary Performance Drivers:** `job_satisfaction`, `training_hours_last_year`, and `work_life_balance` lead next-cycle performance forecasts—providing concrete, non-pay levers for HRBPs.
            """
        )

# ======================================================================
# PAGE 2 — EMPLOYEE ANALYTICS
# ======================================================================
elif page == "Employee Analytics":
    render_banner(
        "Employee Analytics",
        "Workforce demographics, compensation, tenure, satisfaction, and overtime exploration.",
    )

    if HAS_CSV_DATA:
        f1, f2, f3 = st.columns(3)
        depts = f1.multiselect("Department", sorted(df["department"].unique()), default=sorted(df["department"].unique()))
        roles = f2.multiselect("Job Role", sorted(df["job_role"].unique()), default=sorted(df["job_role"].unique()))
        ot_filter = f3.segmented_control("Overtime", ["All", "Yes", "No"], default="All")

        fdf = df[df["department"].isin(depts) & df["job_role"].isin(roles)]
        if ot_filter != "All":
            fdf = fdf[fdf["overtime"] == ot_filter]

        st.caption(f"Showing **{len(fdf):,}** of **{len(df):,}** employees.")

        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):
                st.subheader("Department & Job Role Distribution")
                fig = px.histogram(fdf, y="job_role", color="department", barmode="stack")
                fig.update_layout(margin=dict(t=10, b=10, l=10, r=10))
                st.plotly_chart(fig, width="stretch")

        with c2:
            with st.container(border=True):
                st.subheader("Monthly Income Distribution by Attrition")
                fig = px.histogram(fdf, x="monthly_income", color="attrition", nbins=35, barmode="overlay", opacity=0.7)
                fig.update_layout(margin=dict(t=10, b=10, l=10, r=10))
                st.plotly_chart(fig, width="stretch")

        c3, c4 = st.columns(2)
        with c3:
            with st.container(border=True):
                st.subheader("Tenure vs. Age Distribution")
                fig = px.histogram(fdf, x="years_at_company", color="overtime", nbins=25, barmode="group")
                fig.update_layout(margin=dict(t=10, b=10, l=10, r=10))
                st.plotly_chart(fig, width="stretch")

        with c4:
            with st.container(border=True):
                st.subheader("Job Satisfaction & Overtime Attrition Rate")
                sat_ot = (
                    fdf.groupby(["job_satisfaction", "overtime"], as_index=False)
                    .agg(attrition_rate=("attrition", lambda s: round((s == "Yes").mean() * 100, 1)))
                )
                fig = px.line(sat_ot, x="job_satisfaction", y="attrition_rate", color="overtime", markers=True)
                fig.update_layout(yaxis_title="Attrition Rate (%)", margin=dict(t=10, b=10, l=10, r=10))
                st.plotly_chart(fig, width="stretch")
    else:
        st.caption("Showing aggregated workforce distributions (5,453 employees; raw row-level CSVs excluded for confidentiality).")
        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):
                st.subheader("Department & Job Role Distribution")
                rd_df = pd.DataFrame(agg_data["role_dept"])
                fig = px.bar(rd_df, y="job_role", x="count", color="department", orientation="h", barmode="stack")
                fig.update_layout(margin=dict(t=10, b=10, l=10, r=10))
                st.plotly_chart(fig, width="stretch")
        with c2:
            with st.container(border=True):
                st.subheader("Monthly Income Distribution by Attrition")
                fig = go.Figure()
                for cls_lbl, clr in [("No", "#0f4c81"), ("Yes", "#dc2626")]:
                    h = agg_data["income_hist"][cls_lbl]
                    fig.add_trace(go.Bar(x=h["x"], y=h["y"], name=f"Attrition={cls_lbl}", opacity=0.7))
                fig.update_layout(barmode="overlay", xaxis_title="Monthly Income", yaxis_title="Count", margin=dict(t=10, b=10, l=10, r=10))
                st.plotly_chart(fig, width="stretch")

        c3, c4 = st.columns(2)
        with c3:
            with st.container(border=True):
                st.subheader("Years at Company by Overtime")
                fig = go.Figure()
                for ot_lbl in ["No", "Yes"]:
                    h = agg_data["tenure_hist"][ot_lbl]
                    fig.add_trace(go.Bar(x=h["x"], y=h["y"], name=f"Overtime={ot_lbl}"))
                fig.update_layout(barmode="group", xaxis_title="Years at Company", yaxis_title="Count", margin=dict(t=10, b=10, l=10, r=10))
                st.plotly_chart(fig, width="stretch")
        with c4:
            with st.container(border=True):
                st.subheader("Job Satisfaction & Overtime Attrition Rate")
                sat_df = pd.DataFrame(agg_data["sat_ot"])
                fig = px.line(sat_df, x="job_satisfaction", y="attrition_rate", color="overtime", markers=True)
                fig.update_layout(yaxis_title="Attrition Rate (%)", margin=dict(t=10, b=10, l=10, r=10))
                st.plotly_chart(fig, width="stretch")

# ======================================================================
# PAGE 3 — ATTRITION INTELLIGENCE
# ======================================================================
elif page == "Attrition Intelligence":
    render_banner(
        "Attrition Intelligence",
        "Predicted flight-risk probabilities, department risk comparisons, confusion matrix, and ROC analysis.",
    )

    m = model_meta["attrition_model"]["test_metrics_at_threshold"]
    with st.container(horizontal=True):
        st.metric("Test Accuracy", f"{m['Accuracy']*100:.2f}%", "Target >= 83%", border=True)
        st.metric("Test ROC-AUC", f"{m['ROC-AUC']:.4f}", "Target >= 0.78", border=True)
        st.metric("Test Recall (Yes)", f"{m['Recall']:.4f}", "Target >= 0.60", border=True)
        st.metric("Test Precision", f"{m['Precision']:.4f}", border=True)
        st.metric("Test F1-Score", f"{m['F1']:.4f}", border=True)

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.subheader("Predicted Attrition Probability Distribution")
            fig = go.Figure()
            for cls_lbl in ["No", "Yes"]:
                h = agg_data["prob_hist"][cls_lbl]
                fig.add_trace(go.Bar(x=h["x"], y=h["y"], name=f"Actual={cls_lbl}", opacity=0.72))
            fig.add_vline(x=RISK_THRESH, line_dash="dash", line_color="#dc2626", annotation_text=f"Threshold {RISK_THRESH}")
            fig.update_layout(barmode="overlay", xaxis_title="Predicted P(Attrition)", yaxis_title="Count", margin=dict(t=20, b=10, l=10, r=10))
            st.plotly_chart(fig, width="stretch")

    with c2:
        with st.container(border=True):
            st.subheader("Confusion Matrix (Tuned Random Forest @ 0.30)")
            cm = np.array(results_data["clf_cms"]["Tuned Random Forest"])
            fig = px.imshow(
                cm,
                text_auto=True,
                x=["Predicted No", "Predicted Yes"],
                y=["Actual No", "Actual Yes"],
                color_continuous_scale="Blues",
            )
            fig.update_layout(margin=dict(t=10, b=10, l=10, r=10))
            st.plotly_chart(fig, width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        with st.container(border=True):
            st.subheader("ROC Curve Comparison")
            fig = go.Figure()
            for name in ["Tuned Random Forest", "Logistic Regression", "Decision Tree", "Naive Bayes", "KNN"]:
                roc = results_data["clf_rocs"][name]
                auc_key = f"Tuned Random Forest ({RISK_THRESH:.2f})" if name == "Tuned Random Forest" else name
                auc_val = results_data["clf_metrics"][auc_key]["ROC-AUC"]
                fig.add_trace(go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", name=f"{name} (AUC={auc_val:.3f})"))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), name="Random"))
            fig.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", margin=dict(t=10, b=10, l=10, r=10))
            st.plotly_chart(fig, width="stretch")

    with c4:
        with st.container(border=True):
            st.subheader("Department High-Risk Share (%)")
            dept_risk = pd.DataFrame(agg_data["dept_summary"])
            fig = px.bar(dept_risk, x="department", y="flagged_high_risk_pct", color="avg_prob", color_continuous_scale="Reds")
            fig.update_layout(yaxis_title="Flagged High-Risk (%)", margin=dict(t=10, b=10, l=10, r=10))
            st.plotly_chart(fig, width="stretch")

# ======================================================================
# PAGE 4 — PERFORMANCE FORECASTING
# ======================================================================
elif page == "Performance Forecasting":
    render_banner(
        "Performance Forecasting",
        "Next-cycle performance_score_next_year predictions, department benchmarks, and regression diagnostics.",
    )

    rm = model_meta["performance_model"]["test_metrics"]
    with st.container(horizontal=True):
        st.metric("Best Regressor", "Linear Regression", border=True)
        st.metric("Test R²", f"{rm['R2']:.4f}", "Stretch target >= 0.68", border=True)
        st.metric("Test RMSE", f"{rm['RMSE']:.2f}", "Target <= 10.5 (Pass)", border=True)
        st.metric("Test MAE", f"{rm['MAE']:.2f}", border=True)
        st.metric("High-Potential (>= 75)", f"{agg_data['kpis']['high_perf_count']:,}", border=True)

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.subheader("Predicted Performance Distribution")
            fig = go.Figure()
            for cat in ["Low", "High"]:
                h = agg_data["perf_hist"][cat]
                fig.add_trace(go.Bar(x=h["x"], y=h["y"], name=f"{cat} Potential"))
            fig.add_vline(x=PERF_THRESH, line_dash="dash", line_color="#15803d", annotation_text=f"High-Pot >= {PERF_THRESH:.0f}")
            fig.update_layout(barmode="stack", xaxis_title="Predicted Score", yaxis_title="Count", margin=dict(t=20, b=10, l=10, r=10))
            st.plotly_chart(fig, width="stretch")

    with c2:
        with st.container(border=True):
            st.subheader("Department-wise Predicted Performance (Quartiles)")
            box_df = pd.DataFrame(agg_data["dept_perf_box"])
            fig = go.Figure()
            for _, row in box_df.iterrows():
                fig.add_trace(go.Box(
                    name=row["department"],
                    q1=[row["q1"]], median=[row["median"]], q3=[row["q3"]],
                    lowerfence=[row["min"]], upperfence=[row["max"]],
                ))
            fig.update_layout(showlegend=False, yaxis_title="Predicted Performance", margin=dict(t=10, b=10, l=10, r=10))
            st.plotly_chart(fig, width="stretch")

    with st.container(border=True):
        st.subheader("Test Set: Actual vs. Predicted Performance")
        act = results_data["reg_test_actual"]
        pred = results_data["reg_test_pred"]
        fig = px.scatter(x=act, y=pred, opacity=0.45, labels={"x": "Actual Score", "y": "Predicted Score"})
        mn, mx = min(act), max(act)
        fig.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx], mode="lines", line=dict(color="#dc2626", dash="dash"), name="Ideal (y=x)"))
        fig.update_layout(margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(fig, width="stretch")

# ======================================================================
# PAGE 5 — EMPLOYEE RISK SEGMENTATION (CORE FEATURE)
# ======================================================================
elif page == "Employee Risk Segmentation":
    render_banner(
        "Employee Risk Segmentation",
        "Four-quadrant dual-model targeting combining Attrition Risk (X) and Predicted Performance (Y).",
    )

    if HAS_CSV_DATA:
        c_f1, c_f2 = st.columns(2)
        seg_filter = c_f1.multiselect(
            "Filter Segments",
            list(SEGMENT_COLORS.keys()),
            default=list(SEGMENT_COLORS.keys()),
        )
        dept_seg_filter = c_f2.multiselect(
            "Filter Departments",
            sorted(seg_df["department"].unique()),
            default=sorted(seg_df["department"].unique()),
        )
        s_view = seg_df[seg_df["combined_segment"].isin(seg_filter) & seg_df["department"].isin(dept_seg_filter)]
        sample_plot = s_view.sample(n=min(2000, len(s_view)), random_state=42)
        fig = px.scatter(
            sample_plot,
            x="predicted_attrition_prob",
            y="predicted_performance",
            color="combined_segment",
            color_discrete_map=SEGMENT_COLORS,
            hover_data=["employee_id", "department", "job_role", "monthly_income", "suggested_hr_action"],
            opacity=0.65,
            labels={
                "predicted_attrition_prob": "Predicted Attrition Risk Probability",
                "predicted_performance": "Predicted Next-Year Performance (0-100)",
                "combined_segment": "Employee Segment",
            },
        )
    else:
        qp = agg_data["quadrant_points"]
        q_df = pd.DataFrame({
            "predicted_attrition_prob": qp["x"],
            "predicted_performance": qp["y"],
            "combined_segment": qp["segment"],
        })
        seg_filter = st.multiselect(
            "Filter Segments",
            list(SEGMENT_COLORS.keys()),
            default=list(SEGMENT_COLORS.keys()),
        )
        q_df = q_df[q_df["combined_segment"].isin(seg_filter)]
        fig = px.scatter(
            q_df,
            x="predicted_attrition_prob",
            y="predicted_performance",
            color="combined_segment",
            color_discrete_map=SEGMENT_COLORS,
            opacity=0.65,
            labels={
                "predicted_attrition_prob": "Predicted Attrition Risk Probability",
                "predicted_performance": "Predicted Next-Year Performance (0-100)",
                "combined_segment": "Employee Segment",
            },
        )

    with st.container(border=True):
        st.subheader("Four-Quadrant Employee Retention Matrix")
        fig.add_vline(x=RISK_THRESH, line_dash="dash", line_color="#0f172a")
        fig.add_hline(y=PERF_THRESH, line_dash="dash", line_color="#0f172a")
        fig.update_layout(height=500, margin=dict(t=15, b=10, l=10, r=10))
        st.plotly_chart(fig, width="stretch")

    with st.container(border=True):
        st.subheader("Retention Action Framework")
        st.table(pd.DataFrame([
            {"Attrition Risk": "High (>= 0.30)", "Performance Potential": "High (>= 75)", "Count": agg_data["seg_counts"].get("High Risk / High Potential", 520), "HR Recommendation": "Priority retention"},
            {"Attrition Risk": "High (>= 0.30)", "Performance Potential": "Low (< 75)", "Count": agg_data["seg_counts"].get("High Risk / Low Potential", 567), "HR Recommendation": "Review retention investment"},
            {"Attrition Risk": "Low (< 0.30)", "Performance Potential": "High (>= 75)", "Count": agg_data["seg_counts"].get("Low Risk / High Potential", 2223), "HR Recommendation": "Career development"},
            {"Attrition Risk": "Low (< 0.30)", "Performance Potential": "Low (< 75)", "Count": agg_data["seg_counts"].get("Low Risk / Low Potential", 2143), "HR Recommendation": "Regular monitoring"},
        ]))

    if HAS_CSV_DATA:
        with st.container(border=True):
            st.subheader(f"Employee-Level Risk & Action Table ({len(s_view):,} employees)")
            st.dataframe(
                s_view[[
                    "employee_id", "department", "job_role", "predicted_attrition_prob",
                    "predicted_attrition_class", "predicted_performance", "risk_category",
                    "performance_category", "combined_segment", "suggested_hr_action"
                ]].sort_values(["predicted_attrition_prob", "predicted_performance"], ascending=[False, False]),
                width="stretch",
                height=360,
            )
            st.download_button(
                "Download Filtered Segmentation CSV",
                s_view.to_csv(index=False).encode("utf-8"),
                file_name="hr_employee_segmentation_filtered.csv",
                mime="text/csv",
            )
    else:
        st.info("Employee-level table and CSV download are disabled on this public deployment to protect confidential records.", icon=":material/lock:")

# ======================================================================
# PAGE 6 — MODEL PERFORMANCE
# ======================================================================
elif page == "Model Performance":
    render_banner(
        "Model Performance",
        "Complete classification & regression comparison tables, threshold sweep, and default vs. tuned benchmarks.",
    )

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.subheader("Classification Comparison (attrition)")
            clf_df = pd.DataFrame(results_data["clf_metrics"]).T.sort_values("F1", ascending=False)
            st.dataframe(clf_df, width="stretch")

    with c2:
        with st.container(border=True):
            st.subheader("Regression Comparison (performance_score_next_year)")
            reg_df = pd.DataFrame(results_data["reg_metrics"]).T.sort_values("R2", ascending=False)
            st.dataframe(reg_df, width="stretch")

    with st.container(border=True):
        st.subheader("Decision Threshold Sweep (Tuned Random Forest)")
        sweep_df = pd.DataFrame(results_data["threshold_sweep"])
        fig = px.line(
            sweep_df.melt(id_vars="threshold", value_vars=["precision", "recall", "f1"]),
            x="threshold",
            y="value",
            color="variable",
            markers=True,
        )
        fig.add_vline(x=RISK_THRESH, line_dash="dash", line_color="#dc2626", annotation_text=f"Selected {RISK_THRESH}")
        fig.update_layout(yaxis_title="Score", margin=dict(t=20, b=10, l=10, r=10))
        st.plotly_chart(fig, width="stretch")

# ======================================================================
# PAGE 7 — FEATURE IMPORTANCE
# ======================================================================
elif page == "Feature Importance":
    render_banner(
        "Feature Importance & Model Interpretability",
        "Random Forest Gini importance and test-set Permutation importance for attrition and performance.",
    )

    st.warning(
        "Correlation and feature importance measure predictive association, **not causal proof**. "
        "Retention policies should be validated with controlled HR pilots.",
        icon=":material/info:",
    )

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.subheader("Attrition — Random Forest Gini Importance")
            g_clf = pd.Series(results_data["gini_clf_top15"]).sort_values()
            fig = px.bar(x=g_clf.values, y=g_clf.index, orientation="h", labels={"x": "Gini Importance", "y": "Feature"})
            fig.update_layout(margin=dict(t=10, b=10, l=10, r=10))
            st.plotly_chart(fig, width="stretch")

    with c2:
        with st.container(border=True):
            st.subheader("Attrition — Permutation Importance (Test Set)")
            p_clf = pd.Series(results_data["perm_clf_top15"]).sort_values()
            fig = px.bar(x=p_clf.values, y=p_clf.index, orientation="h", labels={"x": "Mean F1 Drop", "y": "Feature"})
            fig.update_layout(margin=dict(t=10, b=10, l=10, r=10))
            st.plotly_chart(fig, width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        with st.container(border=True):
            st.subheader("Performance — RF Regressor Importance")
            g_reg = pd.Series(results_data["gini_reg_top15"]).sort_values()
            fig = px.bar(x=g_reg.values, y=g_reg.index, orientation="h", labels={"x": "Importance", "y": "Feature"})
            fig.update_layout(margin=dict(t=10, b=10, l=10, r=10))
            st.plotly_chart(fig, width="stretch")

    with c4:
        with st.container(border=True):
            st.subheader("Performance — Linear Regressor Permutation Importance")
            p_reg = pd.Series(results_data["perm_reg_top15"]).sort_values()
            fig = px.bar(x=p_reg.values, y=p_reg.index, orientation="h", labels={"x": "Mean R² Drop", "y": "Feature"})
            fig.update_layout(margin=dict(t=10, b=10, l=10, r=10))
            st.plotly_chart(fig, width="stretch")

# ======================================================================
# PAGE 8 — PREDICTION STUDIO
# ======================================================================
elif page == "Prediction Studio":
    render_banner(
        "Prediction Studio",
        "Interactive dual-model inference using persisted Scikit-learn preprocessing & estimator pipelines.",
    )

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.number_input("Age", min_value=18, max_value=65, value=32)
            gender = st.selectbox("Gender", sorted(df["gender"].unique()) if df is not None else ["Female", "Male", "Other"])
            department = st.selectbox("Department", sorted(df["department"].unique()) if df is not None else ["Finance", "HR", "IT", "Operations", "R&D", "Sales"])
            job_role = st.selectbox("Job Role", sorted(df["job_role"].unique()) if df is not None else ["Associate", "Executive", "Lead", "Manager", "Senior Executive", "Senior Manager"])
            education_field = st.selectbox("Education Field", sorted(df["education_field"].unique()) if df is not None else ["Arts", "Business", "Engineering", "HR", "Marketing", "Science"])
            business_travel = st.selectbox("Business Travel", sorted(df["business_travel"].unique()) if df is not None else ["Non-Travel", "Travel_Frequently", "Travel_Rarely"])
            overtime = st.selectbox("Overtime", ["No", "Yes"])
            monthly_income = st.number_input("Monthly Income", min_value=5000.0, max_value=300000.0, value=45000.0, step=1000.0)
        with col2:
            years_at_company = st.number_input("Years at Company", min_value=0.0, max_value=40.0, value=3.0, step=0.5)
            years_in_current_role = st.number_input("Years in Current Role", min_value=0.0, max_value=35.0, value=2.0, step=0.5)
            distance_from_home_km = st.number_input("Distance from Home (km)", min_value=0.0, max_value=100.0, value=12.0, step=1.0)
            num_companies_worked = st.number_input("Num Companies Worked", min_value=0, max_value=15, value=2)
            training_hours_last_year = st.number_input("Training Hours Last Year", min_value=0.0, max_value=150.0, value=35.0, step=5.0)
            performance_rating_last_review = st.slider("Last Review Rating (1-5)", 1, 5, 3)
            promotion_last_5years = st.number_input("Promotions in Last 5 Years", min_value=0, max_value=10, value=0)
            manager_changes_count = st.number_input("Manager Changes Count", min_value=0, max_value=10, value=1)
        with col3:
            job_satisfaction = st.slider("Job Satisfaction (1-5)", 1, 5, 3)
            environment_satisfaction = st.slider("Environment Satisfaction (1-5)", 1, 5, 3)
            work_life_balance = st.slider("Work-Life Balance (1-5)", 1, 5, 3)
            remote_work_ratio = st.slider("Remote Work Ratio", 0.0, 1.0, 0.5, step=0.1)
            engagement_survey_score = st.slider("Engagement Survey Score (0-100)", 0.0, 100.0, 65.0)
            absenteeism_days = st.number_input("Absenteeism Days", min_value=0, max_value=30, value=4)
            salary_hike_percent = st.number_input("Salary Hike (%)", min_value=0.0, max_value=50.0, value=12.0, step=0.5)

        submitted = st.form_submit_button("Run Dual-Model Prediction", type="primary")

    if submitted:
        if years_in_current_role > years_at_company:
            st.warning("Note: `Years in Current Role` exceeds `Years at Company`—please verify input consistency.")
        payload = {
            "age": age,
            "gender": gender,
            "department": department,
            "job_role": job_role,
            "monthly_income": monthly_income,
            "years_at_company": years_at_company,
            "years_in_current_role": years_in_current_role,
            "distance_from_home_km": distance_from_home_km,
            "education_field": education_field,
            "job_satisfaction": job_satisfaction,
            "environment_satisfaction": environment_satisfaction,
            "work_life_balance": work_life_balance,
            "overtime": overtime,
            "business_travel": business_travel,
            "num_companies_worked": num_companies_worked,
            "training_hours_last_year": training_hours_last_year,
            "performance_rating_last_review": performance_rating_last_review,
            "promotion_last_5years": promotion_last_5years,
            "manager_changes_count": manager_changes_count,
            "remote_work_ratio": remote_work_ratio,
            "engagement_survey_score": engagement_survey_score,
            "absenteeism_days": absenteeism_days,
            "salary_hike_percent": salary_hike_percent,
        }
        res = predict_single_employee(payload)

        with st.container(horizontal=True):
            st.metric("Predicted Attrition Risk", f"{res['attrition_probability']*100:.1f}%", f"Class: {res['attrition_prediction']}", border=True)
            st.metric("Predicted Next-Year Perf", f"{res['predicted_performance']:.1f} / 100", f"{res['performance_category']} Potential", border=True)
            st.metric("Combined Segment", res["combined_segment"], border=True)
            st.metric("Recommended HR Action", res["suggested_hr_action"], border=True)

        st.info(
            f"**Explanation:** Based on the persisted Random Forest Classifier (threshold `{RISK_THRESH}`) and Linear Regression "
            f"pipeline (threshold `{PERF_THRESH:.0f}`), this profile is classified as **{res['combined_segment']}**. "
            "Predictions are statistical estimates and should inform—not replace—HRBP judgment."
        )

# ======================================================================
# PAGE 9 — DATA QUALITY & INSIGHTS
# ======================================================================
elif page == "Data Quality & Insights":
    render_banner(
        "Data Quality & Insights",
        "Before/after audit metrics, reconciliation log, and key exploratory findings.",
    )

    with st.container(horizontal=True):
        st.metric("Raw Rows", f"{audit_data['raw_rows']:,}", border=True)
        st.metric("Duplicates Removed", f"{audit_data['duplicate_rows']}", f"{audit_data['duplicate_pct']}%", border=True)
        st.metric("Currency-Text Fixed", f"{audit_data['currency_text_rows']}", border=True)
        st.metric("Reconciled Rows", f"{len(df) if df is not None else 5453:,}", "0 missing values", border=True)

    with st.container(border=True):
        st.subheader("Auditable Data Cleaning Log")
        clean_log_df = pd.DataFrame(clean_log_data)
        clean_log_df["Records affected"] = clean_log_df["Records affected"].astype(str)
        st.dataframe(clean_log_df, width="stretch")

    with st.container(border=True):
        st.subheader("Missing Values Before Cleaning (0 Remaining After Imputation)")
        miss_df = pd.DataFrame(audit_data["missing_before"]).T.reset_index()
        miss_df.columns = ["Column", "Missing Count", "Missing (%)"]
        fig = px.bar(miss_df.sort_values("Missing Count"), x="Missing Count", y="Column", orientation="h", text="Missing (%)")
        fig.update_layout(margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(fig, width="stretch")

# ======================================================================
# PAGE 10 — ABOUT THE PROJECT
# ======================================================================
else:
    render_banner(
        "About the Project",
        "III Year Engineering — Advanced Machine Learning Capstone | HCLTech People Analytics CoE Scenario",
    )
    with st.container(border=True):
        st.markdown(
            f"""
            ### Business Problem & Architecture
            - **Context:** A Fortune-500 manufacturing client faces elevated voluntary attrition despite above-median engagement scores.
            - **Dual-Target Solution:** Combines a **Tuned Random Forest Classifier** (ROC-AUC `{model_meta['attrition_model']['test_metrics_at_threshold']['ROC-AUC']}`, Recall `{model_meta['attrition_model']['test_metrics_at_threshold']['Recall']}` @ `{RISK_THRESH}`) with a **Linear Regression** forecaster (RMSE `{model_meta['performance_model']['test_metrics']['RMSE']}`) to isolate **High-Risk / High-Potential** talent.
            - **Model Governance Disclaimer:** All predictions are probabilistic/statistical estimates trained on historical HRIS snapshots and must be paired with human HRBP review.
            - **Model Version:** `{model_meta['model_version']}` | **Trained:** `{model_meta['training_date_utc']}`
            """
        )
