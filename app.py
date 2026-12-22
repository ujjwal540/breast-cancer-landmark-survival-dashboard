# ============================================================
# BREAST CANCER LANDMARK SURVIVAL ANALYSIS DASHBOARD
# Research Prototype
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import json

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Breast Cancer Survival Research",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# 2. CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.main .block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.research-header {
    background: linear-gradient(120deg, #102A43, #176B87);
    padding: 28px;
    border-radius: 16px;
    color: white;
    margin-bottom: 22px;
}

.research-header h1 {
    color: white;
    font-size: 32px;
    margin-bottom: 8px;
}

.research-header p {
    color: #E0F2FE;
    font-size: 16px;
}

[data-testid="stMetric"] {
    border: 1px solid rgba(128,128,128,0.25);
    padding: 16px;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)

# ============================================================
# 3. DIRECTORY CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

SEARCH_DIRS = [
    ROOT / "tables",
    ROOT / "results",
    ROOT / "figures",
    ROOT
]

# ============================================================
# 4. FILE LOADING FUNCTIONS
# ============================================================

def find_file(filename):
    for directory in SEARCH_DIRS:
        path = directory / filename

        if path.is_file():
            return path

    return None


@st.cache_data
def read_csv_file(path):
    return pd.read_csv(path)


def load_csv(filename, required=False):

    path = find_file(filename)

    if path is None:
        if required:
            st.warning(f"Missing result file: {filename}")

        return pd.DataFrame()

    try:
        return read_csv_file(str(path))

    except Exception as e:
        st.error(f"Error reading {filename}: {e}")
        return pd.DataFrame()


def load_json(filename):

    path = find_file(filename)

    if path is None:
        return {}

    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    except Exception as e:
        st.warning(f"Could not read {filename}: {e}")
        return {}


def show_table(df):

    if df.empty:
        st.info("No result file available.")
        return

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )


def show_figure(filename, caption):

    path = find_file(filename)

    if path is not None:
        st.image(
            str(path),
            caption=caption,
            use_container_width=True
        )
    else:
        st.info(f"Figure not available: {filename}")


def normalize_columns(df):

    df = df.copy()

    df.columns = (
        df.columns
        .astype(str)
        .str.strip()
        .str.replace("\ufeff", "", regex=False)
    )

    return df


# ============================================================
# 5. LOAD RESEARCH RESULTS
# ============================================================

performance = normalize_columns(
    load_csv("Table_Final_Model_Performance.csv")
)

baseline = normalize_columns(
    load_csv("Table_Baseline_Results.csv")
)

cox_results = normalize_columns(
    load_csv("Table_Cox_Results.csv")
)

model_results = normalize_columns(
    load_csv("Table_Model_Results.csv")
)

cv_results = normalize_columns(
    load_csv("Table_Cross_Validation.csv")
)

bootstrap = normalize_columns(
    load_csv("Table_Bootstrap_Confidence_Intervals.csv")
)

survival_metrics = normalize_columns(
    load_csv("Table_Survival_Metrics.csv")
)

scenario_results = normalize_columns(
    load_csv("Table_Scenario_Results.csv")
)

km_risk = normalize_columns(
    load_csv("KM_Number_At_Risk.csv")
)

km_summary = load_json(
    "KM_Analysis_Summary.json"
)

paired_results = normalize_columns(
    load_csv("Table_Paired_Comparisons.csv")
)

calibration = normalize_columns(
    load_csv("05_calibration.csv")
)

endpoint_audit = normalize_columns(
    load_csv("01_endpoint_audit.csv")
)

# ============================================================
# 6. STANDARDIZE COLUMN NAMES
# ============================================================

performance = performance.rename(
    columns={
        "C-index": "C_index",
        "C Index": "C_index",
        "Feature Set": "Feature_Set"
    }
)

if "C_index" in performance.columns:
    performance["C_index"] = pd.to_numeric(
        performance["C_index"],
        errors="coerce"
    )

if "Feature_Set" in performance.columns:
    performance["Feature_Set"] = (
        performance["Feature_Set"].astype(str)
    )

# ============================================================
# 7. SIDEBAR
# ============================================================

st.sidebar.title("🔬 Research Dashboard")

st.sidebar.markdown(
    "**Breast Cancer Landmark Survival Analysis**"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Model Comparison",
        "Survival Metrics",
        "Confidence Intervals",
        "Cross-Validation",
        "Scenario Analysis",
        "Calibration",
        "Feature Interpretation",
        "Paired Comparisons",
        "Research Figures",
        "Methodology",
        "Limitations",
        "Research Files"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Research prototype | Landmark survival analysis"
)

# ============================================================
# 8. MAIN HEADER
# ============================================================

st.markdown("""
<div class="research-header">
    <h1>Breast Cancer Landmark Survival Analysis</h1>
    <p>
        Multi-Omics Survival Modelling,
        Performance Evaluation and Research Visualization
    </p>
</div>
""", unsafe_allow_html=True)

st.caption(
    "Research use only. This prototype is not clinically "
    "validated and must not guide treatment."
)

# ============================================================
# 9. OVERVIEW
# ============================================================

if page == "Overview":

    st.header("Research Overview")

    st.write(
        "This dashboard presents the results of landmark-based "
        "recurrence-free survival modelling using clinical, RNA "
        "and copy-number alteration feature combinations."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Model configurations",
            len(performance) if not performance.empty else "N/A"
        )

    with col2:

        if (
            not performance.empty
            and "C_index" in performance.columns
            and performance["C_index"].notna().any()
        ):

            best_c = performance["C_index"].max()

            st.metric(
                "Highest reported C-index",
                f"{best_c:.4f}"
            )

        else:
            st.metric("Highest reported C-index", "N/A")

    with col3:

        if "Feature_Set" in performance.columns:

            st.metric(
                "Feature sets",
                performance["Feature_Set"].nunique()
            )

        else:
            st.metric("Feature sets", "N/A")

    st.subheader("Final Model Performance")

    show_table(performance)

    st.subheader("Kaplan–Meier Survival Curve")

    show_figure(
        "landmark_KM_curve.png",
        "Kaplan–Meier survival analysis after the landmark."
    )

    if not km_risk.empty:

        st.subheader("Number at Risk")

        show_table(km_risk)

    if km_summary:

        with st.expander("Kaplan–Meier analysis summary"):

            st.json(km_summary)

# ============================================================
# 10. MODEL COMPARISON
# ============================================================

elif page == "Model Comparison":

    st.header("Model Performance Comparison")

    if performance.empty:

        st.warning(
            "Upload Table_Final_Model_Performance.csv "
            "to the tables folder."
        )

    else:

        show_table(performance)

        if (
            "Feature_Set" in performance.columns
            and "C_index" in performance.columns
        ):

            plot_data = performance.dropna(
                subset=["C_index"]
            ).copy()

            if not plot_data.empty:

                fig = px.bar(
                    plot_data,
                    x="Feature_Set",
                    y="C_index",
                    color="Feature_Set",
                    text_auto=".4f",
                    title="C-index Across Feature Sets",
                    labels={
                        "Feature_Set": "Feature Set",
                        "C_index": "Concordance Index"
                    }
                )

                fig.update_yaxes(
                    range=[0, 1]
                )

                fig.update_layout(
                    showlegend=False,
                    height=450
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.caption(
                    "Higher C-index indicates better ranking "
                    "of survival outcomes. Small differences "
                    "do not establish statistical superiority."
                )

    st.subheader("Baseline Results")

    show_table(baseline)

    st.subheader("Cox Model Results")

    show_table(cox_results)

    st.subheader("Additional Model Results")

    show_table(model_results)

    st.subheader("Research Comparison Figure")

    show_figure(
        "model_comparison.png",
        "Model performance comparison."
    )

# ============================================================
# 11. SURVIVAL METRICS
# ============================================================

elif page == "Survival Metrics":

    st.header("Time-Dependent Survival Metrics")

    if survival_metrics.empty:

        st.info("Survival metrics file is not available.")

    else:

        show_table(survival_metrics)

        if (
            "Months_after_landmark" in survival_metrics.columns
            and "Time_dependent_AUC" in survival_metrics.columns
        ):

            auc_data = survival_metrics.copy()

            auc_data["Months_after_landmark"] = pd.to_numeric(
                auc_data["Months_after_landmark"],
                errors="coerce"
            )

            auc_data["Time_dependent_AUC"] = pd.to_numeric(
                auc_data["Time_dependent_AUC"],
                errors="coerce"
            )

            auc_data = auc_data.dropna(
                subset=[
                    "Months_after_landmark",
                    "Time_dependent_AUC"
                ]
            )

            auc_data = auc_data.sort_values(
                "Months_after_landmark"
            )

            if not auc_data.empty:

                color_column = (
                    "Model"
                    if "Model" in auc_data.columns
                    else None
                )

                fig = px.line(
                    auc_data,
                    x="Months_after_landmark",
                    y="Time_dependent_AUC",
                    color=color_column,
                    markers=True,
                    title="Time-Dependent AUC"
                )

                fig.update_yaxes(
                    range=[0, 1]
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

        if "IBS_12_to_48_months" in survival_metrics.columns:

            st.subheader(
                "Integrated Brier Score (12–48 months)"
            )

            cols = [
                c for c in [
                    "Model",
                    "IBS_12_to_48_months"
                ]
                if c in survival_metrics.columns
            ]

            show_table(
                survival_metrics[cols].drop_duplicates()
            )

    st.markdown("""
    **Metric interpretation**

    - C-index: survival ranking performance.
    - Time-dependent AUC: discrimination at a given horizon.
    - Integrated Brier Score: prediction error over time.
    - Lower IBS generally indicates lower prediction error.
    """)

# ============================================================
# 12. CONFIDENCE INTERVALS
# ============================================================

elif page == "Confidence Intervals":

    st.header("Bootstrap Confidence Intervals")

    if bootstrap.empty:

        st.info("Bootstrap results are not available.")

    else:

        show_table(bootstrap)

        required_cols = [
            "Model",
            "C_index",
            "CI_lower",
            "CI_upper"
        ]

        if all(
            c in bootstrap.columns
            for c in required_cols
        ):

            ci = bootstrap.copy()

            for c in [
                "C_index",
                "CI_lower",
                "CI_upper"
            ]:

                ci[c] = pd.to_numeric(
                    ci[c],
                    errors="coerce"
                )

            ci = ci.dropna(
                subset=[
                    "C_index",
                    "CI_lower",
                    "CI_upper"
                ]
            )

            if not ci.empty:

                fig = go.Figure()

                fig.add_trace(
                    go.Scatter(
                        x=ci["C_index"],
                        y=ci["Model"].astype(str),
                        mode="markers",
                        marker=dict(size=11),
                        error_x=dict(
                            type="data",
                            symmetric=False,
                            array=(
                                ci["CI_upper"]
                                - ci["C_index"]
                            ).clip(lower=0),
                            arrayminus=(
                                ci["C_index"]
                                - ci["CI_lower"]
                            ).clip(lower=0)
                        ),
                        name="Bootstrap C-index"
                    )
                )

                fig.update_layout(
                    title="Bootstrap C-index Confidence Intervals",
                    xaxis_title="C-index",
                    yaxis_title="Model / Feature Set",
                    height=400
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

    st.caption(
        "Bootstrap estimates are displayed as reported in the "
        "bootstrap table. They may differ from the final model "
        "performance estimates."
    )

# ============================================================
# 13. CROSS-VALIDATION
# ============================================================

elif page == "Cross-Validation":

    st.header("Cross-Validation Results")

    show_table(cv_results)

    st.info(
        "Cross-validation results are displayed from the "
        "saved research output. Interpretation depends on "
        "the validation design used during training."
    )

# ============================================================
# 14. SCENARIO ANALYSIS
# ============================================================

elif page == "Scenario Analysis":

    st.header("Scenario and Missing-Modality Analysis")

    show_table(scenario_results)

    st.subheader("Missing-Modality Heatmap")

    show_figure(
        "missing_modality_heatmap.png",
        "Performance under missing-modality scenarios."
    )

    st.subheader("Uncertainty Distribution")

    show_figure(
        "uncertainty_distribution.png",
        "Distribution of estimated uncertainty."
    )

# ============================================================
# 15. CALIBRATION
# ============================================================

elif page == "Calibration":

    st.header("Calibration Analysis")

    if calibration.empty:

        st.info(
            "Calibration results are not currently available. "
            "Add 05_calibration.csv when the calibration "
            "analysis has been completed."
        )

    else:

        show_table(calibration)

# ============================================================
# 16. FEATURE INTERPRETATION
# ============================================================

elif page == "Feature Interpretation":

    st.header("Feature Interpretation")

    st.write(
        "Cox regression coefficients describe associations "
        "between predictors and the modeled event hazard."
    )

    groups = [
        "Clinical",
        "Clinical_RNA",
        "Clinical_CNA",
        "Multi_Omics"
    ]

    group = st.selectbox(
        "Select feature set",
        groups
    )

    coefficients = normalize_columns(
        load_csv(f"Coefficients_{group}.csv")
    )

    if coefficients.empty:

        st.info(
            f"Coefficient file not available for {group}. "
            "Add the corresponding coefficient CSV "
            "when available."
        )

    else:

        show_table(coefficients)

    st.markdown("""
    **Interpretation**

    - Positive Cox coefficient: higher modeled hazard.
    - Negative Cox coefficient: lower modeled hazard.
    - Hazard ratio: exp(coefficient).

    These are model associations, not causal effects.
    """)

# ============================================================
# 17. PAIRED COMPARISONS
# ============================================================

elif page == "Paired Comparisons":

    st.header("Paired Model Comparisons")

    if paired_results.empty:

        st.info(
            "Paired comparison results are not available. "
            "Add Table_Paired_Comparisons.csv after "
            "completing the statistical comparison."
        )

    else:

        show_table(paired_results)

    st.caption(
        "Statistical significance should only be reported "
        "when supported by an appropriate paired analysis."
    )

# ============================================================
# 18. RESEARCH FIGURES
# ============================================================

elif page == "Research Figures":

    st.header("Research Figures")

    figures = [
        (
            "landmark_KM_curve.png",
            "Figure 1: Landmark Kaplan–Meier Survival Curve"
        ),
        (
            "model_comparison.png",
            "Figure 2: Model Performance Comparison"
        ),
        (
            "missing_modality_heatmap.png",
            "Figure 3: Missing-Modality Analysis"
        ),
        (
            "uncertainty_distribution.png",
            "Figure 4: Uncertainty Distribution"
        )
    ]

    for filename, title in figures:

        st.subheader(title)

        show_figure(
            filename,
            title
        )

# ============================================================
# 19. METHODOLOGY
# ============================================================

elif page == "Methodology":

    st.header("Research Methodology")

    st.subheader("Research objective")

    st.write(
        "To evaluate landmark-based survival prediction "
        "using clinical and multi-omics feature sets, "
        "with emphasis on discrimination, prediction "
        "error and robustness."
    )

    st.subheader("Research pipeline")

    st.markdown("""
    1. Clinical and molecular data collection.
    2. Endpoint definition and validation.
    3. Landmark cohort construction.
    4. Data preprocessing and feature preparation.
    5. Clinical and multi-omics feature integration.
    6. Regularized Cox survival modelling.
    7. Model performance evaluation.
    8. Cross-validation and bootstrap analysis.
    9. Scenario and missing-modality evaluation.
    10. Research visualization and reporting.
    """)

    st.subheader("Feature configurations")

    st.markdown("""
    | Feature set | Data modalities |
    |---|---|
    | Clinical | Clinical variables |
    | Clinical_RNA | Clinical + RNA |
    | Clinical_CNA | Clinical + CNA |
    | Multi_Omics | Clinical + RNA + CNA |
    """)

    st.subheader("Evaluation metrics")

    st.markdown("""
    - Concordance index
    - Time-dependent AUC
    - Integrated Brier Score
    - Bootstrap confidence intervals
    - Cross-validation performance
    - Missing-modality robustness
    """)

    st.subheader("Endpoint audit")

    if endpoint_audit.empty:

        st.info(
            "Endpoint audit table is not currently available."
        )

    else:

        show_table(endpoint_audit)

# ============================================================
# 20. LIMITATIONS
# ============================================================

elif page == "Limitations":

    st.header("Study Limitations")

    st.markdown("""
    ### Methodological limitations

    - Model performance may be limited by available features.
    - Missing molecular modalities may affect prediction.
    - Censoring and endpoint definitions influence evaluation.
    - Internal validation does not establish external validity.
    - Feature selection and preprocessing must avoid data leakage.
    - Small performance differences may not be statistically meaningful.

    ### Clinical limitations

    - This dashboard is a research prototype.
    - The models are not clinically validated.
    - Results should not be used for individual treatment decisions.
    - Independent external validation is required.
    """)

# ============================================================
# 21. RESEARCH FILES
# ============================================================

elif page == "Research Files":

    st.header("Research File Status")

    expected_files = [
        "Table_Final_Model_Performance.csv",
        "Table_Baseline_Results.csv",
        "Table_Cox_Results.csv",
        "Table_Model_Results.csv",
        "Table_Cross_Validation.csv",
        "Table_Bootstrap_Confidence_Intervals.csv",
        "Table_Survival_Metrics.csv",
        "Table_Scenario_Results.csv",
        "KM_Number_At_Risk.csv",
        "KM_Analysis_Summary.json",
        "landmark_KM_curve.png",
        "model_comparison.png",
        "missing_modality_heatmap.png",
        "uncertainty_distribution.png",
        "Table_Paired_Comparisons.csv",
        "05_calibration.csv",
        "01_endpoint_audit.csv"
    ]

    file_status = []

    for filename in expected_files:

        path = find_file(filename)

        file_status.append({
            "File": filename,
            "Status": (
                "Available"
                if path is not None
                else "Not available"
            ),
            "Location": (
                str(path.relative_to(ROOT))
                if path is not None
                else "-"
            )
        })

    status_df = pd.DataFrame(file_status)

    show_table(status_df)

    available = sum(
        row["Status"] == "Available"
        for row in file_status
    )

    st.metric(
        "Available research files",
        f"{available}/{len(expected_files)}"
    )

    st.caption(
        "Some files are optional and may not have been "
        "generated yet. Missing optional files do not "
        "prevent the dashboard from running."
    )

# ============================================================
# 22. FOOTER
# ============================================================

st.divider()

st.caption(
    "Breast Cancer Landmark Survival Research Dashboard | "
    "Research use only"
)
