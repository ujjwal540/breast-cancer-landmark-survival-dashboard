
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

st.set_page_config(
    page_title="Breast Cancer Research Dashboard",
    page_icon="🔬",
    layout="wide"
)

st.title("Breast Cancer Landmark RFS Prediction")

st.caption(
    "Research prototype | 60-month landmark | "
    "60-month prediction horizon"
)

st.warning(
    "Research use only. This prototype is not "
    "clinically validated and must not guide treatment."
)

def load_csv(name):
    path = RESULTS / name

    if not path.exists():
        st.error(f"Missing result file: {name}")
        st.stop()

    return pd.read_csv(path)

performance = load_csv(
    "Table_Final_Model_Performance.csv"
)

paired = load_csv(
    "Table_Paired_Comparisons.csv"
)

calibration = load_csv(
    "05_calibration.csv"
)

audit = load_csv(
    "01_endpoint_audit.csv"
)

page = st.sidebar.radio(
    "Research modules",
    [
        "Research Overview",
        "Model Comparison",
        "Calibration",
        "Feature Interpretation",
        "Paired Comparisons",
        "Research Figures",
        "Methodology",
        "Limitations"
    ]
)

if page == "Research Overview":

    st.header("Research overview")

    a, b, c = st.columns(3)

    a.metric(
        "Landmark",
        "5 years"
    )

    b.metric(
        "Prediction horizon",
        "5 years"
    )

    c.metric(
        "Model groups",
        len(performance)
    )

    st.subheader("Cohort summary")

    st.dataframe(
        audit,
        use_container_width=True
    )

    st.subheader("Research objective")

    st.write(
        "Evaluate whether RNA expression and copy-number "
        "features add predictive value beyond clinical "
        "variables for subsequent composite "
        "recurrence-free survival."
    )

elif page == "Model Comparison":

    st.header("Model performance")

    st.dataframe(
        performance,
        use_container_width=True
    )

    fig = px.bar(
        performance,
        x="Model",
        y="C-index",
        title="Held-out C-index comparison"
    )

    fig.update_yaxes(range=[0, 1])

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Confidence intervals are available in "
        "the performance table."
    )

elif page == "Calibration":

    st.header("Five-year calibration")

    st.dataframe(
        calibration,
        use_container_width=True
    )

    fig = px.scatter(
        calibration,
        x="Mean_predicted_RFS",
        y="Observed_KM_RFS",
        color="Model",
        hover_data=[
            "Patients",
            "Events",
            "At_risk_at_horizon"
        ]
    )

    fig.add_shape(
        type="line",
        x0=0, y0=0,
        x1=1, y1=1,
        line=dict(dash="dash")
    )

    fig.update_xaxes(range=[0, 1])
    fig.update_yaxes(range=[0, 1])

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Exploratory grouped calibration. "
        "Small groups may produce unstable estimates."
    )

elif page == "Feature Interpretation":

    st.header("Cox model coefficients")

    group = st.selectbox(
        "Select model",
        performance["Model"].tolist()
    )

    coef = load_csv(
        f"Coefficients_{group}.csv"
    )

    top = coef.head(15).sort_values(
        "Absolute_Coefficient"
    )

    fig = px.bar(
        top,
        x="Absolute_Coefficient",
        y="Feature",
        orientation="h",
        title="Top model coefficients"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        coef,
        use_container_width=True
    )

    st.caption(
        "Coefficients are model associations, "
        "not causal effects or validated biomarkers."
    )

elif page == "Paired Comparisons":

    st.header("Incremental predictive value")

    st.dataframe(
        paired,
        use_container_width=True
    )

    st.write(
        "Differences are calculated relative "
        "to the clinical baseline."
    )

elif page == "Research Figures":

    st.header("Publication figures")

    for path in sorted(FIGURES.glob("*.png")):

        st.subheader(path.stem)

        st.image(
            str(path),
            use_container_width=True
        )

elif page == "Methodology":

    st.header("Research methodology")

    st.markdown("""
    1. METABRIC cohort preparation.
    2. Hormone receptor-positive, HER2-negative selection.
    3. Five-year landmark eligibility.
    4. Clinical and molecular feature preparation.
    5. Penalized Cox regression.
    6. Held-out model comparison.
    7. Bootstrap uncertainty estimation.
    8. Exploratory calibration assessment.
    """)

elif page == "Limitations":

    st.header("Research limitations")

    st.markdown("""
    - Composite RFS is not necessarily distant recurrence.
    - Single-cohort evaluation.
    - External validation remains necessary.
    - Limited number of held-out events.
    - Gene-panel selection provenance requires documentation.
    - No clinical deployment or treatment recommendations.
    """)
