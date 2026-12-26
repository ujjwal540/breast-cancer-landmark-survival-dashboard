import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
TABLES = ROOT / "tables"

MODEL_CODES = {
    "Clinical": "M1_Clinical",
    "Clinical + RNA": "M2_Clinical_RNA",
    "Clinical + CNA": "M3_Clinical_CNA",
    "Multi-Omics": "M4_Multimodal",
}
MODEL_LABELS = {code: label for label, code in MODEL_CODES.items()}
MODEL_ORDER = list(MODEL_CODES)

CALIBRATION_CURVE_FILES = [
    ("Clinical", "M1_Clinical_calibration.csv"),
    ("Clinical + RNA", "M2_Clinical_RNA_calibration.csv"),
    ("Clinical + CNA", "M3_Clinical_CNA_calibration.csv"),
    ("Multi-Omics", "M4_Multimodal_calibration.csv"),
]


def load_csv(name, required_columns, directory=RESULTS):
    path = directory / name
    if not path.is_file():
        st.error(f"Required result file is missing: {path.relative_to(ROOT)}")
        st.stop()

    try:
        frame = pd.read_csv(path)
    except (OSError, ValueError, UnicodeError) as error:
        st.error(f"Could not read {path.relative_to(ROOT)}: {error}")
        st.stop()

    missing_columns = sorted(set(required_columns) - set(frame.columns))
    if missing_columns:
        st.error(
            f"{path.relative_to(ROOT)} is missing required columns: "
            f"{', '.join(missing_columns)}"
        )
        st.stop()
    if frame.empty:
        st.error(f"Result file is empty: {path.relative_to(ROOT)}")
        st.stop()
    return frame


def find_result_file(name):
    for directory in (RESULTS, TABLES, ROOT):
        path = directory / name
        if path.is_file():
            return path
    return None


def validate_model_codes(frame, column, file_name):
    codes = frame[column].astype(str)
    if (
        len(frame) != len(MODEL_CODES)
        or codes.isna().any()
        or not codes.is_unique
        or set(codes) != set(MODEL_LABELS)
    ):
        st.error(
            f"{file_name} must contain exactly one row for each of the four "
            "verified model codes."
        )
        st.stop()
    return codes


def load_dashboard_results():
    performance = load_csv(
        "Table_1_model_performance.csv",
        {
            "model",
            "cindex",
            "lower_95",
            "upper_95",
            "cv_mean",
            "cv_sd",
            "horizon_months",
            "ipcw_brier",
            "mean_predicted_survival",
        },
    )
    test_results = load_csv(
        "03_recomputed_performance.csv",
        {"Model", "Test_C_index", "Test_patients", "Test_events"},
    )
    calibration_results = load_csv(
        "calibration_results.csv",
        {"model", "horizon_months", "ipcw_brier", "mean_predicted_survival"},
    )
    missing_modality = load_csv(
        "missing_modality_results.csv",
        {"Scenario", "C_index", "Delta_C_index"},
    )

    performance["model"] = validate_model_codes(
        performance, "model", "Table_1_model_performance.csv"
    )
    test_results["Model"] = validate_model_codes(
        test_results, "Model", "03_recomputed_performance.csv"
    )
    numeric_columns = [
        "cindex",
        "lower_95",
        "upper_95",
        "cv_mean",
        "cv_sd",
        "horizon_months",
        "ipcw_brier",
        "mean_predicted_survival",
    ]
    for column in numeric_columns:
        performance[column] = pd.to_numeric(performance[column], errors="coerce")
    test_numeric_columns = ["Test_C_index", "Test_patients", "Test_events"]
    for column in test_numeric_columns:
        test_results[column] = pd.to_numeric(test_results[column], errors="coerce")
    if performance[numeric_columns].isna().any().any():
        st.error("Table_1_model_performance.csv contains invalid numeric values.")
        st.stop()
    if test_results[test_numeric_columns].isna().any().any():
        st.error("03_recomputed_performance.csv contains invalid numeric values.")
        st.stop()
    if not performance["horizon_months"].eq(48).all():
        st.error("Table_1_model_performance.csv must contain 48-month results.")
        st.stop()

    performance["Model"] = performance["model"].map(MODEL_LABELS)
    test_results["Model"] = test_results["Model"].map(MODEL_LABELS)
    performance = performance.merge(
        test_results[
            ["Model", "Test_C_index", "Test_patients", "Test_events"]
        ],
        on="Model",
        validate="one_to_one",
    )
    if not (
        performance["cindex"] - performance["Test_C_index"]
    ).abs().le(0.000001).all():
        st.error(
            "Table_1_model_performance.csv and 03_recomputed_performance.csv "
            "contain conflicting test C-index values."
        )
        st.stop()
    performance = performance.sort_values(
        "Model", key=lambda values: values.map(MODEL_ORDER.index)
    ).rename(
        columns={
            "cindex": "Test C-index",
            "lower_95": "CI lower",
            "upper_95": "CI upper",
            "Test_patients": "Test patients",
            "Test_events": "Test events",
        }
    )

    calibration_results["horizon_months"] = pd.to_numeric(
        calibration_results["horizon_months"], errors="coerce"
    )
    calibration_results["ipcw_brier"] = pd.to_numeric(
        calibration_results["ipcw_brier"], errors="coerce"
    )
    calibration_results["mean_predicted_survival"] = pd.to_numeric(
        calibration_results["mean_predicted_survival"], errors="coerce"
    )
    calibration_48 = calibration_results.loc[
        calibration_results["horizon_months"].eq(48)
    ].copy()
    calibration_48["model"] = validate_model_codes(
        calibration_48, "model", "calibration_results.csv (48-month rows)"
    )
    if calibration_48[
        ["ipcw_brier", "mean_predicted_survival"]
    ].isna().any().any():
        st.error("calibration_results.csv contains invalid numeric values.")
        st.stop()
    manuscript_calibration = performance.set_index("model")
    loaded_calibration = calibration_48.set_index("model")
    if (
        not loaded_calibration.index.is_unique
        or not (
            loaded_calibration["ipcw_brier"]
            - manuscript_calibration.loc[
                loaded_calibration.index, "ipcw_brier"
            ]
        )
        .abs()
        .le(0.000001)
        .all()
        or not (
            loaded_calibration["mean_predicted_survival"]
            - manuscript_calibration.loc[
                loaded_calibration.index, "mean_predicted_survival"
            ]
        )
        .abs()
        .le(0.000001)
        .all()
    ):
        st.error(
            "calibration_results.csv conflicts with the 48-month values in "
            "Table_1_model_performance.csv."
        )
        st.stop()

    expected_scenarios = {
        "All modalities",
        "RNA missing",
        "CNA missing",
        "RNA and CNA missing",
    }
    if (
        len(missing_modality) != 4
        or not missing_modality["Scenario"].is_unique
        or set(missing_modality["Scenario"]) != expected_scenarios
    ):
        st.error(
            "missing_modality_results.csv must contain the four verified scenarios."
        )
        st.stop()
    for column in ["C_index", "Delta_C_index"]:
        missing_modality[column] = pd.to_numeric(
            missing_modality[column], errors="coerce"
        )
    if missing_modality[["C_index", "Delta_C_index"]].isna().any().any():
        st.error("missing_modality_results.csv contains invalid numeric values.")
        st.stop()

    cv_results = performance[["model", "cv_mean", "cv_sd"]].rename(
        columns={"model": "Model", "cv_mean": "CV mean", "cv_sd": "CV SD"}
    )
    calibration_summary = calibration_48[
        ["model", "ipcw_brier", "mean_predicted_survival"]
    ].rename(
        columns={
            "model": "Model",
            "ipcw_brier": "IPCW Brier score",
            "mean_predicted_survival": "Mean predicted survival",
        }
    )
    missing_modality = missing_modality.rename(
        columns={"C_index": "C-index", "Delta_C_index": "Delta C-index"}
    )
    return performance, cv_results, calibration_summary, missing_modality


def load_json(name, required_fields, directory=ROOT):
    path = directory / name
    if not path.is_file():
        st.error(f"Required result file is missing: {path.relative_to(ROOT)}")
        st.stop()

    try:
        with path.open(encoding="utf-8") as result_file:
            data = json.load(result_file)
    except (OSError, ValueError) as error:
        st.error(f"Could not read {path.relative_to(ROOT)}: {error}")
        st.stop()

    if not isinstance(data, dict):
        st.error(f"Expected a JSON object in {path.relative_to(ROOT)}")
        st.stop()
    missing_fields = sorted(set(required_fields) - set(data))
    if missing_fields:
        st.error(
            f"{path.relative_to(ROOT)} is missing required fields: "
            f"{', '.join(missing_fields)}"
        )
        st.stop()
    return data


def show_image(path, caption):
    if not path.is_file():
        st.warning(f"Figure is not available: {path.relative_to(ROOT)}")
        return
    st.image(str(path), caption=caption, width="stretch")


def show_research_architecture():
    path = ROOT / "research_architecture" / "METABRIC_Architecture.svg"
    if not path.is_file():
        st.warning(f"Figure is not available: {path.relative_to(ROOT)}")
        return
    st.components.v1.html(
        path.read_text(encoding="utf-8"),
        height=850,
        scrolling=True,
    )


def style_publication_plot(fig):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#222222"),
    )
    fig.update_xaxes(gridcolor="#E5E7EB", zerolinecolor="#9CA3AF")
    fig.update_yaxes(gridcolor="#E5E7EB", zerolinecolor="#9CA3AF")
    return fig


st.set_page_config(
    page_title="Breast Cancer Research Dashboard",
    page_icon="🔬",
    layout="wide",
)

st.title("Breast Cancer Landmark RFS Research Dashboard")
st.caption("60-month landmark | 48-month calibration summary")
st.warning(
    "Research use only. This prototype is not clinically validated "
    "and must not guide diagnosis or treatment."
)

(
    PERFORMANCE_RESULTS,
    CV_RESULTS,
    CALIBRATION_SUMMARY,
    MISSING_MODALITY_RESULTS,
) = load_dashboard_results()

page = st.sidebar.radio(
    "Research sections",
    [
        "Research Overview",
        "Model Comparison",
        "Calibration Analysis",
        "Missing-Modality Analysis",
        "Survival Analysis",
        "Explainability",
        "Research Visualization Platform",
    ],
)

if page == "Research Overview":
    st.header("Research Overview")
    metric_columns = st.columns(3)
    metric_columns[0].metric("Landmark", "60 months")
    metric_columns[1].metric("Calibration horizon", "48 months")
    metric_columns[2].metric("Model configurations", "4")

    st.subheader("Study Design")
    st.write(
        "The research compares clinical, clinical-plus-RNA, clinical-plus-CNA, "
        "and multi-omics models for landmark recurrence-free survival prediction. "
        "The primary held-out comparison and calibration summary below use the "
        "verified manuscript values supplied for this dashboard synchronization."
    )

    st.subheader("Landmark Cohort")
    endpoint_audit = load_csv(
        "01_endpoint_audit.csv",
        {
            "Cohort",
            "Patients",
            "Events",
            "Censored",
            "Landmark_months",
            "Horizon_months",
        },
    )
    st.dataframe(endpoint_audit, width="stretch")

    st.subheader("Research Architecture")
    show_research_architecture()

elif page == "Model Comparison":
    st.header("Model Comparison")
    best_model = PERFORMANCE_RESULTS.loc[
        PERFORMANCE_RESULTS["Test C-index"].idxmax()
    ]
    st.metric(
        "Highest test C-index",
        f"{best_model['Model']} ({best_model['Test C-index']:.6f})",
    )
    st.caption(
        "The table below shows the verified manuscript test C-index and 95% CI. "
        "Each model has 205 test patients and 30 test events."
    )

    display_performance = PERFORMANCE_RESULTS.copy()
    display_performance["95% CI"] = display_performance.apply(
        lambda row: f"{row['CI lower']:.6f} - {row['CI upper']:.6f}", axis=1
    )
    st.dataframe(
        display_performance[
            ["Model", "Test C-index", "95% CI", "Test patients", "Test events"]
        ].style.format({"Test C-index": "{:.6f}"}),
        width="stretch",
        hide_index=True,
    )

    chart_data = PERFORMANCE_RESULTS.copy()
    chart_data["CI upper error"] = (
        chart_data["CI upper"] - chart_data["Test C-index"]
    )
    chart_data["CI lower error"] = (
        chart_data["Test C-index"] - chart_data["CI lower"]
    )
    fig = px.bar(
        chart_data,
        x="Test C-index",
        y="Model",
        orientation="h",
        error_x="CI upper error",
        error_x_minus="CI lower error",
        category_orders={"Model": list(MODEL_CODES)},
        title="Verified held-out test C-index with 95% confidence intervals",
        labels={"Test C-index": "Test C-index"},
    )
    fig.update_xaxes(range=[0, 1])
    st.plotly_chart(style_publication_plot(fig), width="stretch")

    st.subheader("Cross-validation comparison")
    st.dataframe(
        CV_RESULTS.style.format({"CV mean": "{:.6f}", "CV SD": "{:.6f}"}),
        width="stretch",
        hide_index=True,
    )
    st.info(
        "Historical performance tables remain in the repository but are not "
        "presented as current manuscript results. The separate performance.csv "
        "values are not the final held-out test C-index comparison."
    )

elif page == "Calibration Analysis":
    st.header("Calibration Analysis")
    st.subheader("48-month calibration summary")
    st.dataframe(
        CALIBRATION_SUMMARY.style.format(
            {
                "IPCW Brier score": "{:.6f}",
                "Mean predicted survival": "{:.6f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    st.subheader("Model-specific calibration curves")
    available_curves = []
    missing_curves = []
    for model, file_name in CALIBRATION_CURVE_FILES:
        path = find_result_file(file_name)
        if path is None:
            missing_curves.append(file_name)
            continue
        curve = load_csv(
            file_name,
            {"predicted", "observed_ipcw", "n"},
            directory=path.parent,
        )
        n_values = pd.to_numeric(curve["n"], errors="coerce")
        predicted = pd.to_numeric(curve["predicted"], errors="coerce")
        observed = pd.to_numeric(curve["observed_ipcw"], errors="coerce")
        if (
            len(curve) != 5
            or n_values.isna().any()
            or not n_values.eq(41).all()
            or predicted.isna().any()
            or observed.isna().any()
            or not predicted.between(0, 1).all()
            or not observed.between(0, 1).all()
        ):
            st.error(
                f"{file_name} must contain five valid points with n = 41 "
                "for every point and values between 0 and 1."
            )
            st.stop()
        available_curves.append((model, curve))

    if missing_curves:
        st.warning(
            "Calibration curve source files are not in the repository: "
            + ", ".join(missing_curves)
            + ". No points are approximated or generated."
        )
    if available_curves:
        chart_columns = st.columns(2)
        for index, (model, curve) in enumerate(available_curves):
            with chart_columns[index % 2]:
                curve = curve.assign(
                    predicted=pd.to_numeric(curve["predicted"]),
                    observed_ipcw=pd.to_numeric(curve["observed_ipcw"]),
                ).sort_values("predicted")
                fig = px.line(
                    curve,
                    x="predicted",
                    y="observed_ipcw",
                    markers=True,
                    hover_data=["n"],
                    title=f"{model} - 48-month calibration",
                    labels={
                        "predicted": "Mean predicted survival",
                        "observed_ipcw": "Observed survival (IPCW)",
                    },
                )
                fig.add_shape(
                    type="line",
                    x0=0,
                    y0=0,
                    x1=1,
                    y1=1,
                    line=dict(dash="dash"),
                )
                fig.update_xaxes(range=[0, 1])
                fig.update_yaxes(range=[0, 1])
                st.plotly_chart(style_publication_plot(fig), width="stretch")
    else:
        st.info(
            "The 48-month summary is loaded from calibration_results.csv. "
            "The repository's older grouped calibration table is not a substitute "
            "for the missing five-point curve files."
        )

elif page == "Missing-Modality Analysis":
    st.header("Missing-Modality Analysis")
    st.dataframe(
        MISSING_MODALITY_RESULTS.style.format(
            {"C-index": "{:.6f}", "Delta C-index": "{:+.6f}"}
        ),
        width="stretch",
        hide_index=True,
    )

    fig = px.bar(
        MISSING_MODALITY_RESULTS,
        x="Scenario",
        y="C-index",
        title="Verified missing-modality scenarios",
        labels={"C-index": "C-index"},
    )
    fig.update_yaxes(range=[0, 1])
    st.plotly_chart(style_publication_plot(fig), width="stretch")

    st.info(
        "All three paired-difference confidence intervals include zero. "
        "These results do not establish statistically significant improvements "
        "or declines."
    )
    st.caption(
        "Values are from the verified manuscript results supplied for this "
        "synchronization; the repository's older scenario table is not displayed."
    )

elif page == "Survival Analysis":
    st.header("Survival Analysis")
    summary = load_json(
        "KM_Analysis_Summary.json",
        {
            "landmark_month",
            "prediction_horizon_months",
            "patients",
            "events",
            "censored",
            "KM_survival_at_60_months",
            "KM_95CI_lower",
            "KM_95CI_upper",
            "endpoint_type",
            "death_handling",
        },
    )

    metrics = st.columns(4)
    metrics[0].metric("Patients", f"{summary['patients']:,}")
    metrics[1].metric("Events", f"{summary['events']:,}")
    metrics[2].metric("Landmark", f"{summary['landmark_month']} months")
    metrics[3].metric(
        "KM survival at 60 months",
        f"{summary['KM_survival_at_60_months']:.3f}",
    )
    st.write(
        "KM survival 95% CI: "
        f"{summary['KM_95CI_lower']:.3f} - {summary['KM_95CI_upper']:.3f}"
    )
    st.caption(
        f"Existing endpoint description: {summary['endpoint_type']}. "
        f"Death handling: {summary['death_handling']}."
    )

    st.subheader("Existing Kaplan-Meier output")
    show_image(
        FIGURES / "landmark_KM_curve.png",
        "Existing landmark Kaplan-Meier figure",
    )

    st.subheader("Number at risk")
    number_at_risk = load_csv(
        "KM_Number_At_Risk.csv",
        {"Months", "Patients_at_risk"},
        directory=ROOT,
    )
    st.dataframe(number_at_risk, width="stretch", hide_index=True)

elif page == "Explainability":
    st.header("Explainability")
    st.caption(
        "The checked-in explainability outputs are Cox coefficients. "
        "No SHAP values or feature-importance outputs are inferred."
    )
    model = st.selectbox("Select model", list(MODEL_CODES))
    model_file_code = {
        "Clinical": "Clinical",
        "Clinical + RNA": "Clinical_RNA",
        "Clinical + CNA": "Clinical_CNA",
        "Multi-Omics": "Multi_Omics",
    }[model]
    coefficients = load_csv(
        f"Coefficients_{model_file_code}.csv",
        {"Feature", "coef", "Absolute_Coefficient"},
    )
    top_coefficients = coefficients.sort_values(
        "Absolute_Coefficient", ascending=False
    ).head(15)
    fig = px.bar(
        top_coefficients.sort_values("coef"),
        x="coef",
        y="Feature",
        orientation="h",
        title=f"Top Cox coefficients by absolute magnitude - {model}",
        labels={"coef": "Cox coefficient"},
    )
    st.plotly_chart(style_publication_plot(fig), width="stretch")
    st.dataframe(coefficients, width="stretch", hide_index=True)
    st.caption(
        "Coefficients describe fitted associations; they are not causal effects "
        "or validated biomarkers."
    )

elif page == "Research Visualization Platform":
    st.header("Research Visualization Platform")
    st.write(
        "This gallery includes existing architecture, survival, and coefficient "
        "figures with corresponding outputs available in the repository. "
        "Legacy performance, modality, and 36-month calibration plots that "
        "conflict with or do not represent the verified manuscript results are "
        "intentionally excluded."
    )

    st.subheader("Research architecture")
    show_research_architecture()

    st.subheader("Survival analysis")
    show_image(
        FIGURES / "landmark_KM_curve.png",
        "Existing landmark Kaplan-Meier figure",
    )

    st.subheader("Cox coefficient analysis")
    show_image(
        FIGURES / "Figure_Cox_Coefficients.png",
        "Existing Cox coefficient figure; see model-specific coefficient tables",
    )
