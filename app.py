import json
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
PHASE2_PATH = RESULTS / "phase2_primary_metrics.json"
LEGACY_DIR = RESULTS / "locked_runA"
MODEL_ORDER = [
    "Clinical",
    "Clinical + RNA PCA",
    "Clinical + CNA PCA",
    "Multi-omics PCA",
]


def stop_with_error(message):
    st.error(message)
    st.stop()


def load_phase2_metrics():
    try:
        with PHASE2_PATH.open(encoding="utf-8") as source:
            metrics = json.load(source)
    except (OSError, ValueError) as error:
        stop_with_error(f"Could not read {PHASE2_PATH.relative_to(ROOT)}: {error}")
    if not isinstance(metrics, dict) or not isinstance(metrics.get("cohort"), dict):
        stop_with_error("The Phase 2 metrics file is missing its cohort data.")
    return metrics


def read_audit_csv(file_name, required_columns=()):
    path = LEGACY_DIR / file_name
    if not path.is_file():
        path = RESULTS / file_name
    if not path.is_file():
        st.warning(f"Quarantined Run A audit source unavailable: `{path.relative_to(ROOT)}`.")
        return None
    try:
        frame = pd.read_csv(path)
    except (OSError, ValueError, UnicodeError) as error:
        stop_with_error(f"Could not read {path.relative_to(ROOT)}: {error}")
    missing = sorted(set(required_columns) - set(frame.columns))
    if frame.empty or missing:
        stop_with_error(
            f"{path.relative_to(ROOT)} is empty or missing required columns: "
            f"{', '.join(missing)}"
        )
    st.caption(f"Quarantined source: `{path.relative_to(ROOT).as_posix()}`")
    return frame


def format_percent(value):
    return f"{value * 100:.2f}%"


st.set_page_config(
    page_title="Breast Cancer Landmark RFS Research Dashboard",
    page_icon="🔬",
    layout="wide",
)

metrics = load_phase2_metrics()
source_label = metrics["source_label"]
disclaimer = metrics["research_disclaimer"]

st.title("Breast Cancer Landmark RFS Research Dashboard")
st.caption(f"Primary analysis: Phase 2 nested cross-validation | Source: {source_label}")
st.error(disclaimer["banner"])
st.warning(disclaimer["details"])

page = st.sidebar.radio(
    "Research sections",
    [
        "Research Overview",
        "Model Comparison",
        "Calibration Analysis",
        "Missing-Modality Analysis",
        "Survival Analysis",
        "Explainability",
    ],
)

if page == "Research Overview":
    st.header("Research Overview")
    st.success(
        "PRIMARY INTERNAL VALIDATION — Phase 2: 5-fold outer / 3-fold inner nested "
        "cross-validation; training-fold 2-component RNA/CNA PCA; and 200-resample "
        "Harrell bootstrap optimism correction."
    )
    cohort = metrics["cohort"]
    st.caption(source_label)
    cards = st.columns(4)
    cards[0].metric("Landmark cohort", f"N = {cohort['n']:,}")
    cards[1].metric("Recurrence events", f"{cohort['events']:,}")
    cards[2].metric("Development cohort", f"n = {cohort['development_n']:,}")
    cards[3].metric("Development events", f"{cohort['development_events']:,}")
    st.subheader("60-month Kaplan–Meier estimates")
    st.dataframe(
        pd.DataFrame(
            [
                {"Cohort": "Full landmark cohort", "60-month KM RFS": cohort["km_60_month"]["full"]},
                {"Cohort": "Development", "60-month KM RFS": cohort["km_60_month"]["development"]},
                {"Cohort": "Split cohort", "60-month KM RFS": cohort["km_60_month"]["split"]},
            ]
        ).assign(
            **{
                "60-month KM RFS": lambda frame: frame["60-month KM RFS"].map(
                    format_percent
                )
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.subheader("Primary analysis framing")
    st.write(metrics["phase2_protocol"])
    st.info(
        "The primary Cox/KM estimand is operational cause-specific RFS: 102 competing "
        "deaths without recorded recurrence were censored. This is not a clinically "
        "validated prediction tool."
    )
    st.subheader("Cohort and assay provenance")
    st.write(
        "The `data_clinical_sample.txt` file is absent, so baseline assay timing is "
        "unverified. The 20-gene panel selection provenance is unconfirmed; the "
        "template has 0 pending rows, which does not establish pre-specification or "
        "the identity of a pre-specified panel."
    )
    with st.expander("Quarantined Legacy Audit (Supplementary Only)", expanded=False):
        st.warning(
            "Run A is not the primary validation. It used fixed penalizer = 0.1 and "
            "l1_ratio = 0.0 on `05_test_predictions.csv` (n = 205, 30 events)."
        )
        legacy = read_audit_csv(
            "Table_Final_Model_Performance.csv",
            {"Model", "C-index", "CI_lower", "CI_upper"},
        )
        if legacy is None:
            path = RESULTS / "Table_Final_Model_Performance.csv"
            if path.is_file():
                legacy = pd.read_csv(path)
                st.caption(f"Quarantined source: `{path.relative_to(ROOT).as_posix()}`")
        if legacy is not None:
            st.dataframe(legacy, hide_index=True, width="stretch")

elif page == "Model Comparison":
    st.header("Model Comparison")
    st.success(
        "PRIMARY INTERNAL VALIDATION — Phase 2 nested cross-validation "
        "(development cohort n = 817, 121 events)."
    )
    st.caption(source_label)
    models = pd.DataFrame(metrics["phase2_models"])
    models = models.set_index("model").loc[MODEL_ORDER].reset_index()
    st.dataframe(
        models.rename(
            columns={
                "model": "Model",
                "mean_penalizer": "Mean penalizer",
                "mean_inner_cv_c": "Mean inner-CV C",
                "outer_oof_c": "Outer OOF C",
                "apparent_c": "Apparent C",
                "optimism": "Harrell optimism",
                "corrected_c": "Optimism-corrected C",
                "mean_encoded_features": "Mean encoded features",
            }
        ).style.format(
            {
                "Mean penalizer": "{:.2f}",
                "Mean inner-CV C": "{:.4f}",
                "Outer OOF C": "{:.4f}",
                "Apparent C": "{:.4f}",
                "Harrell optimism": "{:.4f}",
                "Optimism-corrected C": "{:.4f}",
                "Mean encoded features": "{:.1f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )

    st.subheader("Paired out-of-fold contrasts")
    st.caption(
        "1,000 paired bootstraps; seed 42. BH-FDR q-values are reported for the "
        "five secondary contrasts; no q-value is assigned to the primary contrast."
    )
    contrasts = pd.DataFrame(metrics["pairwise_oof_contrasts"])
    st.dataframe(
        contrasts.rename(
            columns={
                "comparison": "Comparison",
                "delta_c": "dC",
                "ci_lower": "95% CI lower",
                "ci_upper": "95% CI upper",
                "p_value": "p",
                "q_value": "BH-FDR q",
            }
        ).style.format(
            {
                "dC": "{:+.4f}",
                "95% CI lower": "{:+.4f}",
                "95% CI upper": "{:+.4f}",
                "p": "{:.3f}",
                "BH-FDR q": lambda value: "—" if pd.isna(value) else f"{value:.3f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )

    st.subheader("Approximate CTS5 comparator and 80%-power MDE")
    st.dataframe(pd.DataFrame(metrics["comparators"]), hide_index=True, width="stretch")
    st.dataframe(pd.DataFrame(metrics["power_mdes"]), hide_index=True, width="stretch")

    sensitivity = metrics["penalizer_sensitivity"]
    st.subheader("Penalizer sensitivity and reconciliation")
    st.write(
        f"Penalizer sensitivity range: **{sensitivity['minimum']:.2f} to "
        f"{sensitivity['maximum']:.1f}**. {sensitivity['note']}"
    )
    st.info(metrics["reconciliation_note"])
    with st.expander("Quarantined Legacy Audit (Supplementary Only)", expanded=False):
        st.warning(
            "Run A fixed-penalizer held-out split C-indices are not a Phase 2 "
            "validation result."
        )
        legacy = read_audit_csv(
            "Table_Final_Model_Performance.csv",
            {"Model", "C-index", "CI_lower", "CI_upper"},
        )
        if legacy is None:
            fallback = RESULTS / "Table_Final_Model_Performance.csv"
            if fallback.is_file():
                legacy = pd.read_csv(fallback)
                st.caption(f"Quarantined source: `{fallback.relative_to(ROOT).as_posix()}`")
        if legacy is not None:
            st.dataframe(legacy, hide_index=True, width="stretch")

elif page == "Calibration Analysis":
    st.header("Calibration Analysis")
    st.success("Phase 2 is primary; the calibration limitation below applies to that analysis.")
    calibration = metrics["calibration"]
    st.warning(
        f"Primary calibration slopes at penalizer 5.0–10.0 were omitted because of "
        f"numerical instability (slopes 12.9–25.6; {calibration['warning']}). "
        "No primary calibration slope is reported."
    )
    with st.expander("Quarantined Legacy Audit (Supplementary Only)", expanded=False):
        st.warning(
            "All results below are Run A only and do not represent Phase 2 "
            "calibration."
        )
        brier = read_audit_csv(
            "01_RunA_60m_IPCW_Brier_verified.csv",
            {
                "Model",
                "IPCW_Brier_60m",
                "Null_KM_Brier_60m",
                "Brier_Skill_Score",
                "G_left_60m",
            },
        )
        if brier is not None:
            st.dataframe(brier, hide_index=True, width="stretch")
            st.caption(
                "Run A reference: G(60−) = 0.717303; KM null survival = 0.829666; "
                "KM null Brier = 0.1413."
            )
        tertiles = read_audit_csv(
            "05_calibration.csv",
            {
                "Model",
                "Bin",
                "Patients",
                "Events",
                "Mean_predicted_RFS",
                "Observed_KM_RFS",
            },
        )
        if tertiles is None:
            tertiles_path = RESULTS / "05_calibration.csv"
            if tertiles_path.is_file():
                tertiles = pd.read_csv(tertiles_path)
                st.caption(
                    f"Quarantined source: `{tertiles_path.relative_to(ROOT).as_posix()}`"
                )
        if tertiles is not None:
            st.subheader("Run A 60-month three-tertile calibration")
            st.dataframe(tertiles, hide_index=True, width="stretch")

elif page == "Missing-Modality Analysis":
    st.header("Missing-Modality Analysis")
    with st.expander("Quarantined Legacy Audit (Supplementary Only)", expanded=False):
        st.warning(
            "Run A same-model inference-time masking only; not retraining and not "
            "Phase 2."
        )
        masking = read_audit_csv(
            "missing_modality_results_RunA_verified.csv",
            {"Scenario", "C_index", "Delta_C_index", "CI_lower", "CI_upper"},
        )
        if masking is not None:
            st.dataframe(masking, hide_index=True, width="stretch")
            st.caption(
                "Run A estimates: RNA missing 0.5676, CNA missing 0.5672, both "
                "missing 0.5784; all paired 95% confidence intervals span 0. These "
                "are inference-time masks of the same fitted model, not retrained "
                "models."
            )

elif page == "Survival Analysis":
    st.header("Survival Analysis")
    st.caption(source_label)
    cohort = metrics["cohort"]
    st.subheader("Landmark cohort and numbers at risk")
    risk = pd.DataFrame(cohort["at_risk"])
    st.dataframe(risk, hide_index=True, width="stretch")
    st.subheader("60-month competing-risk estimates")
    cif = metrics["competing_risks_60_month"]
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Estimate": "Aalen–Johansen recurrence CIF",
                    "Value": f"{cif['recurrence_cif'] * 100:.2f}%",
                    "95% CI": f"{cif['recurrence_ci'][0] * 100:.2f}–{cif['recurrence_ci'][1] * 100:.2f}%",
                },
                {
                    "Estimate": "Aalen–Johansen death CIF",
                    "Value": f"{cif['death_cif'] * 100:.2f}%",
                    "95% CI": f"{cif['death_ci'][0] * 100:.2f}–{cif['death_ci'][1] * 100:.2f}%",
                },
                {
                    "Estimate": "Naive 1 − KM recurrence",
                    "Value": f"{cif['naive_one_minus_km'] * 100:.2f}%",
                    "95% CI": "—",
                },
                {
                    "Estimate": "Naive 1 − KM minus recurrence CIF",
                    "Value": f"+{cif['naive_gap_percentage_points']:.2f} pp",
                    "95% CI": "—",
                },
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    st.info(
        "The 60-month Aalen–Johansen estimates are competing-risk summaries. "
        "The primary Cox/KM analysis censors 102 competing deaths without "
        "recorded recurrence."
    )

elif page == "Explainability":
    st.header("Explainability")
    with st.expander("Quarantined Legacy Audit (Supplementary Only)", expanded=False):
        st.warning(
            "Run A legacy audit only — these 15 clinical Cox coefficients are not "
            "Phase 2 explanations."
        )
        st.error("No SHAP values are computed or inferred.")
        coefficients_path = RESULTS / "Coefficients_Clinical.csv"
        if coefficients_path.is_file():
            coefficients = pd.read_csv(coefficients_path)
            required = {"Feature", "coef"}
            if missing := sorted(required - set(coefficients.columns)):
                stop_with_error(
                    f"{coefficients_path.relative_to(ROOT)} is missing columns: "
                    f"{', '.join(missing)}"
                )
            coefficients["Absolute_Coefficient"] = coefficients["coef"].abs()
            top = coefficients.nlargest(15, "Absolute_Coefficient").sort_values("coef")
            st.caption(
                f"Quarantined source: `{coefficients_path.relative_to(ROOT).as_posix()}`"
            )
            st.bar_chart(top.set_index("Feature")["coef"], horizontal=True)
            st.dataframe(top, hide_index=True, width="stretch")
        else:
            st.warning(
                f"Quarantined coefficient source unavailable: "
                f"`{coefficients_path.relative_to(ROOT).as_posix()}`."
            )
