import hashlib
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from dashboard_visualizations import (
    build_at_risk_chart,
    build_coefficient_chart,
    build_cohort_chart,
    build_missing_modality_chart,
    build_performance_chart,
)


ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
LOCKED_RESULTS = RESULTS / "locked_runA"
LOCKED_FIGURES = ROOT / "figures" / "locked_runA"
SUPPLEMENTARY_FIGURES = ROOT / "figures" / "supplementary"
AUDIT_STATUS = ROOT / "audit" / "status_LOCKED_RunA.json"
PREDICTIONS_CSV = ROOT / "phase_C_results" / "05_test_predictions.csv"
LOCKED_PREDICTIONS_SHA256 = (
    "bddac7af62da37181beec91bd8ef056ff9e641a3158fb587887d3569a07b9805"
)

MODEL_ORDER = ["Clinical", "Clinical + RNA", "Clinical + CNA", "Multi-Omics"]

RUN_A_DEFAULTS = {
    "cohort": {
        "source_records": 2509,
        "hr_positive_her2_negative": 1413,
        "alive_over_60_months": 1135,
        "landmark_eligible": 1022,
        "training": {
            "patients": 817,
            "events": 121,
            "censored": 696,
            "followup_min": 0.7,
            "followup_max": 60.0,
        },
        "test": {
            "patients": 205,
            "events": 30,
            "censored": 175,
            "followup_min": 1.8,
            "followup_max": 60.0,
        },
        "events": 151,
        "censored": 871,
        "post_horizon_recurrences": 108,
        "competing_deaths": 102,
    },
    "models": [
        {
            "model": "Clinical",
            "c_index": 0.5605,
            "ci_lower": 0.4609,
            "ci_upper": 0.6596,
            "raw_features": 10,
            "encoded_features": 15,
        },
        {
            "model": "Clinical + RNA",
            "c_index": 0.5595,
            "ci_lower": 0.4528,
            "ci_upper": 0.6641,
            "raw_features": 30,
            "encoded_features": 35,
        },
        {
            "model": "Clinical + CNA",
            "c_index": 0.5613,
            "ci_lower": 0.4481,
            "ci_upper": 0.6767,
            "raw_features": 30,
            "encoded_features": 35,
        },
        {
            "model": "Multi-Omics",
            "c_index": 0.5446,
            "ci_lower": 0.4385,
            "ci_upper": 0.6546,
            "raw_features": 50,
            "encoded_features": 55,
        },
    ],
    "paired_differences": [
        {
            "comparison": "Clinical + RNA vs Clinical",
            "delta": -0.0010,
            "ci_lower": -0.0716,
            "ci_upper": 0.0724,
        },
        {
            "comparison": "Clinical + CNA vs Clinical",
            "delta": 0.0008,
            "ci_lower": -0.1086,
            "ci_upper": 0.1095,
        },
        {
            "comparison": "Multi-omics vs Clinical",
            "delta": -0.0159,
            "ci_lower": -0.1165,
            "ci_upper": 0.0964,
        },
        {
            "comparison": "Multi-omics vs Clinical + RNA",
            "delta": -0.0149,
            "ci_lower": -0.1065,
            "ci_upper": 0.0646,
        },
        {
            "comparison": "Multi-omics vs Clinical + CNA",
            "delta": -0.0167,
            "ci_lower": -0.0665,
            "ci_upper": 0.0323,
        },
        {
            "comparison": "Clinical + CNA vs Clinical + RNA",
            "delta": 0.0018,
            "ci_lower": -0.1201,
            "ci_upper": 0.1123,
        },
    ],
    "calibration": [
        {
            "model": "Clinical",
            "ipcw_brier": 0.1403,
            "brier_skill_score": 0.0075,
            "mean_predicted_rfs": 0.8371,
            "calibration_error": 0.0074,
            "error_ci_lower": -0.0485,
            "error_ci_upper": 0.0673,
            "slope": 0.7864,
            "slope_ci_lower": -0.3338,
            "slope_ci_upper": 1.9066,
            "slope_p": 0.1689,
        },
        {
            "model": "Clinical + RNA",
            "ipcw_brier": 0.1418,
            "brier_skill_score": -0.0033,
            "mean_predicted_rfs": 0.8423,
            "calibration_error": 0.0126,
            "error_ci_lower": -0.0401,
            "error_ci_upper": 0.0718,
            "slope": 0.5007,
            "slope_ci_lower": -0.3374,
            "slope_ci_upper": 1.3387,
            "slope_p": 0.2416,
        },
        {
            "model": "Clinical + CNA",
            "ipcw_brier": 0.1419,
            "brier_skill_score": -0.0044,
            "mean_predicted_rfs": 0.8442,
            "calibration_error": 0.0145,
            "error_ci_lower": -0.0389,
            "error_ci_upper": 0.0706,
            "slope": 0.4304,
            "slope_ci_lower": -0.2794,
            "slope_ci_upper": 1.1401,
            "slope_p": 0.2347,
        },
        {
            "model": "Multi-Omics",
            "ipcw_brier": 0.1433,
            "brier_skill_score": -0.0142,
            "mean_predicted_rfs": 0.8459,
            "calibration_error": 0.0163,
            "error_ci_lower": -0.0373,
            "error_ci_upper": 0.0719,
            "slope": 0.3292,
            "slope_ci_lower": -0.2952,
            "slope_ci_upper": 0.9537,
            "slope_p": 0.3014,
        },
    ],
    "masking": [
        {
            "scenario": "All modalities",
            "c_index": 0.5446,
            "delta": 0.0,
            "ci_lower": None,
            "ci_upper": None,
        },
        {
            "scenario": "RNA missing",
            "c_index": 0.5676,
            "delta": 0.0230,
            "ci_lower": -0.0287,
            "ci_upper": 0.0774,
        },
        {
            "scenario": "CNA missing",
            "c_index": 0.5672,
            "delta": 0.0226,
            "ci_lower": -0.0624,
            "ci_upper": 0.1145,
        },
        {
            "scenario": "Both omics missing",
            "c_index": 0.5784,
            "delta": 0.0339,
            "ci_lower": -0.0802,
            "ci_upper": 0.1419,
        },
    ],
    "survival": {
        "landmark_months": 60,
        "horizon_months": 60,
        "administrative_censor_month": 120,
        "km_event_free": 0.8333,
        "km_ci_lower": 0.8072,
        "km_ci_upper": 0.8562,
        "training_km_event_free": 0.8342,
        "training_km_ci_lower": 0.8049,
        "training_km_ci_upper": 0.8595,
        "test_km_event_free": 0.8297,
        "test_km_ci_lower": 0.7649,
        "test_km_ci_upper": 0.8780,
        "risk_times": [0, 12, 24, 36, 48, 60],
        "at_risk": [1022, 946, 872, 793, 714, 627],
        "naive_recurrence": {
            "estimate": 0.1667,
            "ci_lower": 0.1441,
            "ci_upper": 0.1909,
        },
        "aj_recurrence": {
            "events": 151,
            "estimate": 0.1586,
            "ci_lower": 0.1372,
            "ci_upper": 0.1819,
        },
        "aj_death": {
            "events": 102,
            "estimate": 0.1088,
            "ci_lower": 0.0895,
            "ci_upper": 0.1280,
        },
        "overestimation_gap": {
            "estimate": 0.0081,
            "ci_lower": 0.0059,
            "ci_upper": 0.0106,
        },
        "bootstrap_replicates": 2000,
        "bootstrap_seed": 42,
    },
    "architecture": {
        "penalizer": 0.1,
        "l1_ratio": 0.0,
        "gene_panel_size": 20,
        "rna_cna_overlap": "20/20",
        "regex_leakage_hits": 0,
        "phase_c_phase_d_max_abs_beta_delta": 0.0,
        "masking_max_abs_parity_delta": 4.44e-16,
    },
    "inference": {
        "g_60": 0.7173,
        "null_km_brier": 0.1413,
        "bootstraps": 2000,
        "seed": 42,
    },
}

COEFFICIENT_FILES = {
    "Clinical": "Coefficients_Clinical.csv",
    "Clinical + RNA": "Coefficients_Clinical_RNA.csv",
    "Clinical + CNA": "Coefficients_Clinical_CNA.csv",
    "Multi-Omics": "Coefficients_Multi_Omics.csv",
}


def stop_with_error(message):
    st.error(message)
    st.stop()


def load_runA_bundle():
    provenance = "Run A constants supplied for the locked analysis"
    if AUDIT_STATUS.is_file():
        try:
            with AUDIT_STATUS.open(encoding="utf-8") as audit_file:
                audit = json.load(audit_file)
        except (OSError, ValueError) as error:
            stop_with_error(f"Could not read Run A audit status: {error}")
        if not isinstance(audit, dict) or audit.get(
            "prediction_sha256_verified"
        ) is not True:
            stop_with_error(
                "Run A audit status does not confirm "
                "prediction_sha256_verified = true. Primary results are blocked."
            )
        recorded_hash = audit.get("prediction_sha256")
        if recorded_hash is not None and recorded_hash != LOCKED_PREDICTIONS_SHA256:
            stop_with_error(
                "Run A audit status refers to a different prediction checksum. "
                "Primary results are blocked."
            )
        provenance = "Run A constants; audit status confirms prediction checksum"

    if PREDICTIONS_CSV.is_file():
        try:
            digest = hashlib.sha256(PREDICTIONS_CSV.read_bytes()).hexdigest()
        except OSError as error:
            stop_with_error(f"Could not read the Run A prediction CSV: {error}")
        if digest != LOCKED_PREDICTIONS_SHA256:
            stop_with_error(
                "The Run A prediction CSV checksum does not match the locked "
                "SHA-256. Primary results are blocked."
            )
        provenance = "Run A constants; prediction CSV checksum verified"
    elif not AUDIT_STATUS.is_file():
        provenance = (
            "Run A constants fallback; locked prediction CSV and audit status "
            "are not present in this checkout"
        )

    return {**RUN_A_DEFAULTS, "provenance": provenance}


def optional_locked_csv(file_name, required_columns):
    path = LOCKED_RESULTS / file_name
    if not path.is_file():
        return None
    try:
        frame = pd.read_csv(path)
    except (OSError, ValueError, UnicodeError) as error:
        stop_with_error(f"Could not read {path.relative_to(ROOT)}: {error}")
    missing_columns = sorted(set(required_columns) - set(frame.columns))
    if frame.empty or missing_columns:
        stop_with_error(
            f"{path.relative_to(ROOT)} is empty or missing required columns: "
            f"{', '.join(missing_columns)}"
        )
    frame["coef"] = pd.to_numeric(frame["coef"], errors="coerce")
    if frame["coef"].isna().any():
        stop_with_error(
            f"{path.relative_to(ROOT)} contains invalid Run A coefficients."
        )
    frame["Absolute_Coefficient"] = frame["coef"].abs()
    return frame


def show_optional_figure(directory, file_name, caption):
    path = directory / file_name
    if path.is_file():
        st.image(str(path), caption=caption, width="stretch")


st.set_page_config(
    page_title="Breast Cancer Landmark RFS Research Dashboard",
    page_icon="🔬",
    layout="wide",
)

bundle = load_runA_bundle()
cohort = bundle["cohort"]
survival = bundle["survival"]
models = pd.DataFrame(bundle["models"])
paired = pd.DataFrame(bundle["paired_differences"])
calibration = pd.DataFrame(bundle["calibration"])
masking = pd.DataFrame(bundle["masking"])

st.title("Breast Cancer Landmark RFS Research Dashboard")
st.caption(
    "Locked Run A | 60-month landmark | 60-month post-landmark horizon "
    "| administrative censoring at month 120"
)
st.warning("Research use only; not clinically validated.")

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
    st.caption(bundle["provenance"])
    st.write(
        "Retrospective, exploratory analysis of the brca_metabric cBioPortal "
        "cohort. The operational endpoint is cause-specific recurrence-free "
        "survival (RFS), not a verified distant-recurrence endpoint."
    )

    st.subheader("Cohort flow")
    funnel = pd.DataFrame(
        [
            {"Cohort step": "Source records", "Patients": cohort["source_records"]},
            {
                "Cohort step": "HR+/HER2-",
                "Patients": cohort["hr_positive_her2_negative"],
            },
            {
                "Cohort step": "Alive > 60 months",
                "Patients": cohort["alive_over_60_months"],
            },
            {
                "Cohort step": "Landmark eligible",
                "Patients": cohort["landmark_eligible"],
            },
        ]
    )
    st.dataframe(funnel, hide_index=True, width="stretch")

    st.subheader("Landmark cohort and endpoint check")
    split_rows = []
    for label, key in [("Training", "training"), ("Held-out test", "test")]:
        split = cohort[key]
        split_rows.append(
            {
                "Split": label,
                "Patients": split["patients"],
                "Events": split["events"],
                "Censored": split["censored"],
                "Follow-up (months)": (
                    f"{split['followup_min']:.1f}–{split['followup_max']:.1f}"
                ),
            }
        )
    split_table = pd.DataFrame(split_rows)
    st.dataframe(split_table, hide_index=True, width="stretch")
    st.success(
        "PASS endpoint check: 817 training + 205 held-out test = 1,022 "
        "landmark-eligible participants."
    )
    chart_cohort = pd.DataFrame(
        [
            {
                "Cohort": "Training",
                "Patients": cohort["training"]["patients"],
                "Events": cohort["training"]["events"],
                "Censored": cohort["training"]["censored"],
            },
            {
                "Cohort": "Testing",
                "Patients": cohort["test"]["patients"],
                "Events": cohort["test"]["events"],
                "Censored": cohort["test"]["censored"],
            },
        ]
    )
    st.plotly_chart(build_cohort_chart(chart_cohort), width="stretch")

    st.subheader("Operational endpoint accounting")
    st.write(
        f"{cohort['events']} operational cause-specific RFS events and "
        f"{cohort['censored']} censored participants in months 60–120. "
        f"Censoring includes {cohort['post_horizon_recurrences']} recurrences "
        f"after month 120 and {cohort['competing_deaths']} competing deaths "
        "without a recorded recurrence in months 60–120."
    )
    st.warning(
        "The 50/50 predictors are UNVERIFIED for availability at month 60. "
        "The endpoint is operational cause-specific RFS; distant-recurrence "
        "verification and external validation are not established."
    )

    st.subheader("Frozen model architecture")
    architecture = pd.DataFrame(bundle["models"])[
        ["model", "raw_features", "encoded_features"]
    ].rename(
        columns={
            "model": "Model",
            "raw_features": "Raw features",
            "encoded_features": "Encoded features",
        }
    )
    st.dataframe(architecture, hide_index=True, width="stretch")
    st.caption(
        "Pure L2 Ridge Cox (penalizer = 0.1; l1_ratio = 0.0). RNA and CNA "
        f"use the same {bundle['architecture']['gene_panel_size']}-gene panel "
        f"({bundle['architecture']['rna_cna_overlap']} overlap); "
        f"{bundle['architecture']['regex_leakage_hits']} regex leakage hits; "
        "phase_C and phase_D weights match "
        f"(max |Δβ| = "
        f"{bundle['architecture']['phase_c_phase_d_max_abs_beta_delta']:.1f})."
    )

elif page == "Model Comparison":
    st.header("Model Comparison")
    st.caption(
        "Primary held-out test: N = 205, 30 events; 2,000 bootstrap "
        "replicates, seed 42."
    )
    performance = models.rename(
        columns={
            "model": "Model",
            "c_index": "C-index",
            "ci_lower": "95% CI lower",
            "ci_upper": "95% CI upper",
        }
    )
    st.dataframe(
        performance[
            ["Model", "C-index", "95% CI lower", "95% CI upper"]
        ].style.format(
            {
                "C-index": "{:.4f}",
                "95% CI lower": "{:.4f}",
                "95% CI upper": "{:.4f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )
    chart_data = performance.rename(
        columns={
            "C-index": "Test C-index",
            "95% CI lower": "CI lower",
            "95% CI upper": "CI upper",
        }
    ).assign(**{"Test patients": 205, "Test events": 30})
    st.plotly_chart(build_performance_chart(chart_data), width="stretch")

    st.subheader("All paired bootstrap differences (ΔC = A − B)")
    paired_display = paired.rename(
        columns={
            "comparison": "Comparison",
            "delta": "ΔC",
            "ci_lower": "95% CI lower",
            "ci_upper": "95% CI upper",
        }
    )
    st.dataframe(
        paired_display.style.format(
            {
                "ΔC": "{:+.4f}",
                "95% CI lower": "{:+.4f}",
                "95% CI upper": "{:+.4f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.info(
        "All six paired 95% confidence intervals span zero; none establishes "
        "a difference in held-out discrimination."
    )

elif page == "Calibration Analysis":
    st.header("Calibration Analysis")
    st.caption(
        "60-month horizon; G(60−) = 0.7173; null Kaplan–Meier Brier = 0.1413. "
        "Calibration/inference bootstrap: 2,000 replicates, seed 42."
    )
    st.subheader("IPCW Brier score and Brier skill score")
    calibration_display = calibration[
        [
            "model",
            "ipcw_brier",
            "brier_skill_score",
            "mean_predicted_rfs",
            "calibration_error",
            "error_ci_lower",
            "error_ci_upper",
        ]
    ].rename(
        columns={
            "model": "Model",
            "ipcw_brier": "IPCW Brier",
            "brier_skill_score": "BSS vs null",
            "mean_predicted_rfs": "Mean predicted RFS",
            "calibration_error": "Error",
            "error_ci_lower": "Error CI lower",
            "error_ci_upper": "Error CI upper",
        }
    )
    st.dataframe(
        calibration_display.style.format(
            {
                "IPCW Brier": "{:.4f}",
                "BSS vs null": "{:+.4f}",
                "Mean predicted RFS": "{:.4f}",
                "Error": "{:+.4f}",
                "Error CI lower": "{:+.4f}",
                "Error CI upper": "{:+.4f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )

    st.subheader("Recalibration slopes")
    slope_display = calibration[
        [
            "model",
            "slope",
            "slope_ci_lower",
            "slope_ci_upper",
            "slope_p",
        ]
    ].rename(
        columns={
            "model": "Model",
            "slope": "Slope",
            "slope_ci_lower": "95% CI lower",
            "slope_ci_upper": "95% CI upper",
            "slope_p": "p-value",
        }
    )
    st.dataframe(
        slope_display.style.format(
            {
                "Slope": "{:.4f}",
                "95% CI lower": "{:.4f}",
                "95% CI upper": "{:.4f}",
                "p-value": "{:.4f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.warning(
        "The Multi-omics slope CI is −0.2952 to 0.9537 and does not include "
        "1.0. Do not interpret all four slope intervals as spanning 1.0."
    )
    st.subheader("60-month three-tertile calibration")
    st.info(
        "Run A tertile-level predicted and observed values are not present in "
        "this checkout. The legacy 48-month calibration files are deliberately "
        "not substituted, and no tertile values are inferred."
    )
    show_optional_figure(
        LOCKED_FIGURES, "calibration_60_month.png", "Run A 60-month calibration"
    )

elif page == "Missing-Modality Analysis":
    st.header("Missing-Modality Analysis")
    st.caption(
        "Same frozen Multi-omics model applied at inference to the exact-parity "
        "testing cohort; maximum |Δ| = 4.44e-16."
    )
    masking_display = masking.rename(
        columns={
            "scenario": "Scenario",
            "c_index": "C-index",
            "delta": "ΔC vs reference",
            "ci_lower": "95% CI lower",
            "ci_upper": "95% CI upper",
        }
    )
    st.dataframe(
        masking_display.style.format(
            {
                "C-index": "{:.4f}",
                "ΔC vs reference": "{:+.4f}",
                "95% CI lower": "{:+.4f}",
                "95% CI upper": "{:+.4f}",
            },
            na_rep="Reference",
        ),
        hide_index=True,
        width="stretch",
    )
    chart_data = masking_display.rename(
        columns={
            "C-index": "C-index",
            "ΔC vs reference": "Delta C-index",
        }
    ).rename(columns={"Scenario": "Scenario"})
    st.plotly_chart(build_missing_modality_chart(chart_data), width="stretch")
    st.info(
        "All three paired 95% confidence intervals span zero; no masking "
        "scenario establishes a change in discrimination."
    )

elif page == "Survival Analysis":
    st.header("Survival Analysis")
    st.caption(
        "60-month Kaplan–Meier event-free estimate after the landmark; "
        "administrative censoring at month 120."
    )
    survival_metrics = st.columns(3)
    survival_metrics[0].metric(
        "Full cohort event-free",
        f"{survival['km_event_free'] * 100:.2f}%",
        f"95% CI {survival['km_ci_lower'] * 100:.2f}–"
        f"{survival['km_ci_upper'] * 100:.2f}%",
    )
    survival_metrics[1].metric(
        "Training event-free",
        f"{survival['training_km_event_free'] * 100:.2f}%",
        f"95% CI {survival['training_km_ci_lower'] * 100:.2f}–"
        f"{survival['training_km_ci_upper'] * 100:.2f}%",
    )
    survival_metrics[2].metric(
        "Held-out test event-free",
        f"{survival['test_km_event_free'] * 100:.2f}%",
        f"95% CI {survival['test_km_ci_lower'] * 100:.2f}–"
        f"{survival['test_km_ci_upper'] * 100:.2f}%",
    )
    st.caption(
        "Operational cause-specific RFS events: 151; censored: 871, including "
        "post-month-120 recurrences and competing deaths without recorded "
        "recurrence in months 60–120."
    )

    st.subheader("Competing-risk sensitivity analysis")
    cif = survival
    cif_table = pd.DataFrame(
        [
            {
                "Estimate at 60 months": "Naive 1 − KM",
                "Events": "—",
                "Estimate": cif["naive_recurrence"]["estimate"],
                "95% CI": (
                    f"{cif['naive_recurrence']['ci_lower'] * 100:.2f}–"
                    f"{cif['naive_recurrence']['ci_upper'] * 100:.2f}%"
                ),
            },
            {
                "Estimate at 60 months": "Aalen–Johansen recurrence CIF",
                "Events": str(cif["aj_recurrence"]["events"]),
                "Estimate": cif["aj_recurrence"]["estimate"],
                "95% CI": (
                    f"{cif['aj_recurrence']['ci_lower'] * 100:.2f}–"
                    f"{cif['aj_recurrence']['ci_upper'] * 100:.2f}%"
                ),
            },
            {
                "Estimate at 60 months": "Aalen–Johansen death without recurrence CIF",
                "Events": str(cif["aj_death"]["events"]),
                "Estimate": cif["aj_death"]["estimate"],
                "95% CI": (
                    f"{cif['aj_death']['ci_lower'] * 100:.2f}–"
                    f"{cif['aj_death']['ci_upper'] * 100:.2f}%"
                ),
            },
            {
                "Estimate at 60 months": "Overestimation gap (percentage points)",
                "Events": "—",
                "Estimate": cif["overestimation_gap"]["estimate"] * 100,
                "95% CI": (
                    f"{cif['overestimation_gap']['ci_lower'] * 100:.2f}–"
                    f"{cif['overestimation_gap']['ci_upper'] * 100:.2f} pp"
                ),
            },
        ]
    )
    cif_table["Estimate"] = [
        f"{value * 100:.2f}%"
        if index < 3
        else f"{value:.2f} pp"
        for index, value in enumerate(cif_table["Estimate"])
    ]
    st.dataframe(cif_table, hide_index=True, width="stretch")
    st.caption(
        "Aalen–Johansen CIF percentile intervals: 2,000 bootstrap replicates, "
        "seed 42. The competing-risk analysis is a sensitivity analysis."
    )
    show_optional_figure(
        SUPPLEMENTARY_FIGURES,
        "competing_risk_cif.png",
        "Run A competing-risk cumulative incidence",
    )

    st.subheader("Numbers at risk")
    number_at_risk = pd.DataFrame(
        {
            "Months after landmark": survival["risk_times"],
            "Patients at risk": survival["at_risk"],
        }
    )
    st.dataframe(number_at_risk, hide_index=True, width="stretch")
    st.plotly_chart(
        build_at_risk_chart(
            number_at_risk.rename(
                columns={
                    "Months after landmark": "Months",
                    "Patients at risk": "Patients_at_risk",
                }
            )
        ),
        width="stretch",
    )
    show_optional_figure(
        LOCKED_FIGURES, "landmark_KM_curve.png", "Run A landmark KM curve"
    )

elif page == "Explainability":
    st.header("Explainability")
    st.caption(
        "Pure L2 Ridge Cox coefficients (penalizer = 0.1; l1_ratio = 0.0). "
        "These are fitted coefficients, not SHAP attributions or causal effects."
    )
    selected_model = st.selectbox("Select model", MODEL_ORDER)
    coefficient_file = COEFFICIENT_FILES[selected_model]
    coefficients = optional_locked_csv(
        coefficient_file, {"Feature", "coef"}
    )
    if coefficients is None:
        count = next(
            row["encoded_features"]
            for row in bundle["models"]
            if row["model"] == selected_model
        )
        st.info(
            f"The Run A coefficient export for {selected_model} is not present "
            f"in results/locked_runA/. The fitted model has {count} encoded "
            "features; legacy coefficient files are intentionally not used."
        )
    else:
        coefficients = coefficients.sort_values(
            "Absolute_Coefficient", ascending=False
        ).head(15)
        st.plotly_chart(
            build_coefficient_chart(coefficients, selected_model),
            width="stretch",
        )
        st.dataframe(coefficients, hide_index=True, width="stretch")
        st.caption("Showing up to 15 Run A coefficients by absolute magnitude.")

    st.info(
        "Clinical has 15 encoded features. RNA, CNA, and Multi-omics top-15 "
        "coefficient listings require their Run A fitted coefficient exports. "
        "Coefficients describe fitted associations only; they are not SHAP "
        "attributions, causal effects, validated biomarkers, or clinical "
        "recommendations."
    )
