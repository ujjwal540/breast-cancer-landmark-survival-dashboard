import hashlib
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from dashboard_visualizations import (
    build_at_risk_chart,
    build_calibration_chart,
    build_coefficient_chart,
    build_cohort_chart,
    build_performance_chart,
)


ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
TABLES = ROOT / "tables"
MODEL_MANIFEST = ROOT / "models" / "manifest.json"
LOCKED_RESULTS = RESULTS / "locked_runA"
LOCKED_FIGURES = ROOT / "figures" / "locked_runA"
SUPPLEMENTARY_FIGURES = ROOT / "figures" / "supplementary"
SYNC_MANIFEST = TABLES / "dashboard_sync_manifest.json"
PREDICTION_SHA256 = (
    "bddac7af62da37181beec91bd8ef056ff9e641a3158fb587887d3569a07b9805"
)
RUN_A_SOURCE_COMMIT = "01a3358"

MODEL_LABELS = {
    "Clinical": "Clinical",
    "Clinical_RNA": "Clinical + RNA",
    "Clinical_CNA": "Clinical + CNA",
    "Multi_Omics": "Multi-Omics",
}
MODEL_ORDER = list(MODEL_LABELS.values())
COEFFICIENT_FILES = {
    "Clinical": "Coefficients_Clinical.csv",
    "Clinical + RNA": "Coefficients_Clinical_RNA.csv",
    "Clinical + CNA": "Coefficients_Clinical_CNA.csv",
    "Multi-Omics": "Coefficients_Multi_Omics.csv",
}
def stop_with_error(message):
    st.error(message)
    st.stop()


@st.cache_data(show_spinner=False)
def _read_csv_cached(path_text, content_hash, modified_ns, file_size):
    return pd.read_csv(path_text)


@st.cache_data(show_spinner=False)
def _read_json_cached(path_text, content_hash, modified_ns, file_size):
    with open(path_text, encoding="utf-8") as source:
        return json.load(source)


def file_signature(path):
    try:
        contents = path.read_bytes()
        metadata = path.stat()
    except OSError as error:
        stop_with_error(f"Could not read {path.relative_to(ROOT)}: {error}")
    return hashlib.sha256(contents).hexdigest(), metadata.st_mtime_ns, metadata.st_size


def load_sync_manifest():
    files = []
    for manifest_path in (SYNC_MANIFEST, LOCKED_RESULTS / "manifest.json"):
        if not manifest_path.is_file():
            continue
        content_hash, modified_ns, file_size = file_signature(manifest_path)
        try:
            manifest = _read_json_cached(
                str(manifest_path), content_hash, modified_ns, file_size
            )
        except (OSError, ValueError) as error:
            stop_with_error(
                f"Could not read {manifest_path.relative_to(ROOT)}: {error}"
            )
        if not isinstance(manifest, dict) or not isinstance(
            manifest.get("files", []), list
        ):
            stop_with_error(
                f"{manifest_path.relative_to(ROOT)} must contain a files list."
            )
        files.extend(manifest.get("files", []))
    return {"files": files}


def expected_export_hash(path, manifest):
    try:
        relative_path = path.relative_to(ROOT).as_posix()
    except ValueError:
        return None
    for item in manifest.get("files", []):
        if item.get("destination", "").replace("\\", "/") == relative_path:
            return item.get("sha256")
    return None


def verify_manifest_hash(path, manifest):
    expected = expected_export_hash(path, manifest)
    if expected is None:
        return False
    try:
        contents = path.read_bytes()
    except OSError as error:
        stop_with_error(f"Could not read {path.relative_to(ROOT)}: {error}")
    normalized_contents = contents.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    actual = hashlib.sha256(normalized_contents).hexdigest()
    if actual != expected:
        stop_with_error(
            f"{path.relative_to(ROOT)} does not match its synchronization-manifest hash."
        )
    return True


def find_source_file(file_name, aliases=(), locked_only=False):
    candidate_paths = [LOCKED_RESULTS / file_name]
    if not locked_only:
        if file_name == "05_test_predictions.csv":
            candidate_paths.append(ROOT / "phase_C_results" / file_name)
        for directory in (RESULTS, TABLES, ROOT):
            candidate_paths.append(directory / file_name)
            candidate_paths.extend(directory / alias for alias in aliases)
    seen = set()
    for path in candidate_paths:
        normalized_path = path.resolve()
        if normalized_path in seen:
            continue
        seen.add(normalized_path)
        if path.is_file():
            return path
    return None


def load_csv_source(file_name, aliases=(), required_columns=(), locked_only=False):
    path = find_source_file(file_name, aliases, locked_only=locked_only)
    if path is None:
        return None
    manifest_verified = verify_manifest_hash(path, SYNC_MANIFEST_DATA)
    content_hash, modified_ns, file_size = file_signature(path)
    try:
        frame = _read_csv_cached(
            str(path), content_hash, modified_ns, file_size
        )
    except (OSError, ValueError, UnicodeError) as error:
        stop_with_error(f"Could not read {path.relative_to(ROOT)}: {error}")
    missing_columns = sorted(set(required_columns) - set(frame.columns))
    if frame.empty or missing_columns:
        stop_with_error(
            f"{path.relative_to(ROOT)} is empty or missing required columns: "
            f"{', '.join(missing_columns)}"
        )
    return {
        "data": frame,
        "path": path,
        "manifest_verified": manifest_verified,
    }


def load_json_source(file_name, aliases=()):
    path = find_source_file(file_name, aliases)
    if path is None:
        return None
    content_hash, modified_ns, file_size = file_signature(path)
    try:
        data = _read_json_cached(str(path), content_hash, modified_ns, file_size)
    except (OSError, ValueError) as error:
        stop_with_error(f"Could not read {path.relative_to(ROOT)}: {error}")
    if not isinstance(data, dict):
        stop_with_error(f"{path.relative_to(ROOT)} must contain a JSON object.")
    return {
        "data": data,
        "path": path,
        "manifest_verified": verify_manifest_hash(path, SYNC_MANIFEST_DATA),
    }


def source_caption(source):
    if source is None:
        return "Source export unavailable."
    suffix = (
        " (synchronization-manifest hash verified)"
        if source["manifest_verified"]
        else " (not listed in the synchronization manifest)"
    )
    return f"Source: `{source['path'].relative_to(ROOT).as_posix()}`{suffix}"


def normalize_models(frame, column="Model"):
    values = frame[column].astype(str)
    normalized = values.map(MODEL_LABELS)
    if normalized.isna().any():
        stop_with_error(f"Unknown model label(s) in {column}: {', '.join(values)}")
    return normalized


def load_integrity_sources():
    audit_paths = [
        ROOT / "audit" / "status_LOCKED_RunA.json",
        ROOT / "audit" / "audit_status.json",
        LOCKED_RESULTS / "status_LOCKED_RunA.json",
        LOCKED_RESULTS / "audit_status.json",
    ]
    audit_path = next((path for path in audit_paths if path.is_file()), None)
    predictions_path = find_source_file(
        "05_test_predictions.csv", locked_only=False
    )
    if audit_path is None:
        audit_status = None
    else:
        content_hash, modified_ns, file_size = file_signature(audit_path)
        try:
            audit_status = _read_json_cached(
                str(audit_path), content_hash, modified_ns, file_size
            )
        except (OSError, ValueError) as error:
            stop_with_error(f"Could not read {audit_path.relative_to(ROOT)}: {error}")
        if not isinstance(audit_status, dict) or audit_status.get(
            "prediction_sha256_verified"
        ) is not True:
            stop_with_error(
                f"{audit_path.relative_to(ROOT)} must confirm "
                "prediction_sha256_verified = true."
            )
        recorded_hash = audit_status.get("prediction_sha256")
        if recorded_hash is not None and recorded_hash != PREDICTION_SHA256:
            stop_with_error("The Run A audit status records an unexpected prediction hash.")
        verify_manifest_hash(audit_path, SYNC_MANIFEST_DATA)

    prediction_verified = False
    if predictions_path is not None:
        digest, _, _ = file_signature(predictions_path)
        if digest != PREDICTION_SHA256:
            stop_with_error(
                f"{predictions_path.relative_to(ROOT)} does not match the locked "
                "Run A SHA-256."
            )
        prediction_verified = True

    missing = []
    if audit_path is None:
        missing.append(
            "audit/status_LOCKED_RunA.json or audit/audit_status.json"
        )
    if predictions_path is None:
        if audit_status is None:
            missing.append("phase_C_results/05_test_predictions.csv")
    return {
        "audit_path": audit_path,
        "audit_status": audit_status,
        "predictions_path": predictions_path,
        "prediction_verified": prediction_verified,
        "audit_verified": audit_status is not None,
        "raw_prediction_csv_present": predictions_path is not None,
        "missing": missing,
    }


def show_missing_source(path, details):
    st.warning(f"Missing Run A source: `{path}`. {details}")


def model_counts_from_manifest():
    if not MODEL_MANIFEST.is_file():
        return None
    content_hash, modified_ns, file_size = file_signature(MODEL_MANIFEST)
    try:
        manifest = _read_json_cached(
            str(MODEL_MANIFEST), content_hash, modified_ns, file_size
        )
    except (OSError, ValueError) as error:
        stop_with_error(f"Could not read {MODEL_MANIFEST.relative_to(ROOT)}: {error}")
    model_data = manifest.get("models") if isinstance(manifest, dict) else None
    if not isinstance(model_data, dict):
        stop_with_error("models/manifest.json does not contain a valid models object.")
    rows = []
    for key, label in MODEL_LABELS.items():
        model = model_data.get(key)
        if not isinstance(model, dict):
            stop_with_error(f"models/manifest.json is missing model {key}.")
        rows.append(
            {
                "Model": label,
                "Raw features": model.get("input_features"),
                "Encoded features": model.get("encoded_features"),
            }
        )
    return pd.DataFrame(rows)


def endpoint_split_table(source):
    frame = source["data"].copy()
    required = {
        "Cohort",
        "Patients",
        "Events",
        "Censored",
        "Minimum_followup",
        "Maximum_followup",
        "Landmark_months",
        "Horizon_months",
        "Endpoint_check",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        stop_with_error(
            f"{source['path'].relative_to(ROOT)} is missing columns: "
            f"{', '.join(missing)}"
        )
    frame["Cohort"] = frame["Cohort"].replace({"Testing": "Held-out test"})
    return frame


def load_calibration_summary(performance_source, uncertainty_source):
    if performance_source is None or uncertainty_source is None:
        return None
    performance = performance_source["data"].copy()
    uncertainty = uncertainty_source["data"].copy()
    required_performance = {
        "Model",
        "Mean_predicted_RFS",
        "Observed_KM_RFS",
        "Calibration_error",
    }
    required_uncertainty = {"Model", "CI_lower", "CI_upper"}
    if missing := sorted(required_performance - set(performance.columns)):
        stop_with_error(
            f"{performance_source['path'].relative_to(ROOT)} is missing columns: "
            f"{', '.join(missing)}"
        )
    if missing := sorted(required_uncertainty - set(uncertainty.columns)):
        stop_with_error(
            f"{uncertainty_source['path'].relative_to(ROOT)} is missing columns: "
            f"{', '.join(missing)}"
        )
    performance["Model"] = normalize_models(performance)
    uncertainty["Model"] = normalize_models(uncertainty)
    if not performance["Model"].is_unique or not uncertainty["Model"].is_unique:
        stop_with_error("Run A calibration summary files contain duplicate models.")
    return performance.merge(
        uncertainty[["Model", "CI_lower", "CI_upper"]],
        on="Model",
        validate="one_to_one",
        suffixes=("", "_uncertainty"),
    )


def load_coefficients(model):
    file_name = COEFFICIENT_FILES[model]
    source = load_csv_source(
        file_name,
        required_columns={"Feature", "coef"},
    )
    if source is None:
        return None
    coefficients = source["data"].copy()
    coefficients["coef"] = pd.to_numeric(coefficients["coef"], errors="coerce")
    if coefficients["coef"].isna().any():
        stop_with_error(f"{source['path'].relative_to(ROOT)} contains invalid coefficients.")
    feature_count = get_feature_count(model)
    if feature_count is not None and len(coefficients) != feature_count:
        stop_with_error(
            f"{source['path'].relative_to(ROOT)} contains {len(coefficients)} rows; "
            f"{feature_count} are required for {model}."
        )
    coefficients["Absolute_Coefficient"] = coefficients["coef"].abs()
    return source, coefficients


def get_feature_count(model):
    if MODEL_COUNTS is None:
        return None
    matching = MODEL_COUNTS.loc[MODEL_COUNTS["Model"].eq(model), "Encoded features"]
    if matching.empty:
        return None
    return int(matching.iloc[0])


st.set_page_config(
    page_title="Breast Cancer Landmark RFS Research Dashboard",
    page_icon="🔬",
    layout="wide",
)

SYNC_MANIFEST_DATA = load_sync_manifest()
INTEGRITY = load_integrity_sources()
PERFORMANCE_SOURCE = load_csv_source(
    "Table_Final_Model_Performance.csv",
    required_columns={
        "Model",
        "C-index",
        "CI_lower",
        "CI_upper",
        "Mean_predicted_RFS",
        "Observed_KM_RFS",
        "Calibration_error",
    },
)
PAIRED_SOURCE = load_csv_source(
    "Table_Paired_Comparisons.csv",
    required_columns={"Comparison", "Delta_C_index", "CI_lower", "CI_upper"},
)
ENDPOINT_SOURCE = load_csv_source(
    "Validated_Landmark_Endpoint.csv",
    aliases=("01_endpoint_audit.csv",),
    required_columns={"Cohort", "Patients", "Events", "Censored"},
)
CALIBRATION_SOURCE = load_csv_source(
    "05_calibration.csv",
    required_columns={
        "Model",
        "Bin",
        "Patients",
        "Events",
        "Mean_predicted_RFS",
        "Observed_KM_RFS",
    },
)
UNCERTAINTY_SOURCE = load_csv_source(
    "06_calibration_uncertainty.csv",
    required_columns={"Model", "CI_lower", "CI_upper", "Calibration_error"},
)
BRIER_SOURCE = load_csv_source(
    "01_RunA_60m_IPCW_Brier_verified.csv",
    required_columns={
        "Model",
        "Horizon_mo",
        "IPCW_Brier_60m",
        "Null_KM_Brier_60m",
        "Brier_Skill_Score",
        "G_left_60m",
    },
)
AJ_SOURCE = load_csv_source(
    "02_competing_risk_AJ_CIF_vs_KM.csv",
    required_columns={
        "Months_post_landmark",
        "At_risk",
        "Naive_1_minus_KM_Rec",
        "Naive_CI_lo",
        "Naive_CI_hi",
        "AJ_CIF_Recurrence",
        "CIF_Rec_CI_lo",
        "CIF_Rec_CI_hi",
        "AJ_CIF_Death_NoRec",
        "CIF_Death_CI_lo",
        "CIF_Death_CI_hi",
        "KM_Overestimate_Abs",
        "Overest_CI_lo",
        "Overest_CI_hi",
    },
)
VERIFIED_MASKING_SOURCE = load_csv_source(
    "missing_modality_results_RunA_verified.csv",
    required_columns={
        "Scenario",
        "C_index",
        "Delta_C_index",
        "CI_lower",
        "CI_upper",
        "Status",
    },
    locked_only=True,
)
MASKING_VERIFICATION_META_SOURCE = load_json_source(
    "missing_modality_verification_meta.json"
)
PROVISIONAL_MASKING_SOURCE = load_csv_source(
    "missing_modality_results_PROVISIONAL.csv",
    required_columns={"scenario", "runA_cindex", "status"},
    locked_only=True,
)
MASKING_PROVENANCE_SOURCE = load_json_source(
    "missing_modality_provenance_audit.json"
)
KM_SUMMARY_SOURCE = load_json_source("KM_Analysis_Summary.json")
RISK_SOURCE = load_csv_source(
    "KM_Number_At_Risk.csv",
    required_columns={"Months", "Patients_at_risk"},
)
MODEL_COUNTS = model_counts_from_manifest()
CALIBRATION_SUMMARY = load_calibration_summary(
    PERFORMANCE_SOURCE, UNCERTAINTY_SOURCE
)

st.title("Breast Cancer Landmark RFS Research Dashboard")
st.caption(
    f"Run A source commit: `{RUN_A_SOURCE_COMMIT}` | aggregate exports | "
    "60-month landmark | retrospective and exploratory"
)
st.warning("Research use only; not clinically validated.")

st.sidebar.caption(f"Run A source commit: `{RUN_A_SOURCE_COMMIT}`")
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
    st.write(
        "Retrospective, exploratory analysis of the brca_metabric (cBioPortal) "
        "cohort using an operational cause-specific recurrence-free survival "
        "endpoint. Distant recurrence is not independently verified."
    )
    st.subheader("Run A export integrity")
    if INTEGRITY["missing"]:
        st.warning(
            "The following Run A integrity sources are absent: "
            + "; ".join(f"`{item}`" for item in INTEGRITY["missing"])
            + "."
        )
    elif INTEGRITY["audit_verified"] and not INTEGRITY["raw_prediction_csv_present"]:
        st.success(
            "Run A audit status confirms the locked prediction SHA-256. The "
            "patient-level prediction CSV is not bundled with the dashboard."
        )
    else:
        st.success(
            "Run A prediction checksum and audit status are present and verified."
        )
    if PERFORMANCE_SOURCE is not None:
        st.caption(source_caption(PERFORMANCE_SOURCE))

    st.subheader("Landmark cohort and endpoint check")
    if ENDPOINT_SOURCE is None:
        show_missing_source(
            "results/locked_runA/Validated_Landmark_Endpoint.csv",
            "The endpoint split table is required for this view.",
        )
    else:
        endpoint = endpoint_split_table(ENDPOINT_SOURCE)
        st.dataframe(endpoint, hide_index=True, width="stretch")
        st.caption(source_caption(ENDPOINT_SOURCE))
        if endpoint["Endpoint_check"].astype(str).eq("PASS").all():
            st.success("PASS endpoint check recorded in the Run A endpoint export.")
        else:
            st.error("The Run A endpoint export does not report PASS.")
        if set(endpoint["Cohort"]) >= {"Training", "Held-out test"}:
            chart_frame = ENDPOINT_SOURCE["data"].copy()
            st.plotly_chart(build_cohort_chart(chart_frame), width="stretch")

    if MODEL_COUNTS is not None:
        st.subheader("Frozen model feature counts")
        st.dataframe(MODEL_COUNTS, hide_index=True, width="stretch")

    missing_optional = []
    if not INTEGRITY["audit_verified"]:
        missing_optional.append(
            "audit/status_LOCKED_RunA.json or audit/audit_status.json"
        )
    if not INTEGRITY["audit_verified"] and not INTEGRITY["raw_prediction_csv_present"]:
        missing_optional.append("phase_C_results/05_test_predictions.csv")
    if AJ_SOURCE is None:
        missing_optional.append(
            "results/locked_runA/02_competing_risk_AJ_CIF_vs_KM.csv"
        )
    if BRIER_SOURCE is None:
        missing_optional.append(
            "results/locked_runA/01_RunA_60m_IPCW_Brier_verified.csv"
        )
    if missing_optional:
        st.info("Additional Run A source files not found: " + "; ".join(
            f"`{path}`" for path in missing_optional
        ) + ".")
    st.warning(
        "Predictor availability at month 60 is UNVERIFIED for the 50/50 "
        "predictors. No external validation or clinical deployability is claimed."
    )

elif page == "Model Comparison":
    st.header("Model Comparison")
    if PERFORMANCE_SOURCE is None:
        show_missing_source(
            "results/locked_runA/Table_Final_Model_Performance.csv",
            "No Run A performance table is available.",
        )
    else:
        performance = PERFORMANCE_SOURCE["data"].copy()
        performance["Model"] = normalize_models(performance)
        if len(performance) != len(MODEL_ORDER) or set(performance["Model"]) != set(
            MODEL_ORDER
        ):
            stop_with_error("The Run A performance export must contain all four models.")
        display_performance = performance.rename(
            columns={
                "C-index": "Test C-index",
                "CI_lower": "95% CI lower",
                "CI_upper": "95% CI upper",
            }
        )
        st.caption(source_caption(PERFORMANCE_SOURCE))
        st.dataframe(
            display_performance[
                ["Model", "Test C-index", "95% CI lower", "95% CI upper"]
            ].style.format(
                {
                    "Test C-index": "{:.4f}",
                    "95% CI lower": "{:.4f}",
                    "95% CI upper": "{:.4f}",
                }
            ),
            hide_index=True,
            width="stretch",
        )
        if ENDPOINT_SOURCE is not None:
            endpoint_for_chart = ENDPOINT_SOURCE["data"].set_index("Cohort")
            test_split = endpoint_for_chart.loc["Testing"]
            chart_data = display_performance.rename(
                columns={
                    "95% CI lower": "CI lower",
                    "95% CI upper": "CI upper",
                }
            ).assign(
                **{
                    "Test patients": int(test_split["Patients"]),
                    "Test events": int(test_split["Events"]),
                }
            )
            st.plotly_chart(build_performance_chart(chart_data), width="stretch")

    st.subheader("Paired bootstrap differences (ΔC = A − B)")
    if PAIRED_SOURCE is None:
        show_missing_source(
            "results/locked_runA/Table_Paired_Comparisons.csv",
            "The paired-comparison export is unavailable.",
        )
    else:
        paired = PAIRED_SOURCE["data"].copy()
        st.caption(source_caption(PAIRED_SOURCE))
        st.dataframe(
            paired.style.format(
                {
                    "Delta_C_index": "{:+.4f}",
                    "CI_lower": "{:+.4f}",
                    "CI_upper": "{:+.4f}",
                }
            ),
            hide_index=True,
            width="stretch",
        )
        if len(paired) != 6:
            st.warning(
                f"The available paired table contains {len(paired)} of 6 "
                "requested contrasts. Missing source: "
                "`results/locked_runA/Table_Paired_Comparisons.csv` with all "
                "six rows. No missing comparisons are generated."
            )
        elif (paired["CI_lower"] < 0).all() and (paired["CI_upper"] > 0).all():
            st.info("All six paired 95% confidence intervals span zero.")

elif page == "Calibration Analysis":
    st.header("Calibration Analysis")
    if CALIBRATION_SOURCE is None:
        show_missing_source(
            "results/locked_runA/05_calibration.csv",
            "A 12-row 60-month, three-tertile-per-model export is required.",
        )
    else:
        bins = CALIBRATION_SOURCE["data"].copy()
        bins["Model"] = normalize_models(bins)
        if (
            len(bins) != 12
            or set(bins.groupby("Model").size().items())
            != {(model, 3) for model in MODEL_ORDER}
            or not bins["Patients"].between(68, 69).all()
        ):
            stop_with_error(
                "Run A 05_calibration.csv must contain three 68–69 participant "
                "tertiles for each of four models."
            )
        st.caption(source_caption(CALIBRATION_SOURCE))
        st.subheader("60-month three-tertile calibration")
        st.dataframe(
            bins[
                [
                    "Model",
                    "Bin",
                    "Patients",
                    "Events",
                    "Mean_predicted_RFS",
                    "Observed_KM_RFS",
                ]
            ].style.format(
                {
                    "Mean_predicted_RFS": "{:.4f}",
                    "Observed_KM_RFS": "{:.4f}",
                }
            ),
            hide_index=True,
            width="stretch",
        )
        curves = []
        for model in MODEL_ORDER:
            curve = bins.loc[bins["Model"].eq(model)].rename(
                columns={
                    "Mean_predicted_RFS": "predicted",
                    "Observed_KM_RFS": "observed_km",
                    "Patients": "n",
                }
            )
            curves.append((model, curve))
        st.plotly_chart(build_calibration_chart(curves), width="stretch")

    if CALIBRATION_SUMMARY is not None:
        st.subheader("Calibration error and uncertainty")
        st.caption(source_caption(PERFORMANCE_SOURCE))
        st.dataframe(
            CALIBRATION_SUMMARY[
                [
                    "Model",
                    "Mean_predicted_RFS",
                    "Observed_KM_RFS",
                    "Calibration_error",
                    "CI_lower",
                    "CI_upper",
                ]
            ].style.format(
                {
                    "Mean_predicted_RFS": "{:.4f}",
                    "Observed_KM_RFS": "{:.4f}",
                    "Calibration_error": "{:+.4f}",
                    "CI_lower": "{:+.4f}",
                    "CI_upper": "{:+.4f}",
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(source_caption(UNCERTAINTY_SOURCE))
    else:
        show_missing_source(
            "results/locked_runA/06_calibration_uncertainty.csv",
            "Calibration uncertainty is unavailable without both performance "
            "and uncertainty exports.",
        )

    if BRIER_SOURCE is None:
        show_missing_source(
            "results/locked_runA/01_RunA_60m_IPCW_Brier_verified.csv",
            "IPCW Brier scores, BSS versus the null score, and recalibration "
            "slopes are not displayed until their verified source is available.",
        )
    else:
        brier = BRIER_SOURCE["data"].copy()
        brier["Model"] = normalize_models(brier)
        if len(brier) != len(MODEL_ORDER) or not brier["Model"].is_unique:
            stop_with_error(
                "The locked 60-month IPCW Brier export must contain one row per model."
            )
        st.subheader("IPCW Brier, BSS, and recalibration slopes")
        st.caption(source_caption(BRIER_SOURCE))
        brier_display = brier.rename(
            columns={
                "Horizon_mo": "Horizon (months)",
                "IPCW_Brier_60m": "IPCW Brier (60 months)",
                "Null_KM_Brier_60m": "Null KM Brier",
                "Brier_Skill_Score": "BSS vs null",
                "G_left_60m": "G(60-)",
                "Mean_pred_60m": "Mean predicted RFS",
                "Obs_KM_60m": "Observed KM RFS",
                "Mean_err_pred_minus_obs": "Prediction error",
            }
        )
        number_formats = {
            column: "{:.4f}"
            for column in [
                "IPCW Brier (60 months)",
                "Null KM Brier",
                "BSS vs null",
                "G(60-)",
                "Mean predicted RFS",
                "Observed KM RFS",
                "Prediction error",
            ]
            if column in brier_display.columns
        }
        st.dataframe(
            brier_display.style.format(number_formats),
            hide_index=True,
            width="stretch",
        )
        if "G(60-)" in brier_display:
            st.caption(
                f"Source estimate G(60−) = {brier_display['G(60-)'].iloc[0]:.4f}; "
                f"null KM Brier = {brier_display['Null KM Brier'].iloc[0]:.4f}."
            )
        normalized_columns = {
            "".join(character for character in column.lower() if character.isalnum()): column
            for column in brier.columns
        }
        lower_column = normalized_columns.get(
            "slopecilower", normalized_columns.get("recalibrationslopecilower")
        )
        upper_column = normalized_columns.get(
            "slopeciupper", normalized_columns.get("recalibrationslopeciupper")
        )
        model_column = normalized_columns.get("model")
        if lower_column and upper_column and model_column:
            multiomics_rows = brier.loc[
                brier[model_column].astype(str).isin(["Multi_Omics", "Multi-Omics"])
            ]
            if len(multiomics_rows) == 1:
                lower = float(multiomics_rows.iloc[0][lower_column])
                upper = float(multiomics_rows.iloc[0][upper_column])
                if upper < 1.0 or lower > 1.0:
                    st.info(
                        f"The Multi-omics slope CI ({lower:.4f} to {upper:.4f}) "
                        "does not include 1.0."
                    )
        else:
            uncertainty_path = (
                UNCERTAINTY_SOURCE["path"].relative_to(ROOT).as_posix()
                if UNCERTAINTY_SOURCE is not None
                else "results/locked_runA/06_calibration_uncertainty.csv"
            )
            st.warning(
                f"`{BRIER_SOURCE['path'].relative_to(ROOT).as_posix()}` and "
                f"`{uncertainty_path}` "
                "contain no recalibration-slope estimate or slope confidence "
                "interval. No slope values or CI interpretation are inferred."
            )

elif page == "Missing-Modality Analysis":
    st.header("Missing-Modality Analysis")
    verified_masking_available = (
        VERIFIED_MASKING_SOURCE is not None
        and VERIFIED_MASKING_SOURCE["manifest_verified"]
        and MASKING_VERIFICATION_META_SOURCE is not None
        and MASKING_VERIFICATION_META_SOURCE["manifest_verified"]
        and MASKING_VERIFICATION_META_SOURCE["data"].get("status")
        == "VERIFIED_RUN_A"
    )
    if verified_masking_available:
        masking = VERIFIED_MASKING_SOURCE["data"].copy()
        expected_scenarios = {
            "All modalities",
            "RNA missing",
            "CNA missing",
            "Both omics missing",
        }
        if (
            len(masking) != 4
            or not masking["Scenario"].is_unique
            or set(masking["Scenario"]) != expected_scenarios
        ):
            stop_with_error(
                "The verified Run A missing-modality export must contain the "
                "four expected scenarios exactly once."
            )
        for column in ["C_index", "Delta_C_index", "CI_lower", "CI_upper"]:
            masking[column] = pd.to_numeric(masking[column], errors="coerce")
        reference = masking.loc[masking["Scenario"].eq("All modalities")]
        paired = masking.loc[~masking["Scenario"].eq("All modalities")]
        if (
            masking[["C_index", "Delta_C_index"]].isna().any().any()
            or not reference["Delta_C_index"].eq(0.0).all()
            or not reference["Status"].eq("Reference").all()
            or paired[["C_index", "Delta_C_index", "CI_lower", "CI_upper"]]
            .isna()
            .any()
            .any()
            or not paired["Status"].eq("Paired CI spans zero").all()
            or not (
                paired["CI_lower"].lt(0) & paired["CI_upper"].gt(0)
            ).all()
        ):
            stop_with_error(
                "The verified missing-modality export has invalid reference "
                "or paired confidence-interval values."
            )
        display_rows = []
        for row in masking.to_dict("records"):
            is_reference = row["Scenario"] == "All modalities"
            display_rows.append(
                {
                    "Scenario": row["Scenario"],
                    "C-index": f"{row['C_index']:.6f}",
                    "Δ C-index": (
                        "0.000000"
                        if is_reference
                        else f"{row['Delta_C_index']:+.6f}"
                    ),
                    "95% CI": (
                        "Reference"
                        if is_reference
                        else f"{row['CI_lower']:.6f} to {row['CI_upper']:.6f}"
                    ),
                    "Interpretation": (
                        "Reference" if is_reference else "Paired CI spans zero"
                    ),
                }
            )
        st.dataframe(pd.DataFrame(display_rows), hide_index=True, width="stretch")

        verification = MASKING_VERIFICATION_META_SOURCE["data"]
        bootstrap = verification.get("bootstrap")
        parity = verification.get("prediction_output_parity")
        if not isinstance(bootstrap, dict) or not isinstance(parity, dict):
            stop_with_error(
                "The verified masking metadata must include bootstrap and "
                "prediction-output parity details."
            )
        try:
            replicates = int(bootstrap["replicates"])
            seed = int(bootstrap["seed"])
            parity_difference = float(parity["max_abs_difference"])
        except (KeyError, TypeError, ValueError) as error:
            stop_with_error(f"The verified masking metadata is incomplete: {error}")
        if (
            replicates != 2000
            or seed != 42
            or parity.get("status") != "PASS"
        ):
            stop_with_error(
                "The verified masking metadata does not match the locked "
                "bootstrap or prediction-parity settings."
            )
        st.info(
            "Exploratory same-model inference-time masking; "
            f"B = {replicates:,}, seed = {seed}. Prediction-output parity "
            f"versus `05_test_predictions.csv`: max |Δ| = "
            f"{parity_difference:.3e}. All three paired 95% CIs span zero; "
            "no statistically significant difference from full modalities. "
            "Research use only; not clinically validated."
        )
        st.caption(source_caption(VERIFIED_MASKING_SOURCE))
        st.caption(source_caption(MASKING_VERIFICATION_META_SOURCE))
    else:
        with st.container(border=True):
            st.subheader("Provisional — provenance unverified")
            st.warning(
                "`results/locked_runA/missing_modality_results_RunA_verified.csv` "
                "is unavailable. No verified Run A C-index values are displayed."
            )
            if PROVISIONAL_MASKING_SOURCE is None:
                show_missing_source(
                    "results/locked_runA/missing_modality_results_PROVISIONAL.csv",
                    "No Run A C-index values are available.",
                )
            else:
                provisional = PROVISIONAL_MASKING_SOURCE["data"].copy()
                if (
                    not provisional["status"].eq("PROVISIONAL_UNVERIFIED").all()
                    or provisional["runA_cindex"].notna().any()
                ):
                    stop_with_error(
                        "The provisional masking CSV must have "
                        "PROVISIONAL_UNVERIFIED status and empty Run A C-index values."
                    )
                provisional_display = provisional[
                    ["scenario", "runA_cindex", "status"]
                ].rename(
                    columns={
                        "scenario": "Scenario",
                        "runA_cindex": "Run A C-index (unavailable)",
                        "status": "Status",
                    }
                )
                provisional_display["Run A C-index (unavailable)"] = "Unavailable"
                provisional_display["Status"] = (
                    "Provisional — provenance unverified"
                )
                st.dataframe(
                    provisional_display,
                    hide_index=True,
                    width="stretch",
                )
                st.caption(source_caption(PROVISIONAL_MASKING_SOURCE))

    with st.expander("Audit & Quarantined Branches", expanded=False):
        verification = (
            MASKING_VERIFICATION_META_SOURCE["data"]
            if MASKING_VERIFICATION_META_SOURCE is not None
            else None
        )
        provenance = (
            MASKING_PROVENANCE_SOURCE["data"]
            if MASKING_PROVENANCE_SOURCE is not None
            else None
        )
        audit = verification if verification is not None else provenance
        if audit is None:
            show_missing_source(
                "results/locked_runA/missing_modality_verification_meta.json",
                "The masking provenance and parity audit is unavailable.",
            )
        else:
            parity = audit.get("prediction_output_parity")
            if isinstance(parity, dict):
                st.markdown("**Prediction-output parity**")
                st.write(
                    f"Compared with `{parity.get('compared_against', 'locked prediction export')}`; "
                    f"maximum absolute difference: "
                    f"{float(parity.get('max_abs_difference', 0.0)):.3e}."
                )
                st.caption(
                    "Prediction-output parity does not establish patient-to-feature "
                    "row identity in X_test.csv."
                )

            alignment = audit.get(
                "x_test_feature_alignment", audit.get("patient_alignment")
            )
            if isinstance(alignment, dict):
                st.markdown("**X_test.csv feature/patient alignment: unresolved**")
                st.write(alignment.get("finding", "Alignment evidence is incomplete."))
                st.caption(
                    "Patient identity is not inferred from row position."
                )
            else:
                show_missing_source(
                    "X_test.csv parity and patient-linked split evidence",
                    "Feature/patient alignment remains unresolved.",
                )

            source_details = audit.get("source")
            if (
                isinstance(source_details, dict)
                and source_details.get("drive_export_mounted_locally") is False
            ):
                st.caption(
                    "The named Drive export was not mounted locally; the aggregate "
                    "file was materialized from the exact values supplied in the "
                    "update request."
                )

            notes = audit.get("quarantined_conflicting_branches", [])
            if not isinstance(notes, list) or any(
                not isinstance(note, dict)
                or note.get("status") != "QUARANTINED_NON_RUN_A"
                for note in notes
            ):
                stop_with_error(
                    "Conflicting missing-modality values must be quarantined "
                    "as non-Run-A."
                )
            st.markdown("**Legacy branch comparisons — not Run A**")
            if notes:
                legacy_rows = []
                for note in notes:
                    try:
                        c_index = float(note["c_index"])
                    except (KeyError, TypeError, ValueError) as error:
                        stop_with_error(
                            f"A quarantined branch value is invalid: {error}"
                        )
                    legacy_rows.append(
                        {
                            "Branch": note["label"],
                            "Reported C-index": f"{c_index:.6f}",
                            "Qualification": (
                                "Legacy, unverified; not pooled or reported as Run A"
                            ),
                        }
                    )
                st.dataframe(
                    pd.DataFrame(legacy_rows), hide_index=True, width="stretch"
                )
            source = (
                MASKING_VERIFICATION_META_SOURCE
                if MASKING_VERIFICATION_META_SOURCE is not None
                else MASKING_PROVENANCE_SOURCE
            )
            if source is not None:
                st.caption(source_caption(source))

elif page == "Survival Analysis":
    st.header("Survival Analysis")
    if KM_SUMMARY_SOURCE is None:
        show_missing_source(
            "results/locked_runA/KM_Analysis_Summary.json",
            "A Run A Kaplan–Meier summary is unavailable.",
        )
    else:
        summary = KM_SUMMARY_SOURCE["data"]
        st.caption(
            f"Source: `{KM_SUMMARY_SOURCE['path'].relative_to(ROOT).as_posix()}`"
        )
        if "KM_survival_at_60_months" in summary:
            st.metric(
                "60-month event-free estimate",
                f"{float(summary['KM_survival_at_60_months']) * 100:.2f}%",
            )
        st.json(summary)

    if RISK_SOURCE is None:
        show_missing_source(
            "results/locked_runA/KM_Number_At_Risk.csv",
            "The Run A numbers-at-risk export is unavailable.",
        )
    else:
        risk = RISK_SOURCE["data"].copy()
        st.subheader("Numbers at risk")
        st.caption(source_caption(RISK_SOURCE))
        st.dataframe(risk, hide_index=True, width="stretch")
        st.plotly_chart(build_at_risk_chart(risk), width="stretch")

    if AJ_SOURCE is None:
        show_missing_source(
            "results/locked_runA/02_competing_risk_AJ_CIF_vs_KM.csv",
            "Aalen–Johansen competing-risk estimates are not displayed without "
            "their source table.",
        )
    else:
        st.subheader("Aalen–Johansen competing-risk sensitivity")
        st.caption(source_caption(AJ_SOURCE))
        cif_60 = AJ_SOURCE["data"].loc[
            pd.to_numeric(
                AJ_SOURCE["data"]["Months_post_landmark"], errors="coerce"
            ).eq(60)
        ]
        if len(cif_60) != 1:
            stop_with_error(
                "The Run A competing-risk export must contain one 60-month row."
            )
        cif_row = cif_60.iloc[0]
        cif_display = pd.DataFrame(
            [
                {
                    "Estimate": "Naive 1 − KM recurrence",
                    "Percent": float(cif_row["Naive_1_minus_KM_Rec"]) * 100,
                    "95% CI": (
                        f"{float(cif_row['Naive_CI_lo']) * 100:.2f}–"
                        f"{float(cif_row['Naive_CI_hi']) * 100:.2f}%"
                    ),
                },
                {
                    "Estimate": "Aalen–Johansen recurrence CIF",
                    "Percent": float(cif_row["AJ_CIF_Recurrence"]) * 100,
                    "95% CI": (
                        f"{float(cif_row['CIF_Rec_CI_lo']) * 100:.2f}–"
                        f"{float(cif_row['CIF_Rec_CI_hi']) * 100:.2f}%"
                    ),
                },
                {
                    "Estimate": "Aalen–Johansen death without recurrence CIF",
                    "Percent": float(cif_row["AJ_CIF_Death_NoRec"]) * 100,
                    "95% CI": (
                        f"{float(cif_row['CIF_Death_CI_lo']) * 100:.2f}–"
                        f"{float(cif_row['CIF_Death_CI_hi']) * 100:.2f}%"
                    ),
                },
                {
                    "Estimate": "Naive KM overestimation gap",
                    "Percent": float(cif_row["KM_Overestimate_Abs"]) * 100,
                    "95% CI": (
                        f"{float(cif_row['Overest_CI_lo']) * 100:.2f}–"
                        f"{float(cif_row['Overest_CI_hi']) * 100:.2f} pp"
                    ),
                },
            ]
        )
        cif_display["Percent"] = [
            f"{row['Percent']:.2f} pp"
            if row["Estimate"] == "Naive KM overestimation gap"
            else f"{row['Percent']:.2f}%"
            for _, row in cif_display.iterrows()
        ]
        st.dataframe(cif_display, hide_index=True, width="stretch")

elif page == "Explainability":
    st.header("Explainability")
    st.caption(
        "Fitted L2 Cox associations; these are not SHAP attributions or causal effects."
    )
    selected_model = st.selectbox("Select model", MODEL_ORDER)
    loaded = load_coefficients(selected_model)
    if loaded is None:
        show_missing_source(
            f"results/locked_runA/{COEFFICIENT_FILES[selected_model]}",
            "No matching Run A coefficient export or verified alias is available.",
        )
    else:
        source, coefficients = loaded
        st.caption(source_caption(source))
        display_coefficients = coefficients.sort_values(
            "Absolute_Coefficient", ascending=False
        ).head(15)
        st.plotly_chart(
            build_coefficient_chart(display_coefficients, selected_model),
            width="stretch",
        )
        st.dataframe(display_coefficients, hide_index=True, width="stretch")
        st.caption(
            f"Showing the 15 largest absolute coefficients from a "
            f"{get_feature_count(selected_model)}-feature fitted model."
        )
