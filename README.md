# Breast Cancer Landmark RFS Research Dashboard

Streamlit dashboard synchronized to the finalized *Cancer Medicine* manuscript
metrics. **Phase 2 is the primary internal validation**; Run A is quarantined as
a supplementary legacy audit. The dashboard presents supplied aggregate
results; it does not train models or reproduce the analysis.

## Primary analysis: Phase 2

Phase 2 uses 5-fold outer / 3-fold inner nested cross-validation, training-fold
two-component RNA/CNA PCA, and 200-resample Harrell bootstrap optimism
correction on the development cohort (n = 817, 121 events). The primary
structured data source is
[`results/phase2_primary_metrics.json`](results/phase2_primary_metrics.json).
Overview and Model Comparison use these metrics as the primary evidence.

The full landmark cohort has N = 1,022 and 151 recurrence events. Competing
death without recorded recurrence is censored for the operational
cause-specific RFS Cox/KM estimand (102 competing deaths). The 60-month
Aalen–Johansen recurrence and death CIFs are also shown separately from naive
1 − KM.

Penalizer sensitivity is identified as 0.01–10.0. Detailed grid-level
performance values were not supplied for synchronization and are therefore not
invented. Phase 2 outer OOF C, the legacy 5-fold CV grid, and the Run A split
are not directly comparable because their resampling, tuning, cohort, and
evaluation procedures differ.

## Quarantined Legacy Audit (Supplementary Only)

Run A is not primary validation. It used a fixed penalizer of 0.1,
`l1_ratio = 0.0`, and `05_test_predictions.csv` on n = 205 (30 events). Run A
performance, calibration, same-model missing-modality masking, and 15-feature
clinical Cox coefficients are labeled as audit-only in the app.

Primary calibration slopes at penalizer 5.0–10.0 were omitted due to numerical
instability (slope values 12.9–25.6 with a `ConvergenceWarning`). The Run A
60-month IPCW Brier/BSS and three-tertile table are retained only inside the
quarantined calibration audit. Run A masking is inference-time masking of the
same fitted model, not retraining or Phase 2. No SHAP values are computed or
inferred.

## Persistent research limitations

- **Research use only; not clinically validated. No external validation cohort
  is available.**
- `data_clinical_sample.txt` is absent; baseline assay timing is unverified.
- The 20-gene panel selection provenance is unconfirmed. The template has zero
  pending rows; this does not establish a pre-specified panel identity.
- The primary endpoint is operational cause-specific RFS, not a claim of
  verified distant recurrence. Competing deaths without recorded recurrence
  are censored in the primary Cox/KM analysis.
- No clinical decisions or recommendations should be based on this dashboard.

## Synchronization and reproducibility status

Phase 2 manuscript values have been synchronized to
`results/phase2_primary_metrics.json` from the exact values provided for this
dashboard update. This is a content synchronization, not a re-run of model
training, cross-validation, bootstrap estimation, or external validation.
Run A exports remain for supplementary audit only.

The sklearn environment changed from **1.9.1 to 1.6.1**; results/artifacts were
not re-verified under the changed version. This caveat is not a claim that the
analysis was reproduced in either environment.

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Syntax check:

```bash
python -m py_compile app.py dashboard_visualizations.py scripts/verify_locked_runA.py
```

## Streamlit Community Cloud

Use repository `ujjwal540/breast-cancer-landmark-survival-dashboard`, branch
`main`, and main file `app.py`. The app reads the bundled JSON and optional
supplementary CSVs at runtime; it does not require model artifact loading to
start.
