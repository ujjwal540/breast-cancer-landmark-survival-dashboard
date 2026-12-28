# Breast Cancer Landmark RFS Research Dashboard

Streamlit dashboard for the single locked primary analysis, **Run A**, in the
retrospective `brca_metabric` (cBioPortal) cohort. The app is exploratory and
displays only Run A results; legacy result tables and figures are not used for
primary views.

## Locked Run A

- Prediction source: `phase_C_results/05_test_predictions.csv`
- Expected SHA-256:
  `bddac7af62da37181beec91bd8ef056ff9e641a3158fb587887d3569a07b9805`
- Landmark: 60 months after diagnosis; prediction horizon: 60 months after
  landmark, with administrative censoring at month 120.
- Landmark cohort: 1,022 participants (817 training, 205 held-out test).
- Endpoint: operational cause-specific recurrence-free survival (RFS).
- Frozen model: pure L2 Ridge Cox (`penalizer = 0.1`, `l1_ratio = 0.0`).

The app checks `results/locked_runA/status_LOCKED_RunA.json`,
`audit/status_LOCKED_RunA.json`, or `audit/audit_status.json` when present and
stops unless `prediction_sha256_verified` is `true`. When the prediction CSV is
present, its SHA-256 is checked against the locked value. The locked audit
export is present and records the expected SHA-256. The patient-level
prediction CSV is not bundled in the dashboard repository; the app reports
that it relies on the audit attestation rather than re-hashing that file.
Row-level survival outcome/prediction exports (`results/04_survival_probabilities.csv`
and `tables/04_survival_probabilities.csv`) are excluded from Git, and `.gitignore`
also blocks common test-cohort and endpoint-record filenames.

The app resolves source exports from `results/locked_runA/` first, followed by
the existing `results/` and `tables/` aliases. It uses the
`tables/dashboard_sync_manifest.json` to validate listed aggregate CSVs
(normalizing Windows line endings before hash comparison). CSV and JSON reads
are cached using content hash, modification time, and file size. No fallback
result constants or legacy Run B metric tables are used.

Available aggregate exports include the performance table, endpoint audit,
12 calibration-tertile rows, calibration uncertainty, coefficient tables,
60-month IPCW Brier summary, competing-risk table, and verified Run A
same-model inference-time missing-modality results. Files listed in the
locked bundle manifest are checked by SHA-256. The paired-comparison export
has only three of the six requested contrasts. The following data are still
unavailable; the affected UI sections identify them and do not infer missing
values:

The named Google Drive export was not mounted locally during this update. The
verified aggregate missing-modality table and metadata were materialized from
the exact values supplied in the update request; this is recorded in the
repository synchronization manifest and verification metadata.

- `phase_C_results/05_test_predictions.csv`
- A complete six-row `results/locked_runA/Table_Paired_Comparisons.csv`
- A Run A recalibration-slope export (the available Brier and calibration
  uncertainty files do not contain slope estimates or slope confidence
  intervals)

Run A figures may be added to `figures/locked_runA/` and
`figures/supplementary/`.

## Dashboard sections

1. **Research Overview** — manifest-backed endpoint check, split counts, and
    feature counts from the frozen-model manifest.
2. **Model Comparison** — held-out C-indices and 95% confidence intervals,
    plus paired contrasts when present; incomplete contrast exports are flagged.
3. **Calibration Analysis** — Run A 60-month three-tertile calibration,
    uncertainty, and Brier/BSS exports; missing slope estimates are flagged.
4. **Missing-Modality Analysis** — verified Run A same-model inference-time
    masking results (`B = 2,000`, seed `42`); all three paired 95% confidence
    intervals span zero. The `X_test.csv` feature/patient alignment caveat and
    non-Run-A legacy branch values are contained in a collapsed audit expander.
5. **Survival Analysis** — available KM summary, numbers-at-risk, and
    Aalen–Johansen competing-risk exports.
6. **Explainability** — manifest-backed fitted Cox coefficient exports, with no
    SHAP or causal-effect claims.

## Scientific caveats

- Predictor timing for the 50/50 predictors is **UNVERIFIED** for month 60.
- The endpoint is operational cause-specific RFS, not verified distant
  recurrence. Recurrences after month 120 and competing deaths without a
  recorded recurrence in months 60–120 are censored as specified in the
  analysis.
- This is retrospective and exploratory. No external validation is
  established.
- Coefficients describe fitted associations, not causal effects. They are not
  SHAP attributions, validated biomarkers, or treatment recommendations.
- **Research use only; not clinically validated.** Do not use for diagnosis,
  treatment decisions, or clinical decision support.

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Python syntax can be checked with:

```bash
python -m py_compile app.py dashboard_visualizations.py scripts/verify_locked_runA.py
python scripts/verify_locked_runA.py
```

GitHub Actions runs these checks on pushes to `main` and pull requests.

## Streamlit Community Cloud deployment

1. Sign in at https://share.streamlit.io/ with the GitHub account that can
   access this repository.
2. Create or select the app with repository
   `ujjwal540/breast-cancer-landmark-survival-dashboard`, branch `main`, and
   main file `app.py`.
3. Deploy. Subsequent pushes to the configured branch trigger Community Cloud
   redeployment automatically.
4. Confirm deployment status and logs in Community Cloud, then refresh the app.

Community Cloud documentation:
[Manage your app](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app).
