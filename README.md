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

The app checks `audit/status_LOCKED_RunA.json` when present and stops unless
`prediction_sha256_verified` is `true`. When the prediction CSV is present, its
SHA-256 is checked against the locked value. The current checkout does not
contain either source file, so the app uses the Run A summary constants in
`app.py`; it does not claim the prediction CSV checksum was independently
verified here. CI validates audit and prediction integrity whenever those
files are present.

Run A tertile-level calibration observations and fitted coefficient exports
are not in this checkout. Their sections say so explicitly and do not
substitute legacy CSVs or infer missing values. Run A figures may be added to
`figures/locked_runA/` and `figures/supplementary/`.

## Dashboard sections

1. **Research Overview** — cohort flow, endpoint check, split counts, endpoint
   accounting, and frozen model architecture.
2. **Model Comparison** — held-out C-indices and 95% confidence intervals,
   plus all six paired bootstrap differences.
3. **Calibration Analysis** — 60-month IPCW Brier scores, Brier skill scores,
   calibration errors, recalibration slopes, and an explicit notice that
   three-tertile observations are unavailable.
4. **Missing-Modality Analysis** — same-model inference-time masking results
   with paired confidence intervals.
5. **Survival Analysis** — 60-month Kaplan–Meier estimates, numbers at risk,
   and Aalen–Johansen competing-risk cumulative incidence sensitivity results.
6. **Explainability** — fitted Cox coefficients when Run A exports are
   available; no SHAP or causal-effect claims.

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
