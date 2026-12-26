# Breast Cancer Landmark RFS Research Dashboard

Research visualization dashboard for the METABRIC 60-month landmark study comparing clinical, RNA, CNA, and multi-omics models.

## Dashboard

The Streamlit application is `app.py`. It presents the verified manuscript results supplied for the dashboard synchronization and loads existing cohort, survival, and coefficient outputs from the repository. It does not train models, regenerate data, or recalculate research metrics.
The app uses a light Streamlit theme and a coordinated, color-blind-friendly palette for its result charts.

Live dashboard: https://breast-cancer-landmark-survival-dashboard-hwfhyw8nem9hhbnxzwvi.streamlit.app/

## Features

- Research overview, landmark cohort, and study architecture
- Test C-index comparison with 95% confidence intervals and cross-validation summary
- 48-month calibration summary and source-backed calibration curves when available
- Four verified missing-modality scenarios with the paired-difference interpretation
- Existing Kaplan-Meier survival outputs
- Model-specific Cox coefficient tables and plots
- A consistent color-blind-friendly visual style across result charts
- Publication figure exports (600-DPI PNG, vector PDF, and SVG)
- Research visualization gallery that excludes conflicting legacy plots

The primary model comparison, cross-validation, calibration summary, test cohort, and missing-modality results are loaded from the synchronized CSV files in `results/`. These files contain the verified manuscript values supplied for this synchronization. In particular, Clinical + CNA is the highest-performing model by test C-index; Multi-Omics is not. Historical CSVs in `results/` and `tables/` are preserved but are not interchangeable with those final values and are not displayed as the primary comparison. The separate `performance.csv` values are not the final held-out test C-index comparison.

## Result-file availability and provenance

The repository now includes `Table_1_model_performance.csv`, `03_recomputed_performance.csv`, `calibration_results.csv`, `missing_modality_results.csv`, and the four five-point calibration files (`M1_Clinical_calibration.csv`, `M2_Clinical_RNA_calibration.csv`, `M3_Clinical_CNA_calibration.csv`, and `M4_Multimodal_calibration.csv`). The calibration summary and curves are loaded from these CSVs; the application validates the lowercase calibration columns and checks consistency between the summary and performance tables. These synchronized CSV rows were copied from the verified results supplied for this update; no metrics were recalculated and no model was retrained.

The legacy C-index, missing-modality, and 36-month calibration figures are intentionally excluded from the current result views because they conflict with, or do not represent, the verified manuscript outputs. Existing survival and coefficient outputs are shown only in their respective sections.

## Publication figures

Dashboard charts retain interactive Plotly behavior. The figure gallery provides
companion static exports generated from the same verified CSV sources:

- PNG at 600 DPI
- Vector PDF and SVG
- Single-column figures use a 3.5-inch width; comparison figures use a
  7.2-inch, double-column width.
- Calibration uses the five observed points in each model CSV, arranged as a
  2x2 panel. The focused axes show the observed range; no calibration values or
  uncertainty intervals are inferred.

Regenerate these exports after updating the synchronized source tables:

```bash
python scripts/export_publication_figures.py
```

The script writes the current CSV-driven figures to `publication_figures/`.
The existing Kaplan-Meier PNG and research-architecture SVG remain source
assets and are not recreated because their original plotting code/data are not
available. Legacy static plots are preserved in the repository but excluded
from the current dashboard gallery when their values conflict with verified
results.

## Repository structure

```text
.
├── app.py
├── dashboard_visualizations.py
├── requirements.txt
├── README.md
├── figures/
├── publication_figures/  # Reproducible 600-DPI PNG and vector exports
├── research_architecture/
├── models/
│   ├── manifest.json
│   └── *_frozen.joblib
├── results/       # Synchronized manuscript tables and existing research outputs
├── scripts/
│   └── export_publication_figures.py
├── tables/        # Existing supplementary and legacy result tables
├── KM_Analysis_Summary.json
├── KM_Number_At_Risk.csv
└── Table_Final_Model_Performance.csv
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy and update with Streamlit Community Cloud

The GitHub repository is the source of the deployed Streamlit application.

1. Open https://share.streamlit.io/ and sign in with GitHub.
2. Connect your GitHub account if it is not already connected.
3. Create/select the app using:
   - Repository: `ujjwal540/breast-cancer-landmark-survival-dashboard`
   - Branch: `main`
   - Main file path: `app.py`
4. Deploy the app once.

**After the app is connected:** when a commit is pushed to the configured GitHub branch, Streamlit Community Cloud detects the repository update and updates the deployed app. You do not need to upload the same code separately to Streamlit.

To verify an update:
- Open the app in Streamlit Community Cloud.
- Check the deployment status and logs.
- Refresh the public app URL after the new version has finished deploying.

If you need to force a fresh start after the GitHub update, use the app menu in your Streamlit Community Cloud workspace and select **Reboot**. A reboot is not normally required for ordinary GitHub code updates.

Official documentation:
- https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app
- https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/reboot-your-app

## Research use only

This dashboard is a research visualization prototype. It is **not clinically validated** and must not be used for diagnosis, patient-level treatment decisions, or clinical decision support.

## Endpoint

The study uses a composite recurrence-free survival endpoint. The precise endpoint definition and event/censoring rules must follow the source dataset documentation and the study's audited endpoint specification.

## Interpretation and limitations

- Model coefficients describe fitted associations, not causal effects.
- Evaluation is based on the available METABRIC cohort.
- External validation is not established by this dashboard.
- Calibration and subgroup estimates may be uncertain.
- Predictor timing and preprocessing provenance should be interpreted in light of the final research audit.
- This repository is not a clinical decision-support system.
