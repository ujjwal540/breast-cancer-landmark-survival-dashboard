# Breast Cancer Landmark RFS Research Dashboard

Research visualization dashboard for the METABRIC five-year landmark study comparing clinical, RNA, CNA, and multi-omics penalized Cox models.

## Dashboard

This repository contains the Streamlit application and its research outputs.

## Features

- Research cohort overview
- Held-out model performance comparison
- Five-year calibration visualization
- Cox coefficient interpretation
- Paired model comparisons
- Research figures and architecture
- Methodology and limitations

## Repository structure

```text
.
├── app.py
├── requirements.txt
├── README.md
├── figures/
├── research_architecture/
├── models/
│   ├── manifest.json
│   └── *_frozen.joblib
├── results/       # CSV files loaded by app.py
├── tables/        # Audited result tables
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
