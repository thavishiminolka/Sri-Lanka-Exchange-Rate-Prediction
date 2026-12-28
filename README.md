# Sri Lankan Foreign Currency Exchange Rate Prediction

A supervised regression assignment using a self-collected CBSL-sourced historical dataset, Extra Trees Regression (new algorithm), Linear Regression (taught baseline) and a persistence benchmark.

## Submission files
- `sri_lanka_exchange_rates_ml.csv` — 19,040 observations, 8 currencies, 2016–2025.
- `01_Data_Collection.ipynb` — reproduce collection; downloads one CSV.
- `02_Preprocessing_Training_Evaluation.ipynb` — clean, engineer, split chronologically, train, evaluate, explain and download model/results.
- The other repository files implement the pickle-backed frontend and deployment.
- Submit the GitHub repository URL and the deployed Render web-service URL. No separate report.

## Reproduce in Google Colab
Run Notebook 01 and download the CSV. Run Notebook 02, upload that CSV, and retain notebook outputs. The first setup cell pins the libraries used for the submitted model. If Colab prompts for a runtime restart, restart and continue from the upload cell. The last cell downloads a ZIP containing artifacts/exchange_rate_model.pkl and artifacts/results.json. This package already includes both exact files from your uploaded trained_model_and_results.zip, so no retraining or manual replacement is necessary for this run. If retraining, replace both generated files together so frontend and model remain consistent.

## Run locally (Python 3.12)
This dashboard uses the exact trained pickle and results JSON from your Colab run. Keep the artifacts folder intact. If submission requires executed notebooks, replace the two notebook files with your executed copies.
```bash
python -m pip install -r requirements.txt
python app.py
```
Open http://localhost:8000. Verify the prediction form loads and produces a result. The app loads the trusted bundled pickle, does not accept uploaded pickle files, and calls both fitted models on submitted features.

## Deploy to Render via GitHub
1. Create a GitHub repository and upload the extracted files/folders (not the outer ZIP); preserve artifacts/ and web/ folder structure.
2. Go to https://dashboard.render.com, choose New > Web Service and connect GitHub.
3. Select the repository and branch main. Select Docker for Language/runtime.
4. Leave Root Directory blank, Dockerfile Path ./Dockerfile, Docker Command blank. Choose Free if available. Deploy.
5. Open the actual onrender.com URL displayed by Render. Check /api/status returns pickle_loaded: true; open the dashboard and try a forecast. Render uses the Dockerfile to install pinned dependencies and start the Python server. Free instances can sleep after inactivity.

The Python HTTP server is a small educational demo rather than a hardened production financial service. No live financial data or user accounts are collected, and no credentials are needed.

## Project summary
- Why? Exchange rate variations affect the rupee cost of imports and international payments.
- Data source: CBSL via Frankfurter provider API; rate inversion gives LKR per one foreign unit.
- Preprocessing: date/numeric validation, duplicate checks, lag/rolling features, relative changes, currency one-hot encoding and a chronological 70/15/15 split.
- Extra Trees averages randomized trees to capture possible nonlinear relations. Linear Regression is the baseline; no-change is an additional benchmark.
- Target: next observed reporting-day return; rate = current rate × (1 + predicted return / 100).
- Test MAE: Extra Trees 0.642450 LKR, Linear Regression 0.648707 LKR, persistence 0.642019 LKR. Extra Trees slightly improves over the taught baseline, but persistence is almost equally good, and slightly better by MAE.
- Evaluation: MAE, MSE, RMSE, median AE, MAPE, sMAPE, R², MASE, bias, return MAE/RMSE and per-currency metrics. XAI uses permutation importance and per-input sensitivity.
- Sources: https://frankfurter.dev/providers/cbsl/ ; https://www.cbsl.gov.lk/cbsl_custom/exrates/exrates.php . Confirm data redistribution terms; historical reference rates, not live quotes or financial advice.
