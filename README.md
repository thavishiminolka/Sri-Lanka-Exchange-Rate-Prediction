# Sri Lanka Exchange Rate Prediction

A Streamlit dashboard backed by Extra Trees and Linear Regression models, using historical indicative rates sourced from the Central Bank of Sri Lanka via Frankfurter.

## Run locally

Install Python 3.12 and run from the repository root:

```bash
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

## Deploy on Streamlit Community Cloud

1. Upload the files and directories to GitHub, preserving the structure. If the existing GitHub repository already contains the original frontend, add or replace only `streamlit_app.py` and `requirements.txt`.
2. Sign into https://share.streamlit.io/ and create an app.
3. Enter the GitHub repository, branch (usually main), and main file path `streamlit_app.py`.
4. Under Advanced settings select Python 3.12, then deploy. No secrets are required.

The existing `app.py` supplies the pickle-based inference function. The two files in `artifacts/` are the original Colab outputs. The dataset and notebooks are retained for reproduction. The Plot and evaluation data are read from results.json.

The app is a historical one-step forecasting experiment and does not provide live bank quotes.
