# Corn Production Analytics Dashboard (Starter)

## Files
- `app.py` — Streamlit dashboard prototype
- `clean_corn_agusan_del_sur_2010_2025.csv` — cleaned PSA dataset
- `requirements.txt` — Python packages

## Run locally
1. Install Python.
2. Open a terminal in this folder.
3. Run: `pip install -r requirements.txt`
4. Run: `streamlit run app.py`

## Deploy using GitHub + Streamlit Community Cloud
1. Create a GitHub repository.
2. Upload all three files to the repository root.
3. In Streamlit Community Cloud, choose **New app**.
4. Select the repository, branch, and `app.py`.
5. Deploy.

## Important
This is a starter prototype. Forecasts and anomaly flags are preliminary statistical outputs and must be checked before being reported as research findings. The interface uses actual CSV records for the historical data; no weather data is included. The app currently uses a seasonal-naive baseline and Holt-Winters candidate, and robust STL residual flags.
