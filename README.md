# Econometrics Diagnostics Dashboard

Streamlit app for running OLS diagnostics and visualizations on a fixed CSV dataset.

## Run locally
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## Data
The app expects the CSV file `final_cleaned_refined_survey_data.csv` in the project root.

## Deploy on Streamlit Cloud
1. Push this repo to GitHub (include the CSV file).
2. In Streamlit Cloud, create a new app from the repo.
3. Set the main file to `app.py` and deploy.
