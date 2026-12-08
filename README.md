# CarePath Analytics: Readmission & Length-of-Stay Prototype

A local Streamlit portfolio project using Python, pandas, NumPy, scikit-learn, SQLite/SQL, Matplotlib, and seaborn. It contains two retrospective ML tasks:

1. Estimate probability of readmission within 30 days, scored at discharge.
2. Estimate length of stay in days, scored at admission.

## Important limits

This is an educational prototype, not a clinical tool. It can map columns from different hospital CSV schemas, but each upload trains a separate model on that cohort. Results may not transfer to another hospital, patient group, or future period. Do not upload identifiable patient data or use model results to direct care. On the deployed Streamlit app, uploaded CSVs are processed in the app's hosting environment; upload only data you are authorized to use and that is de-identified.

The overview contains no invented sample predictions. Before data are uploaded it shows setup guidance; before model training, predictions are marked as unavailable.

## Dataset setup

1. Prepare a historical encounter-level CSV with a numeric length-of-stay column in days and a readmission outcome that means readmission within 30 days.
2. Upload it in the sidebar and map the patient ID (recommended), encounter ID, readmission outcome, LOS column, and positive readmission label.
3. Review the cohort overview, then choose readmission features available by discharge, LOS features available at admission, and any numeric-coded fields that represent categories.
4. Train and review the held-out evaluation. To get predictions for new encounters, open **Predict new encounters**, upload an unlabeled CSV, and map its columns to the features used for training.
5. The UCI **Diabetes 130-US Hospitals for Years 1999–2008** dataset is available as an example at <https://archive.ics.uci.edu/dataset/296/diabetes%2B130-us+hospitals+for+years+1999-2008>.

IDs are optional for format compatibility, but without patient ID the app cannot prevent the same person's encounters from appearing in both train and test splits. Confirm feature timestamps and target definitions with the data owner.

## Run on Windows

1. Install Python 3.11 or newer.
2. Double-click `run_app.bat`. It creates `.venv`, installs the listed packages, and starts Streamlit.
3. Upload the dataset CSV in the left sidebar.
4. Open **Model evaluation** and select **Train models**.
5. Review one held-out encounter in **Encounter review**.

## Model design

- Readmission target: the selected positive source label becomes 1; other nonmissing labels become 0.
- LOS target: the selected numeric duration column in days.
- Split: 80/20 GroupShuffleSplit by `patient_nbr` to keep each patient's encounters in one side.
- Readmission baseline: prior-probability dummy model; first ML model: balanced Logistic Regression.
- LOS baseline: training median; first ML model: Random Forest Regressor.
- Readmission metrics: PR-AUC, ROC-AUC, precision, recall, Brier score, confusion matrix.
- LOS metrics: MAE, RMSE, and R².
- Preprocessing is inside scikit-learn Pipelines so imputers and encoders are fitted on training data only.
- The feature picker defaults to familiar UCI features when present and otherwise offers the uploaded dataset's non-ID, non-target columns.

## SQL

The app creates `data/hospital_outcomes.sqlite3` locally. It stores an `encounters` table and a `model_runs` table. The database is ignored by Git and can be removed to clear the local copy.

## Power BI

On **Model evaluation**, download the held-out predictions CSV. On **Data & privacy**, prepare a cohort summary CSV. Import either into Power BI Desktop. Keep readmission probability, predicted LOS, and actual outcome fields visibly distinct.

## Project structure

```text
app.py              Streamlit pages and user interface
src/data.py         CSV loading, validation, and targets
src/modeling.py     preprocessing, patient split, model fitting, metrics
src/database.py     SQLite repository class and SQL persistence
src/project.py      object-oriented project coordinator
src/charts.py       seaborn and Matplotlib charts
```

## Modeling caveats

The readmission model is evaluated at discharge and uses encounter-summary information available by then. The LOS model is intended for admission-time use, so selected features must be known at admission. The dataset may not provide rich feature timestamps; results are a retrospective approximation. The fixed 0.50 classification cutoff is a demonstration setting, not a clinical threshold. Assess subgroup performance and calibration before making claims about utility.
