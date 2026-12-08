# Start here: CarePath Analytics

## What is included

- The complete Streamlit application and its `src` modules.
- `requirements.txt` and `run_app.bat` for local Windows use.
- `example_data/india_calibrated_hospital_training.csv`, a synthetic, fictional example dataset. It is not real hospital or patient data and is for learning/demo use only.

The application is an educational prototype, not a clinical decision tool. Do not upload identifiable patient data.

## Put this project on GitHub

1. Extract this ZIP. Open the extracted `CarePath_Analytics_Complete_Project` folder.
2. In GitHub Desktop, choose **File > Add local repository** if this folder is already a Git repository. If it is not, create a new repository using this folder, then publish it to your GitHub account. Alternatively, replace the contents of a freshly cloned repository with these files.
3. Confirm the repository root contains `app.py`, `requirements.txt`, `README.md`, and the `src` folder. In particular, `src/data.py` defines `prepare_frame()` with the column-mapping arguments used by `app.py`.
4. Commit the files and push/publish the `main` branch.

Do not delete your old repository or Streamlit app until the new repository is published and the deployment works.

## Deploy on Streamlit Community Cloud

1. In Streamlit Community Cloud, create an app and select the GitHub repository you just published.
2. Select branch `main` and set the main file path to `app.py` (repository root).
3. Deploy. Wait for the app status to show that it is running, then open the app URL.
4. Upload the example CSV. Map `patient_id`, `encounter_id`, `readmitted_within_30d`, and `los_days`; choose `1` as the positive readmission value, then click **Apply mapping**.

The app fits models to the uploaded cohort. Predictions for new encounters require a separate CSV with fields available at prediction time and matching the trained model's selected features. Readmission is a 30-day probability; this project does not predict an exact future readmission date.
