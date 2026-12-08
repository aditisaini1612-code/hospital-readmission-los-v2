from pathlib import Path
import hashlib
import pandas as pd
import streamlit as st

from src.charts import age_readmission_chart, los_chart, outcome_chart
from src.data import DatasetError, data_summary, prepare_frame
from src.database import HospitalRepository
from src.project import HospitalRiskProject

st.set_page_config(page_title="CarePath Analytics", page_icon="✚", layout="wide")

st.markdown("""
<style>
  .block-container {max-width: 1320px; padding-top: 1.35rem; padding-bottom: 2.5rem;}
  [data-testid="stSidebar"] {background: #172b3b;}
  [data-testid="stSidebar"] * {color: #f1f5f8;}
  .hero-note {padding: .9rem 1rem; border-radius: .65rem; background: var(--secondary-background-color); color: var(--text-color); border-left: 4px solid #35a7a0; margin: .8rem 0 1rem;}
  .small-note {color: var(--text-color); opacity: .72; font-size: .85rem;}
  div[data-testid="stMetric"] {background: var(--secondary-background-color); padding: .85rem 1rem; border-radius: .7rem; border: 1px solid rgba(128,128,128,.18);}
  div[data-testid="stMetricLabel"] {font-size: .88rem;}
  div[data-testid="stMetricValue"] {font-size: 1.55rem;}
  [data-testid="stDataFrame"] {border: 1px solid rgba(128,128,128,.22); border-radius: .65rem; overflow: hidden;}
</style>
""", unsafe_allow_html=True)

project = HospitalRiskProject()
repository = HospitalRepository()

if "encounters" not in st.session_state:
    st.session_state.encounters = None
if "training_result" not in st.session_state:
    st.session_state.training_result = project.load_models()

with st.sidebar:
    st.markdown("## ✚ CarePath Analytics")
    st.caption("Readmission & length-of-stay prototype")
    page = st.radio("Navigate", ["Overview", "Encounter review", "Model evaluation", "Predict new encounters", "Data & privacy"], label_visibility="collapsed")
    st.divider()
    st.markdown("### Load data")
    uploaded = st.file_uploader("Upload a hospital encounter CSV", type=["csv"])
    st.caption("Upload de-identified historical data with a readmission outcome and length of stay.")
    st.caption("The CSV is processed where this app is hosted. Do not upload identifiable patient information.")
    st.link_button("Example: UCI diabetes dataset", "https://archive.ics.uci.edu/dataset/296/diabetes%2B130-us+hospitals+for+years+1999-2008")

if uploaded is not None:
    try:
        signature = hashlib.sha256(uploaded.getvalue()).hexdigest()
        if st.session_state.get("dataset_signature") != signature:
            uploaded.seek(0)
            raw_frame = pd.read_csv(uploaded, low_memory=False)
            raw_frame.columns = [str(column).strip() for column in raw_frame.columns]
            st.session_state.raw_frame = raw_frame
            st.session_state.dataset_signature = signature
            st.session_state.training_result = None
    except DatasetError as exc:
        st.sidebar.error(str(exc))
    except Exception as exc:
        st.sidebar.error(f"Could not read this CSV: {exc}")

raw_frame = st.session_state.get("raw_frame")
if raw_frame is not None:
    columns = list(raw_frame.columns)
    no_column = "(none; one row = one patient)"
    with st.sidebar.form("dataset_mapping"):
        st.markdown("#### Map your dataset")
        patient_default = "patient_nbr" if "patient_nbr" in columns else None
        encounter_default = "encounter_id" if "encounter_id" in columns else None
        readmit_default = next((c for c in ["readmitted", "readmission", "readmitted_within_30_days", "readmission_30d"] if c in columns), columns[0])
        los_default = next((c for c in ["time_in_hospital", "los_days", "length_of_stay", "length_of_stay_days"] if c in columns), columns[0])
        patient_options = [no_column] + columns
        patient_choice = st.selectbox("Patient ID (optional)", patient_options, index=patient_options.index(patient_default) if patient_default else 0)
        encounter_options = [no_column] + columns
        encounter_choice = st.selectbox("Encounter ID (optional)", encounter_options, index=encounter_options.index(encounter_default) if encounter_default else 0)
        readmit_column = st.selectbox("Readmission outcome", columns, index=columns.index(readmit_default))
        los_column = st.selectbox("Length of stay in days", columns, index=columns.index(los_default))
        labels = [str(value) for value in raw_frame[readmit_column].dropna().unique()] or ["(no non-missing values)"]
        positive_default = "<30" if "<30" in labels else next((v for v in labels if v.lower() in {"1", "yes", "true", "readmitted", "readmission"}), labels[-1] if labels else "")
        positive_label = st.selectbox("Which outcome value means readmitted?", labels, index=labels.index(positive_default) if positive_default in labels else 0)
        st.caption("The positive value must mean readmission within 30 days. Keep only fields available at the time each prediction would be made.")
        map_submitted = st.form_submit_button("Apply mapping", type="primary")
    if map_submitted:
        try:
            mapped = prepare_frame(
                raw_frame,
                patient_column=None if patient_choice == no_column else patient_choice,
                encounter_column=None if encounter_choice == no_column else encounter_choice,
                readmission_column=readmit_column,
                los_column=los_column,
                positive_readmission_label=positive_label,
            )
            st.session_state.encounters = mapped
            st.session_state.mapping_signature = st.session_state.dataset_signature
            st.session_state.patient_id_available = patient_choice != no_column
            st.session_state.training_result = None
            repository.replace_encounters(mapped)
            st.sidebar.success(f"Loaded {len(mapped):,} usable encounters.")
        except DatasetError as exc:
            st.sidebar.error(str(exc))

frame = st.session_state.encounters
training = st.session_state.training_result
if st.session_state.get("mapping_signature") != st.session_state.get("dataset_signature"):
    frame = None
if training is not None and training.get("dataset_signature") != st.session_state.get("dataset_signature"):
    training = None
    st.session_state.training_result = None

def show_empty_state():
    st.markdown("## Welcome to CarePath Analytics")
    st.write("Upload a de-identified historical hospital encounter CSV in the sidebar, map its outcome and stay-length columns, and train models on that cohort.")
    st.info("No patient records or predictions are loaded yet. This keeps the screen honest: no sample predictions are presented as real model results.")
    st.markdown("### First run")
    st.markdown("1. Upload your hospital CSV.\n2. Map patient/encounter IDs, the readmission outcome, and LOS in days.\n3. Review the cohort overview.\n4. Choose prediction-time features and train both models.")


if frame is None:
    show_empty_state()
else:
    summary = data_summary(frame)
    if page == "Overview":
        st.title("Hospital outcomes overview")
        st.caption("Retrospective cohort analysis · the uploaded hospital dataset")
        st.markdown("<div class='hero-note'><b>Prototype notice:</b> predictions are educational model outputs, not clinical recommendations. A model trained on one hospital's data may not transfer to another hospital.</div>", unsafe_allow_html=True)
        a, b, c, d = st.columns(4)
        a.metric("Encounters analyzed", f"{summary['encounters']:,}")
        b.metric("Unique patients / row groups", f"{summary['patients']:,}", help="Without a patient ID, each encounter is treated as a separate patient group.")
        c.metric("Recorded readmitted within 30 days", f"{summary['readmission_rate']:.1%}")
        d.metric("Median length of stay", f"{summary['median_los']:.0f} days")
        left, right = st.columns(2)
        with left:
            st.pyplot(outcome_chart(frame), clear_figure=True, use_container_width=True)
        with right:
            st.pyplot(los_chart(frame), clear_figure=True, use_container_width=True)
        age_fig = age_readmission_chart(frame)
        if age_fig is not None:
            st.pyplot(age_fig, clear_figure=True, use_container_width=True)
        st.caption("Charts describe this dataset; differences are associations in historical records, not proof of cause.")

    elif page == "Encounter review":
        st.title("Encounter review")
        st.caption("Select a de-identified held-out encounter from the test group.")
        if training is None:
            st.info("Train the models on the Model evaluation page before viewing predictions.")
        elif training["scored_test"].empty:
            st.warning("No held-out encounters are available.")
        else:
            test_rows = training["scored_test"]
            row_number = st.number_input("Held-out encounter row", min_value=0, max_value=len(test_rows)-1, value=0, step=1)
            scored = test_rows.iloc[int(row_number)]
            encounter_matches = frame[frame["encounter_id"].astype(str) == str(scored["encounter_id"])]
            if encounter_matches.empty:
                st.error("The selected encounter is not in the currently loaded dataset. Upload the dataset used for training.")
                st.stop()
            encounter = encounter_matches.iloc[0]
            x, y, z = st.columns(3)
            x.metric("Encounter ID", str(encounter["encounter_id"]))
            y.metric("Age band", str(encounter.get("age", "Not available")))
            z.metric("Actual LOS in dataset", f"{encounter['los_days']:.0f} days")
            st.subheader("Encounter snapshot")
            st.caption("A short summary of the encounter fields used for context.")
            context_fields = [
                ("time_in_hospital", "Days in hospital"),
                ("admission_type_id", "Admission type code"),
                ("admission_source_id", "Admission source code"),
                ("number_outpatient", "Outpatient visits (prior year)"),
                ("number_emergency", "Emergency visits (prior year)"),
                ("number_inpatient", "Inpatient visits (prior year)"),
            ]
            context = [{"Encounter detail": label, "Value": encounter[field]}
                       for field, label in context_fields if field in encounter.index]
            st.dataframe(pd.DataFrame(context), use_container_width=True, hide_index=True)
            st.subheader("Retrospective held-out model output")
            st.caption("These predictions are evaluated on historical records whose outcomes are already known.")
            p, q = st.columns(2)
            probability = float(scored["readmission_probability"])
            p.metric("Estimated 30-day readmission probability", f"{probability:.1%}", help="Model probability for this historical encounter; not a clinical risk assessment.")
            q.metric("Estimated length of stay", f"{scored['predicted_los_days']:.1f} days")
            st.progress(min(max(probability, 0.0), 1.0), text="Readmission probability (0–100%)")
            st.caption(f"Actual readmission label in held-out data: {'within 30 days' if scored['readmit_30d'] == 1 else 'not within 30 days'} · Actual LOS: {scored['los_days']:.0f} days")
            st.warning("This is a retrospective test example whose outcome is already in the dataset. A model score is not a diagnosis or care instruction.")

    elif page == "Model evaluation":
        st.title("Model evaluation")
        st.caption("The test group is separated by patient ID where available. If you omit patient ID, each row is treated as a separate patient.")
        st.markdown("<div class='hero-note'><b>Before reading a score:</b> readmission is a yes/no classification task; LOS is a numeric regression task. Their metrics answer different questions.</div>", unsafe_allow_html=True)
        excluded = {"patient_nbr", "encounter_id", "readmitted", "readmit_30d", "los_days", "time_in_hospital"}
        feature_candidates = [column for column in frame.columns if column not in excluded]
        readmit_candidates = feature_candidates + (["los_days"] if "los_days" in frame.columns else [])
        default_readmit = [column for column in ["age", "admission_type_id", "admission_source_id", "discharge_disposition_id", "los_days", "number_outpatient", "number_emergency", "number_inpatient", "num_lab_procedures", "num_procedures", "num_medications", "number_diagnoses", "max_glu_serum", "A1Cresult", "insulin", "diabetesMed"] if column in readmit_candidates]
        default_los = [column for column in ["age", "admission_type_id", "admission_source_id", "diag_1", "number_outpatient", "number_emergency", "number_inpatient"] if column in feature_candidates]
        default_readmit = default_readmit or readmit_candidates
        default_los = default_los or feature_candidates
        readmit_features = st.multiselect("Readmission features (available by discharge)", readmit_candidates, default=default_readmit)
        los_features = st.multiselect("LOS features (available at admission)", feature_candidates, default=default_los)
        known_categories = {"age", "admission_type_id", "admission_source_id", "discharge_disposition_id", "diag_1", "diag_2", "diag_3", "max_glu_serum", "A1Cresult", "insulin", "diabetesMed"}
        categorical_options = list(dict.fromkeys(readmit_candidates + feature_candidates))
        categorical_default = [column for column in categorical_options if column in known_categories or not pd.api.types.is_numeric_dtype(frame[column])]
        categorical_features = st.multiselect("Numeric-coded fields to treat as categories (optional)", categorical_options, default=categorical_default)
        st.caption("Exclude identifiers, post-discharge fields, and any values that reveal the outcome. For a real hospital workflow, review each field’s timestamp and meaning.")
        if st.button("Train models", type="primary"):
            try:
                if not readmit_features or not los_features:
                    raise ValueError("Select at least one feature for each model.")
                with st.spinner("Training on the uploaded dataset. This can take a little while…"):
                    result = project.train(frame, st.session_state.get("dataset_signature", "unknown"), readmit_features, los_features, categorical_features)
                st.session_state.training_result = result
                training = result
                st.success("Models trained and saved locally.")
            except Exception as exc:
                st.error(f"Training could not complete: {exc}")
        if training is None:
            st.info("No trained model is connected yet. Select **Train models** to fit the baseline readmission classifier and LOS regressor.")
        else:
            metrics = training["metrics"]
            st.subheader("30-day readmission classifier")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("PR-AUC", f"{metrics['readmission']['pr_auc']:.3f}", f"baseline {metrics['readmission']['baseline_pr_auc']:.3f}")
            m2.metric("Recall at 0.50 cutoff", f"{metrics['readmission']['recall']:.1%}")
            m3.metric("Precision at 0.50 cutoff", f"{metrics['readmission']['precision']:.1%}")
            m4.metric("Brier score", f"{metrics['readmission']['brier']:.3f}", help="Lower is generally better for probability accuracy.")
            cm = metrics["readmission"]["confusion_matrix"]
            st.write("Confusion matrix — rows are actual outcomes, columns are model predictions: [[true not-readmitted, false alert], [missed readmission, correctly flagged readmission]].")
            st.dataframe(pd.DataFrame(cm, index=["Actual: no readmission", "Actual: readmitted"], columns=["Predicted: no", "Predicted: yes"]), use_container_width=True)
            st.subheader("Length-of-stay regressor")
            l1, l2, l3 = st.columns(3)
            l1.metric("Mean absolute error", f"{metrics['los']['mae_days']:.2f} days", f"baseline {metrics['los']['baseline_mae_days']:.2f} days")
            l2.metric("RMSE", f"{metrics['los']['rmse_days']:.2f} days")
            l3.metric("R²", f"{metrics['los']['r2']:.3f}")
            st.caption(f"Patient groups — train: {training['train_patients']:,}; test: {training['test_patients']:,}. Readmission feature columns: {', '.join(training['readmission_features'])}.")
            export = training["scored_test"].to_csv(index=False).encode("utf-8")
            st.download_button("Download held-out predictions for Power BI", export, "heldout_predictions.csv", "text/csv")

    elif page == "Predict new encounters":
        st.title("Predict new encounters")
        st.caption("Train on labeled historical data first. Then score a separate CSV that contains the same clinical features but does not need outcomes.")
        st.warning("This is a retrospective educational prototype, not a clinical decision tool. Confirm that every selected feature is available at the prediction time and that the model has been validated for your hospital.")
        if training is None:
            st.info("Upload and map a labeled historical dataset, then train models on the Model evaluation page.")
        else:
            cutoff = st.slider("Readmission alert cutoff", min_value=0.05, max_value=0.95, value=0.50, step=0.05)
            score_file = st.file_uploader("Upload new encounters CSV (without outcome columns)", type=["csv"], key="score_upload")
            if score_file is not None:
                try:
                    score_signature = hashlib.sha256(score_file.getvalue()).hexdigest()
                    if st.session_state.get("score_signature") != score_signature:
                        st.session_state.score_signature = score_signature
                        st.session_state.score_ready = False
                    score_file.seek(0)
                    score_frame = pd.read_csv(score_file, low_memory=False)
                    score_frame.columns = [str(column).strip() for column in score_frame.columns]
                    required_features = list(dict.fromkeys(training["readmission_features"] + training["los_features"]))
                    if not required_features:
                        st.error("The trained models have no input features.")
                    else:
                        with st.form("score_column_mapping"):
                            st.markdown("Map each trained feature to the matching column in the new encounters CSV.")
                            mapping_options = ["(not mapped)"] + list(score_frame.columns)
                            feature_map = {}
                            for feature in required_features:
                                default = feature if feature in score_frame.columns else "(not mapped)"
                                feature_map[feature] = st.selectbox(
                                    f"Training feature: {feature}", mapping_options,
                                    index=mapping_options.index(default), key=f"score_map_{feature}",
                                )
                            score_submitted = st.form_submit_button("Generate predictions", type="primary")
                        if score_submitted:
                            st.session_state.score_ready = True
                        if score_submitted or st.session_state.get("score_ready", False):
                            missing_features = [name for name, column in feature_map.items() if column == "(not mapped)"]
                            if missing_features:
                                st.error("Map every required model feature. Missing: " + ", ".join(missing_features))
                            else:
                                aligned = pd.DataFrame(index=score_frame.index)
                                for feature, source_column in feature_map.items():
                                    aligned[feature] = score_frame[source_column]
                                probabilities = training["readmission_model"].predict_proba(aligned[training["readmission_features"]])[:, 1]
                                los_predictions = training["los_model"].predict(aligned[training["los_features"]])
                                predictions = pd.DataFrame({
                                    "source_row": range(len(score_frame)),
                                    "readmission_probability": probabilities,
                                    "readmission_flag_at_cutoff": (probabilities >= cutoff).astype(int),
                                    "readmission_cutoff": cutoff,
                                    "predicted_los_days": los_predictions,
                                })
                                st.dataframe(predictions.head(100), use_container_width=True, hide_index=True)
                                st.caption(f"Scored {len(predictions):,} encounters. The flag is a thresholded model output, not a diagnosis or care recommendation.")
                                st.download_button("Download predictions CSV", predictions.to_csv(index=False).encode("utf-8"), "new_encounter_predictions.csv", "text/csv")
                except Exception as exc:
                    st.error(f"Could not score this CSV: {exc}")

    elif page == "Data & privacy":
        st.title("Data, SQL & privacy")
        st.caption("See what data was loaded, where the app stores its database, and what is exported.")
        st.markdown("### Dataset checks")
        d1, d2, d3 = st.columns(3)
        d1.metric("Cleaned encounters", f"{summary['encounters']:,}")
        d2.metric("Unique patient IDs", f"{summary['patients']:,}")
        d3.metric("Missing cells", f"{summary['missing_cells']:,}", help="Source values that were unavailable in the public dataset and remain blank after basic cleaning.")
        st.caption("Missing values are shown transparently; they are not silently treated as zero.")
        st.markdown("### Local SQL storage")
        st.write("This prototype writes the de-identified encounter table and model-run summaries to a SQLite database on the app host. On the deployed version, the host is the Streamlit hosting environment.")
        st.code(str(repository.db_path), language=None)
        runs = repository.model_runs()
        if not runs.empty:
            st.markdown("#### Model run history")
            st.caption("Readable summary of each training run. Long internal notes are omitted from this view.")
            run_view = runs.copy()
            display_columns = {
                "run_id": "Run #",
                "created_at": "Run time (UTC)",
                "dataset_rows": "Dataset rows",
                "readmission_pr_auc": "Readmission PR-AUC",
                "readmission_recall": "Recall",
                "readmission_precision": "Precision",
                "los_mae_days": "LOS MAE (days)",
            }
            visible = [column for column in display_columns if column in run_view.columns]
            run_view = run_view[visible].rename(columns=display_columns)
            if "Run time (UTC)" in run_view:
                run_view["Run time (UTC)"] = pd.to_datetime(run_view["Run time (UTC)"], errors="coerce", utc=True).dt.strftime("%d %b %Y, %H:%M")
            for column in ["Readmission PR-AUC", "Recall", "Precision"]:
                if column in run_view:
                    run_view[column] = pd.to_numeric(run_view[column], errors="coerce").map(lambda value: "—" if pd.isna(value) else f"{value:.1%}")
            if "LOS MAE (days)" in run_view:
                run_view["LOS MAE (days)"] = pd.to_numeric(run_view["LOS MAE (days)"], errors="coerce").map(lambda value: "—" if pd.isna(value) else f"{value:.2f}")
            st.dataframe(run_view, use_container_width=True, hide_index=True)
        else:
            st.info("No training runs have been saved yet. Train a model to add the first run to this history.")
        st.markdown("### Privacy and use limits")
        st.markdown("- Upload only de-identified data and confirm you are authorized to use it.\n- Do not upload names, addresses, medical record numbers, or other direct identifiers.\n- Each uploaded cohort trains its own model; performance may not transfer to other hospitals or future periods.\n- This project is retrospective and must not be used to make actual clinical decisions.\n- Review subgroup performance and calibration before making claims about utility.")
        if "age" in frame.columns:
            summary_frame = frame.groupby("age", dropna=False).agg(
                encounters=("encounter_id", "count"),
                readmission_rate=("readmit_30d", "mean"),
                median_los_days=("los_days", "median"),
            ).reset_index()
            summary_help = "One row per age group, suitable for importing into Power BI."
        else:
            summary_frame = pd.DataFrame([{
                "cohort": "all encounters",
                "encounters": len(frame),
                "readmission_rate": frame["readmit_30d"].mean(),
                "median_los_days": frame["los_days"].median(),
            }])
            summary_help = "One summary row for the uploaded cohort, suitable for importing into Power BI."
        st.download_button("Download cohort summary for Power BI", summary_frame.to_csv(index=False).encode("utf-8"), "powerbi_cohort_summary.csv", "text/csv", help=summary_help)
