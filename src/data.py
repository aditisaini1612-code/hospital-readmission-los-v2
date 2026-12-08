"""Dataset loading, validation, and target preparation."""

from __future__ import annotations

from io import BytesIO
import pandas as pd

REQUIRED_COLUMNS = {"patient_nbr", "encounter_id", "readmitted", "time_in_hospital"}

# Readmission is scored at discharge, when the stay information is known.
READMISSION_FEATURES = [
    "age", "admission_type_id", "admission_source_id", "discharge_disposition_id",
    "los_days", "number_outpatient", "number_emergency", "number_inpatient",
    "num_lab_procedures", "num_procedures", "num_medications", "number_diagnoses",
    "max_glu_serum", "A1Cresult", "insulin", "diabetesMed",
]

# LOS is scored at admission, so use only basic admission and prior-history fields.
LOS_FEATURES = [
    "age", "admission_type_id", "admission_source_id", "diag_1",
    "number_outpatient", "number_emergency", "number_inpatient",
]


class DatasetError(ValueError):
    """Raised when an uploaded file is not the expected encounter dataset."""


def load_csv(uploaded_file) -> pd.DataFrame:
    """Read an uploaded CSV, including Streamlit UploadedFile or bytes."""
    if isinstance(uploaded_file, bytes):
        source = BytesIO(uploaded_file)
    else:
        source = uploaded_file
        if hasattr(source, "seek"):
            source.seek(0)
    try:
        frame = pd.read_csv(source, low_memory=False)
    except Exception as exc:
        raise DatasetError(f"I could not read this as a CSV file: {exc}") from exc
    return prepare_frame(frame)


def prepare_frame(
    frame: pd.DataFrame,
    *,
    patient_column: str | None = "patient_nbr",
    encounter_column: str | None = "encounter_id",
    readmission_column: str = "readmitted",
    los_column: str = "time_in_hospital",
    positive_readmission_label=None,
) -> pd.DataFrame:
    """Map a hospital CSV to the app's canonical target and ID columns."""
    data = frame.copy()
    data.columns = [str(column).strip() for column in data.columns]
    missing = {readmission_column, los_column} - set(data.columns)
    if missing:
        names = ", ".join(sorted(missing))
        raise DatasetError(f"Selected columns are not present in this CSV: {names}.")
    selected_sources = [column for column in [patient_column, encounter_column, readmission_column, los_column] if column is not None]
    if len(selected_sources) != len(set(selected_sources)):
        raise DatasetError("Patient ID, encounter ID, readmission outcome, and length of stay must use separate columns.")

    data = data.replace({"?": pd.NA, "Unknown/Invalid": pd.NA, "": pd.NA})
    if encounter_column is not None:
        data = data.drop_duplicates(subset=[encounter_column], keep="first")
        data["encounter_id"] = data[encounter_column].astype("string")
    else:
        data["encounter_id"] = pd.Series([f"row-{i}" for i in range(len(data))], index=data.index, dtype="string")
    if patient_column is not None:
        data["patient_nbr"] = data[patient_column].astype("string")
    else:
        data["patient_nbr"] = data["encounter_id"]

    source_labels = data[readmission_column].astype("string").str.strip()
    data["readmitted"] = source_labels
    if positive_readmission_label is None:
        positive_readmission_label = "<30" if "<30" in set(source_labels.dropna()) else None
    if positive_readmission_label is None:
        raise DatasetError("Choose the label that means a readmission within your prediction horizon.")
    data["readmit_30d"] = source_labels.eq(str(positive_readmission_label)).astype("int8")
    data["los_days"] = pd.to_numeric(data[los_column], errors="coerce")
    for source_column, canonical_column in [
        (patient_column, "patient_nbr"), (encounter_column, "encounter_id"),
        (readmission_column, "readmitted"), (los_column, "los_days"),
    ]:
        if source_column is not None and source_column != canonical_column and source_column in data.columns:
            data = data.drop(columns=source_column)
    data = data.dropna(subset=["patient_nbr", "encounter_id", "los_days", "readmitted"])
    data = data[data["los_days"].between(1, 365)]
    if data.empty:
        raise DatasetError("The file had no usable encounter rows after basic cleaning.")
    if data["readmit_30d"].nunique() < 2:
        raise DatasetError("The selected readmission field must contain both positive and negative examples.")
    return data.reset_index(drop=True)


def available_features(frame: pd.DataFrame, feature_names: list[str]) -> list[str]:
    """Use only features that exist in the uploaded file."""
    return [name for name in feature_names if name in frame.columns]


def data_summary(frame: pd.DataFrame) -> dict:
    return {
        "encounters": int(len(frame)),
        "patients": int(frame["patient_nbr"].nunique()),
        "readmission_rate": float(frame["readmit_30d"].mean()),
        "median_los": float(frame["los_days"].median()),
        "missing_cells": int(frame.isna().sum().sum()),
        "duplicates_removed": int(frame["encounter_id"].duplicated().sum()),
    }
