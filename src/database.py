"""Local SQLite storage and simple SQL summaries."""

from pathlib import Path
import sqlite3
import pandas as pd

DB_PATH = Path(__file__).resolve().parents[1] / "data" / "hospital_outcomes.sqlite3"


class HospitalRepository:
    """Small repository class that owns database connections and queries."""

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def connect(self):
        return sqlite3.connect(self.db_path)

    def initialize(self) -> None:
        with self.connect() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS model_runs (
                    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    dataset_rows INTEGER NOT NULL,
                    readmission_pr_auc REAL,
                    readmission_recall REAL,
                    readmission_precision REAL,
                    los_mae_days REAL,
                    note TEXT
                )
            """)

    def replace_encounters(self, frame: pd.DataFrame) -> None:
        """Save the public de-identified source rows locally for SQL practice."""
        safe = frame.copy()
        # IDs are retained only so repeated encounters can be grouped correctly.
        with self.connect() as connection:
            safe.to_sql("encounters", connection, if_exists="replace", index=False, chunksize=5000)

    def save_model_run(self, metrics: dict, dataset_rows: int, note: str) -> None:
        from datetime import datetime, timezone

        readmit = metrics.get("readmission", {})
        los = metrics.get("los", {})
        with self.connect() as connection:
            connection.execute("""
                INSERT INTO model_runs
                (created_at, dataset_rows, readmission_pr_auc, readmission_recall,
                 readmission_precision, los_mae_days, note)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                datetime.now(timezone.utc).isoformat(), dataset_rows,
                readmit.get("pr_auc"), readmit.get("recall"),
                readmit.get("precision"), los.get("mae_days"), note,
            ))

    def model_runs(self) -> pd.DataFrame:
        with self.connect() as connection:
            return pd.read_sql_query("SELECT * FROM model_runs ORDER BY run_id DESC", connection)
