"""Object-oriented project coordinator used by the dashboard and CLI."""

from pathlib import Path
import joblib

from src.database import HospitalRepository
from src.modeling import train_models


class HospitalRiskProject:
    """Coordinates local data storage, model training, and model persistence."""

    def __init__(self):
        self.repository = HospitalRepository()
        self.model_dir = Path(__file__).resolve().parents[1] / "models"
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.model_path = self.model_dir / "hospital_models.joblib"

    def train(self, frame, dataset_signature: str, readmit_features=None, los_features=None, categorical_features=None):
        self.repository.replace_encounters(frame)
        result = train_models(frame, readmit_features, los_features, categorical_features)
        result["dataset_signature"] = dataset_signature
        joblib.dump(result, self.model_path)
        self.repository.save_model_run(
            result["metrics"], len(frame),
            "Patient-separated 80/20 holdout; educational model run.",
        )
        return result

    def load_models(self):
        if not self.model_path.exists():
            return None
        return joblib.load(self.model_path)
