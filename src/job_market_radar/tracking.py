"""MLflow setup shared by the experiment sweep and the final training run.

Runs are stored locally: metadata in mlflow.db (SQLite), files in mlruns/ (both gitignored).
Open the UI from the project root with:  uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
import mlflow

from .config import PROJECT_ROOT

TRACKING_URI = f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
ARTIFACT_ROOT = (PROJECT_ROOT / "mlruns").as_uri()


def setup(experiment: str, tracking_uri: str = TRACKING_URI, artifact_root: str = ARTIFACT_ROOT) -> None:
    """Point MLflow at the project store and select (or create) an experiment."""
    mlflow.set_tracking_uri(tracking_uri)
    if mlflow.get_experiment_by_name(experiment) is None:
        # explicit location, so artifacts never land in notebooks/mlruns by accident
        mlflow.create_experiment(experiment, artifact_location=artifact_root)
    mlflow.set_experiment(experiment)