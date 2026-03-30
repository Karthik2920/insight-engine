"""MLflow experiment tracking helpers."""
import os

import mlflow
from dotenv import load_dotenv

load_dotenv()


def setup_mlflow(experiment_name: str = "insight-engine") -> None:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5001")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)


def log_pipeline_run(pipeline_name: str, metrics: dict, params: dict | None = None) -> str:
    """Log a pipeline run and return the run ID."""
    setup_mlflow()
    with mlflow.start_run(run_name=pipeline_name) as run:
        if params:
            mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        return run.info.run_id
