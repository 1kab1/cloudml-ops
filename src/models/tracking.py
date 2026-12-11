import hashlib
from pathlib import Path

import mlflow
import mlflow.sklearn

from src.data.preprocess import NUMERIC_FEATURES

from mlflow.models import infer_signature


def configure_tracking(config):
    """Configure the MLflow tracking backend."""
    tracking_config = config["mlflow"]

    mlflow.set_tracking_uri(
        tracking_config["tracking_uri"]
    )

    mlflow.set_experiment(
        tracking_config["experiment_name"]
    )


def dataset_fingerprint(path):
    """Calculate a SHA-256 fingerprint for dataset versioning."""
    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            digest.update(chunk)

    return digest.hexdigest()


def log_candidate(name, model, scores):
    """Record a candidate model's cross-validation results."""
    with mlflow.start_run(
        run_name=name,
        nested=True,
    ):
        mlflow.log_param("model_name", name)
        mlflow.log_params(model.get_params())

        mlflow.log_metric(
            "cv_roc_auc_mean", float(scores.mean())
        )
        mlflow.log_metric(
            "cv_roc_auc_std", float(scores.std())
        )

        for index, score in enumerate(scores, start=1):
            mlflow.log_metric(
                f"fold_{index}_roc_auc",
                float(score),
            )


def log_selected_model(
    model,
    model_name,
    metrics,
    X_sample,
    model_path,
    metrics_path,
):
    """Log the selected model and evaluation artifacts."""
    mlflow.log_param("selected_model", model_name)

    for name, value in metrics.items():
        if isinstance(value, (int, float)):
            mlflow.log_metric(f"test_{name}", value)

    mlflow.log_dict(
        {"confusion_matrix": metrics["confusion_matrix"]},
        "confusion_matrix.json",
    )

    mlflow.log_artifact(str(model_path))
    mlflow.log_artifact(str(metrics_path))

    X_sample = X_sample.copy()

    for column in NUMERIC_FEATURES:
        X_sample[column] = X_sample[column].astype("float64")

    signature = infer_signature(
        X_sample,
        model.predict(X_sample),
    )

    mlflow.sklearn.log_model(
        sk_model=model,
        name="churn_model",
        serialization_format="skops",
        skops_trusted_types=[
            "numpy.dtype",
            "sklearn.tree._tree.Tree",
        ],
        signature=signature,
        input_example=X_sample,
    )
