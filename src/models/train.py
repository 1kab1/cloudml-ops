import json
from pathlib import Path

import joblib
import mlflow
import numpy as np
import yaml

from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
)
from sklearn.pipeline import Pipeline

from src.data.ingest import load_dataset
from src.data.validate import validate_dataset
from src.data.preprocess import (
    create_preprocessor,
    split_dataset,
)


def load_config(path="configs/config.yaml"):
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def get_models(random_state=42):
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            random_state=random_state,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100,
            random_state=random_state,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=100,
            random_state=random_state,
        ),
    }


def create_model_pipeline(model):
    return Pipeline([
        ("preprocessor", create_preprocessor()),
        ("classifier", model),
    ])


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "precision": float(
            precision_score(
                y_test, predictions, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_test, predictions, zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y_test, predictions, zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_test, probabilities)
        ),
        "average_precision": float(
            average_precision_score(y_test, probabilities)
        ),
        "confusion_matrix": confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).tolist(),
    }


from src.models.tracking import (
    configure_tracking,
    dataset_fingerprint,
    log_candidate,
    log_selected_model,
)


def train():
    config = load_config()
    configure_tracking(config)

    with mlflow.start_run(run_name="churn-training"):
        mlflow.log_param(
            "dataset_sha256",
            dataset_fingerprint(config["data"]["raw_path"]),
        )
        mlflow.log_param(
            "random_state",
            config["project"]["random_state"],
        )
        mlflow.log_param(
            "test_size",
            config["data"]["test_size"],
        )
        mlflow.log_param(
            "cv_folds",
            config["training"]["cross_validation_folds"],
        )
        mlflow.log_artifact("configs/config.yaml")
        return run_training()


def run_training():
    config = load_config()

    random_state = config["project"]["random_state"]
    data_config = config["data"]
    training_config = config["training"]

    df = load_dataset(data_config["raw_path"])
    validation_report = validate_dataset(df)

    X_train, X_test, y_train, y_test = split_dataset(
        df,
        test_size=data_config["test_size"],
        random_state=random_state,
    )

    cv = StratifiedKFold(
        n_splits=training_config["cross_validation_folds"],
        shuffle=True,
        random_state=random_state,
    )

    candidates = get_models(random_state)
    scoring = training_config["primary_metric"]

    results = {}
    best_score = -np.inf
    best_name = None
    best_pipeline = None

    for name in training_config["models"]:
        print(f"\nEvaluating: {name}", flush=True)

        pipeline = create_model_pipeline(candidates[name])

        scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )

        log_candidate(name, candidates[name], scores)

        mean_score = float(scores.mean())
        std_score = float(scores.std())

        results[name] = {
            "cv_scores": scores.tolist(),
            "cv_mean": mean_score,
            "cv_std": std_score,
        }

        print(f"CV {scoring}: {mean_score:.4f}")
        print(f"Standard deviation: {std_score:.4f}")

        if mean_score > best_score:
            best_score = mean_score
            best_name = name
            best_pipeline = pipeline

    if best_pipeline is None:
        raise RuntimeError("No model was selected.")

    print(f"\nBest model: {best_name}")

    best_pipeline.fit(X_train, y_train)

    test_metrics = evaluate_model(
        best_pipeline, X_test, y_test
    )

    report = {
        "best_model": best_name,
        "selection_metric": scoring,
        "best_cv_score": best_score,
        "training_samples": len(X_train),
        "testing_samples": len(X_test),
        "data_validation": validation_report,
        "model_comparison": results,
        "test_metrics": test_metrics,
    }

    model_path = Path(
        config["artifacts"]["model_path"]
    )
    metrics_path = Path(
        config["artifacts"]["metrics_path"]
    )

    model_path.parent.mkdir(
        parents=True, exist_ok=True
    )
    metrics_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    joblib.dump(best_pipeline, model_path)

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    mlflow.log_metric("best_cv_score", best_score)
    mlflow.log_metric("training_samples", len(X_train))
    mlflow.log_metric("testing_samples", len(X_test))

    log_selected_model(
        best_pipeline,
        best_name,
        test_metrics,
        X_train.head(5),
        model_path,
        metrics_path,
    )

    print("\\nFinal test metrics:")
    print(json.dumps(test_metrics, indent=2))

    print(f"\nModel saved to: {model_path}")
    print(f"Metrics saved to: {metrics_path}")

    return report


if __name__ == "__main__":
    train()
