import json
from pathlib import Path

import joblib
import pandas as pd

from src.api.schemas import (
    CustomerFeatures,
    PredictionResponse,
)
from src.data.preprocess import prepare_features


class ModelService:
    """Load and serve the trained churn prediction model."""

    def __init__(
        self,
        model_path="models/churn_model.joblib",
        metrics_path="models/metrics.json",
    ):
        self.model_path = Path(model_path)
        self.metrics_path = Path(metrics_path)
        self.model = None
        self.metrics = {}
        self.model_name = "unknown"

    def load(self):
        """Load the trained model and evaluation metadata."""
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Model not found: {self.model_path}"
            )

        model = joblib.load(self.model_path)
        metrics = {}

        if self.metrics_path.is_file():
            with self.metrics_path.open(
                encoding="utf-8"
            ) as file:
                metrics = json.load(file)

        self.model_name = metrics.get(
            "best_model", "unknown"
        )
        self.metrics = metrics
        self.model = model

    @property
    def is_ready(self):
        return self.model is not None

    def predict(
        self,
        customer: CustomerFeatures,
    ) -> PredictionResponse:
        """Generate a prediction for one customer."""
        return self.predict_batch([customer])[0]

    def predict_batch(
        self,
        customers: list[CustomerFeatures],
    ) -> list[PredictionResponse]:
        """Generate predictions for multiple customers."""
        if not self.is_ready:
            raise RuntimeError("Model is not loaded.")

        if not customers:
            raise ValueError("Customer list cannot be empty.")

        df = pd.DataFrame([
            customer.model_dump()
            for customer in customers
        ])

        features = prepare_features(df)

        predictions = self.model.predict(features)
        probabilities = self.model.predict_proba(features)[:, 1]

        return [
            PredictionResponse(
                prediction=int(prediction),
                churn_probability=float(probability),
                churn_label=(
                    "Churn" if prediction == 1
                    else "No churn"
                ),
                model_name=self.model_name,
            )
            for prediction, probability in zip(
                predictions, probabilities
            )
        ]

    def get_model_info(self):
        """Return model metadata and evaluation results."""
        return {
            "model_name": self.model_name,
            "model_loaded": self.is_ready,
            "selection_metric": self.metrics.get(
                "selection_metric"
            ),
            "best_cv_score": self.metrics.get(
                "best_cv_score"
            ),
            "test_metrics": self.metrics.get(
                "test_metrics", {}
            ),
        }
