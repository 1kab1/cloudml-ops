"""Instrumentation for model prediction operations."""

from time import perf_counter

from src.monitoring.metrics import (
    PREDICTION_DURATION,
    PREDICTION_ERRORS,
    PREDICTIONS,
)


def instrument_prediction(operation, prediction_type):
    """Measure inference and count successful customer predictions."""
    started = perf_counter()

    try:
        result = operation()

        predictions = result if isinstance(result, list) else [result]

        for prediction in predictions:
            prediction_class = "churn" if prediction.prediction == 1 else "no_churn"

            PREDICTIONS.labels(prediction_class=prediction_class).inc()

        return result

    except Exception:
        PREDICTION_ERRORS.labels(prediction_type=prediction_type).inc()

        raise

    finally:
        PREDICTION_DURATION.labels(prediction_type=prediction_type).observe(
            perf_counter() - started
        )
