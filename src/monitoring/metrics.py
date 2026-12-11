"""Prometheus metrics for the CloudML Ops platform."""

from prometheus_client import Counter, Gauge, Histogram

HTTP_REQUESTS = Counter(
    "cloudml_http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status_code"],
)

HTTP_REQUEST_DURATION = Histogram(
    "cloudml_http_request_duration_seconds",
    "HTTP request duration in seconds",
    ["method", "endpoint"],
    buckets=(
        0.005,
        0.01,
        0.025,
        0.05,
        0.1,
        0.25,
        0.5,
        1.0,
        2.5,
        5.0,
        10.0,
    ),
)

PREDICTIONS = Counter(
    "cloudml_predictions_total",
    "Total successful customer predictions",
    ["prediction_class"],
)

PREDICTION_DURATION = Histogram(
    "cloudml_prediction_duration_seconds",
    "Model inference duration in seconds",
    ["prediction_type"],
    buckets=(
        0.001,
        0.005,
        0.01,
        0.025,
        0.05,
        0.1,
        0.25,
        0.5,
        1.0,
        2.5,
        5.0,
        10.0,
    ),
)

PREDICTION_ERRORS = Counter(
    "cloudml_prediction_errors_total",
    "Total model inference failures",
    ["prediction_type"],
)

MODEL_READY = Gauge(
    "cloudml_model_ready",
    "Whether the prediction model is loaded and ready",
)

for prediction_class in ("churn", "no_churn"):
    PREDICTIONS.labels(prediction_class=prediction_class)

for prediction_type in ("single", "batch"):
    PREDICTION_ERRORS.labels(prediction_type=prediction_type)
    PREDICTION_DURATION.labels(prediction_type=prediction_type)

MODEL_READY.set(0)
