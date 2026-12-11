import json

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.models.train import (
    create_model_pipeline,
    get_models,
)


@pytest.fixture
def customer():
    return {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 95.50,
        "TotalCharges": 191.00,
    }


@pytest.fixture
def client(customer, tmp_path, monkeypatch):
    rows = []
    labels = []

    for i in range(20):
        row = customer.copy()
        row["tenure"] = i + 1
        row["TotalCharges"] = 95.50 * (i + 1)
        row["Contract"] = "Month-to-month" if i < 10 else "Two year"

        rows.append(row)
        labels.append(int(i < 10))

    model = create_model_pipeline(get_models()["logistic_regression"])

    model.fit(pd.DataFrame(rows), labels)

    model_path = tmp_path / "model.joblib"
    metrics_path = tmp_path / "metrics.json"

    joblib.dump(model, model_path)

    metrics_path.write_text(
        json.dumps(
            {
                "best_model": "logistic_regression",
                "selection_metric": "roc_auc",
                "best_cv_score": 0.85,
                "test_metrics": {"accuracy": 0.80},
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("MODEL_PATH", str(model_path))
    monkeypatch.setenv("METRICS_PATH", str(metrics_path))

    with TestClient(app) as test_client:
        yield test_client


def test_root(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["service"] == "CloudML Ops"


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_readiness(client):
    response = client.get("/ready")

    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_model_info(client):
    response = client.get("/model/info")

    assert response.status_code == 200
    assert response.json()["model_name"] == "logistic_regression"


def test_single_prediction(client, customer):
    response = client.post("/predict", json=customer)

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] in (0, 1)
    assert 0 <= result["churn_probability"] <= 1
    assert result["churn_label"] == (
        "Churn" if result["prediction"] == 1 else "No churn"
    )


def test_batch_prediction(client, customer):
    response = client.post(
        "/predict/batch",
        json={"customers": [customer, customer]},
    )

    assert response.status_code == 200

    result = response.json()

    assert result["count"] == 2
    assert result["predictions"][0] == result["predictions"][1]


def test_single_batch_consistency(client, customer):
    single = client.post("/predict", json=customer).json()

    batch = client.post(
        "/predict/batch",
        json={"customers": [customer]},
    ).json()

    assert single == batch["predictions"][0]


@pytest.mark.parametrize(
    "field,value",
    [
        ("tenure", -5),
        ("MonthlyCharges", -10),
        ("TotalCharges", -100),
        ("gender", "Invalid"),
        ("SeniorCitizen", 2),
        ("Contract", "Invalid"),
    ],
)
def test_invalid_input(client, customer, field, value):
    customer[field] = value

    response = client.post("/predict", json=customer)

    assert response.status_code == 422


def test_missing_required_field(client, customer):
    del customer["tenure"]

    response = client.post("/predict", json=customer)

    assert response.status_code == 422


def test_unexpected_field(client, customer):
    customer["unexpected"] = "value"

    response = client.post("/predict", json=customer)

    assert response.status_code == 422


def test_nullable_total_charges(client, customer):
    customer["TotalCharges"] = None

    response = client.post("/predict", json=customer)

    assert response.status_code == 200


def test_empty_batch(client):
    response = client.post(
        "/predict/batch",
        json={"customers": []},
    )

    assert response.status_code == 422


def test_oversized_batch(client, customer):
    response = client.post(
        "/predict/batch",
        json={"customers": [customer] * 1001},
    )

    assert response.status_code == 422


def test_openapi(client):
    response = client.get("/openapi.json")

    assert response.status_code == 200
    assert "/predict" in response.json()["paths"]


def test_model_unavailable(tmp_path, monkeypatch, customer):
    monkeypatch.setenv(
        "MODEL_PATH",
        str(tmp_path / "missing.joblib"),
    )

    with TestClient(app) as unavailable_client:
        assert unavailable_client.get("/health").status_code == 200
        assert unavailable_client.get("/ready").status_code == 503
        assert unavailable_client.get("/model/info").status_code == 503

        response = unavailable_client.post("/predict", json=customer)

        assert response.status_code == 503


def test_service_prediction_without_model(customer):
    from src.api.schemas import CustomerFeatures
    from src.api.service import ModelService

    service = ModelService()

    with pytest.raises(RuntimeError):
        service.predict(CustomerFeatures(**customer))


def test_service_empty_batch(client):
    service = client.app.state.model_service

    assert service.is_ready

    with pytest.raises(ValueError):
        service.predict_batch([])


def metric_value(name, labels=None):
    from prometheus_client import REGISTRY

    value = REGISTRY.get_sample_value(name, labels or {})
    return 0.0 if value is None else value


def test_metrics_endpoint(client):
    response = client.get("/metrics")

    assert response.status_code == 200
    assert "text/plain" in response.headers["content-type"]
    assert "cloudml_http_requests_total" in response.text
    assert "cloudml_http_request_duration_seconds" in response.text
    assert "cloudml_predictions_total" in response.text
    assert "cloudml_prediction_duration_seconds" in response.text
    assert "cloudml_prediction_errors_total" in response.text
    assert "cloudml_model_ready 1.0" in response.text


def test_http_request_counter(client):
    labels = {
        "method": "GET",
        "endpoint": "/health",
        "status_code": "200",
    }

    before = metric_value("cloudml_http_requests_total", labels)

    assert client.get("/health").status_code == 200

    after = metric_value("cloudml_http_requests_total", labels)

    assert after == before + 1


def test_http_request_duration(client):
    labels = {
        "method": "GET",
        "endpoint": "/health",
    }

    name = "cloudml_http_request_duration_seconds_count"
    before = metric_value(name, labels)

    client.get("/health")

    assert metric_value(name, labels) == before + 1


def test_single_prediction_counter(client, customer):
    before = sum(
        metric_value(
            "cloudml_predictions_total",
            {"prediction_class": label},
        )
        for label in ("churn", "no_churn")
    )

    response = client.post("/predict", json=customer)

    assert response.status_code == 200

    after = sum(
        metric_value(
            "cloudml_predictions_total",
            {"prediction_class": label},
        )
        for label in ("churn", "no_churn")
    )

    assert after == before + 1


def test_batch_prediction_counter(client, customer):
    before = sum(
        metric_value(
            "cloudml_predictions_total",
            {"prediction_class": label},
        )
        for label in ("churn", "no_churn")
    )

    response = client.post(
        "/predict/batch",
        json={"customers": [customer, customer, customer]},
    )

    assert response.status_code == 200

    after = sum(
        metric_value(
            "cloudml_predictions_total",
            {"prediction_class": label},
        )
        for label in ("churn", "no_churn")
    )

    assert after == before + 3


def test_prediction_duration_metric(client, customer):
    name = "cloudml_prediction_duration_seconds_count"
    labels = {"prediction_type": "single"}

    before = metric_value(name, labels)

    response = client.post("/predict", json=customer)

    assert response.status_code == 200
    assert metric_value(name, labels) == before + 1


def test_validation_error_metric(client, customer):
    labels = {
        "method": "POST",
        "endpoint": "/predict",
        "status_code": "422",
    }

    before = metric_value("cloudml_http_requests_total", labels)

    invalid_customer = {**customer, "tenure": -5}

    response = client.post("/predict", json=invalid_customer)

    assert response.status_code == 422

    assert metric_value("cloudml_http_requests_total", labels) == before + 1


def test_unmatched_endpoint_metric(client):
    labels = {
        "method": "GET",
        "endpoint": "unmatched",
        "status_code": "404",
    }

    before = metric_value("cloudml_http_requests_total", labels)

    assert client.get("/unknown-monitoring-test").status_code == 404

    assert metric_value("cloudml_http_requests_total", labels) == before + 1


def test_metrics_scrapes_are_excluded(client):
    labels = {
        "method": "GET",
        "endpoint": "/metrics",
        "status_code": "200",
    }

    before = metric_value("cloudml_http_requests_total", labels)

    client.get("/metrics")
    client.get("/metrics")

    assert metric_value("cloudml_http_requests_total", labels) == before


def test_prediction_failure_metric():
    from src.monitoring.inference import instrument_prediction

    labels = {"prediction_type": "single"}
    name = "cloudml_prediction_errors_total"

    before = metric_value(name, labels)

    def failing_operation():
        raise RuntimeError("Simulated inference failure")

    with pytest.raises(RuntimeError):
        instrument_prediction(failing_operation, "single")

    assert metric_value(name, labels) == before + 1


def test_model_readiness_metric(client):
    assert metric_value("cloudml_model_ready") == 1.0
