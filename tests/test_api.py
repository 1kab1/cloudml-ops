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
    from src.api.service import ModelService

    service = ModelService()
    service.load()

    with pytest.raises(ValueError):
        service.predict_batch([])
