import joblib
import numpy as np
import pandas as pd
import pytest

from src.data.preprocess import CATEGORICAL_FEATURES
from src.models.train import (
    create_model_pipeline,
    evaluate_model,
    get_models,
)


@pytest.fixture
def training_data():
    size = 40

    X = pd.DataFrame({
        column: ["Yes", "No"] * 20
        for column in CATEGORICAL_FEATURES
    })

    X["SeniorCitizen"] = [0, 1] * 20
    X["tenure"] = np.arange(1, size + 1)
    X["MonthlyCharges"] = np.linspace(20, 100, size)
    X["TotalCharges"] = np.linspace(100, 5000, size)

    y = pd.Series([0, 1] * 20)

    return X, y


def test_candidate_models():
    models = get_models()

    assert set(models) == {
        "logistic_regression",
        "random_forest",
        "gradient_boosting",
    }


@pytest.mark.parametrize(
    "model_name",
    [
        "logistic_regression",
        "random_forest",
        "gradient_boosting",
    ],
)
def test_model_training(model_name, training_data):
    X, y = training_data

    model = create_model_pipeline(
        get_models()[model_name]
    )

    model.fit(X, y)

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    assert len(predictions) == len(X)
    assert set(predictions).issubset({0, 1})
    assert probabilities.shape == (len(X), 2)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        np.ones(len(X)),
    )


def test_evaluation_metrics(training_data):
    X, y = training_data

    model = create_model_pipeline(
        get_models()["logistic_regression"]
    )

    model.fit(X, y)
    metrics = evaluate_model(model, X, y)

    expected_metrics = {
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision",
        "confusion_matrix",
    }

    assert set(metrics) == expected_metrics

    for name in expected_metrics - {"confusion_matrix"}:
        assert 0 <= metrics[name] <= 1

    matrix = np.array(metrics["confusion_matrix"])

    assert matrix.shape == (2, 2)
    assert matrix.sum() == len(y)


def test_model_serialization(training_data, tmp_path):
    X, y = training_data

    model = create_model_pipeline(
        get_models()["gradient_boosting"]
    )

    model.fit(X, y)

    path = tmp_path / "test_model.joblib"
    joblib.dump(model, path)

    restored = joblib.load(path)

    np.testing.assert_array_equal(
        model.predict(X),
        restored.predict(X),
    )

    np.testing.assert_allclose(
        model.predict_proba(X),
        restored.predict_proba(X),
    )


def test_model_handles_missing_values(training_data):
    X, y = training_data

    model = create_model_pipeline(
        get_models()["gradient_boosting"]
    )

    model.fit(X, y)

    sample = X.head(5).copy()
    sample.loc[0, "TotalCharges"] = np.nan

    probabilities = model.predict_proba(sample)

    assert np.isfinite(probabilities).all()


def test_model_handles_unknown_categories(training_data):
    X, y = training_data

    model = create_model_pipeline(
        get_models()["gradient_boosting"]
    )

    model.fit(X, y)

    sample = X.head(5).copy()
    sample.loc[0, "Contract"] = "Unknown contract"

    predictions = model.predict(sample)

    assert len(predictions) == 5
    assert set(predictions).issubset({0, 1})
