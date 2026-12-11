import numpy as np
import pandas as pd
import pytest

from src.data.preprocess import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    create_preprocessor,
    prepare_features,
    split_dataset,
    split_features_target,
)


@pytest.fixture
def sample_dataframe():
    size = 20

    data = {
        column: ["Yes", "No"] * 10
        for column in CATEGORICAL_FEATURES
    }

    data.update({
        "customerID": [f"C{i:03d}" for i in range(size)],
        "SeniorCitizen": [0, 1] * 10,
        "tenure": list(range(1, size + 1)),
        "MonthlyCharges": [50.0 + i for i in range(size)],
        "TotalCharges": [100.0 * i for i in range(size)],
        "Churn": ["No", "Yes"] * 10,
    })

    return pd.DataFrame(data)


def test_feature_columns(sample_dataframe):
    features = prepare_features(sample_dataframe)

    assert list(features.columns) == FEATURE_COLUMNS
    assert features.shape[1] == 19
    assert "customerID" not in features.columns
    assert "Churn" not in features.columns


def test_numeric_conversion(sample_dataframe):
    sample_dataframe["TotalCharges"] = (
        sample_dataframe["TotalCharges"].astype(str)
    )
    sample_dataframe.loc[0, "TotalCharges"] = " "

    features = prepare_features(sample_dataframe)

    assert pd.isna(features.loc[0, "TotalCharges"])
    assert pd.api.types.is_numeric_dtype(
        features["TotalCharges"]
    )


def test_target_encoding(sample_dataframe):
    X, y = split_features_target(sample_dataframe)

    assert len(X) == len(y)
    assert set(y.unique()) == {0, 1}
    assert y.iloc[0] == 0
    assert y.iloc[1] == 1


def test_invalid_target(sample_dataframe):
    sample_dataframe.loc[0, "Churn"] = "Unknown"

    with pytest.raises(ValueError, match="Invalid target"):
        split_features_target(sample_dataframe)


def test_stratified_split(sample_dataframe):
    X_train, X_test, y_train, y_test = split_dataset(
        sample_dataframe
    )

    assert len(X_train) == 16
    assert len(X_test) == 4
    assert y_train.mean() == 0.5
    assert y_test.mean() == 0.5
    assert set(X_train.index).isdisjoint(X_test.index)


def test_reproducible_split(sample_dataframe):
    first = split_dataset(sample_dataframe, random_state=42)
    second = split_dataset(sample_dataframe, random_state=42)

    for left, right in zip(first, second):
        assert left.equals(right)


def test_missing_value_imputation(sample_dataframe):
    sample_dataframe.loc[0, "TotalCharges"] = np.nan

    features = prepare_features(sample_dataframe)
    preprocessor = create_preprocessor()

    transformed = preprocessor.fit_transform(features)

    assert np.isfinite(transformed).all()


def test_unknown_category(sample_dataframe):
    features = prepare_features(sample_dataframe)

    preprocessor = create_preprocessor()
    train_transformed = preprocessor.fit_transform(features)

    unseen = features.iloc[[0]].copy()
    unseen.loc[:, "Contract"] = "Unseen category"

    test_transformed = preprocessor.transform(unseen)

    assert test_transformed.shape[1] == train_transformed.shape[1]
    assert np.isfinite(test_transformed).all()


def test_preprocessor_not_refitted_on_test_data(sample_dataframe):
    X_train, X_test, _, _ = split_dataset(sample_dataframe)

    preprocessor = create_preprocessor()
    preprocessor.fit(X_train)

    scaler = (
        preprocessor.named_transformers_["numeric"]
        .named_steps["scaler"]
    )

    original_mean = scaler.mean_.copy()

    preprocessor.transform(X_test)

    np.testing.assert_array_equal(
        scaler.mean_, original_mean
    )
