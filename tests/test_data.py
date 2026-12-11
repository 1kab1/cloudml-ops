import pandas as pd
import pytest

from src.data.ingest import load_dataset
from src.data.validate import REQUIRED_COLUMNS, validate_dataset


@pytest.fixture
def valid_dataframe():
    data = {column: ["example", "example"] for column in REQUIRED_COLUMNS}

    data.update(
        {
            "customerID": ["C001", "C002"],
            "Churn": ["Yes", "No"],
            "tenure": [12, 24],
            "MonthlyCharges": [50.0, 75.0],
            "TotalCharges": [600.0, 1800.0],
        }
    )

    return pd.DataFrame(data)


def test_valid_dataset(valid_dataframe):
    report = validate_dataset(valid_dataframe)

    assert report["status"] == "passed"
    assert report["rows"] == 2
    assert report["churn_rate"] == 0.5


def test_missing_column(valid_dataframe):
    df = valid_dataframe.drop(columns=["Churn"])

    with pytest.raises(ValueError, match="Missing columns"):
        validate_dataset(df)


def test_invalid_target(valid_dataframe):
    valid_dataframe.loc[0, "Churn"] = "Unknown"

    with pytest.raises(ValueError, match="Unexpected target"):
        validate_dataset(valid_dataframe)


def test_duplicate_customer(valid_dataframe):
    valid_dataframe.loc[1, "customerID"] = "C001"

    with pytest.raises(ValueError, match="Duplicate customer"):
        validate_dataset(valid_dataframe)


def test_negative_tenure(valid_dataframe):
    valid_dataframe.loc[0, "tenure"] = -1

    with pytest.raises(ValueError, match="Invalid values"):
        validate_dataset(valid_dataframe)


def test_empty_dataset():
    with pytest.raises(ValueError, match="empty"):
        validate_dataset(pd.DataFrame())


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "missing.csv")


def test_csv_ingestion(tmp_path, valid_dataframe):
    path = tmp_path / "test.csv"
    valid_dataframe.to_csv(path, index=False)

    result = load_dataset(path)

    assert result.shape == valid_dataframe.shape
