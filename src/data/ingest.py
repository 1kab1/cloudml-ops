from pathlib import Path

import pandas as pd


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load the customer churn dataset from a CSV file."""
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    dataframe = pd.read_csv(path)

    if dataframe.empty:
        raise ValueError("Dataset is empty.")

    return dataframe


if __name__ == "__main__":
    df = load_dataset("data/raw/telco_churn.csv")

    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print("\nTarget distribution:")
    print(df["Churn"].value_counts())
