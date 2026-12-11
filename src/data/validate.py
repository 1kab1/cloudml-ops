import pandas as pd


REQUIRED_COLUMNS = {
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
}


def validate_dataset(df: pd.DataFrame) -> dict:
    """Validate dataset schema and essential quality constraints."""
    if df.empty:
        raise ValueError("Dataset is empty.")

    missing = REQUIRED_COLUMNS - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if df["customerID"].isna().any():
        raise ValueError("Missing customer identifiers detected.")

    if df["customerID"].duplicated().any():
        raise ValueError("Duplicate customer identifiers detected.")

    if df["Churn"].isna().any():
        raise ValueError("Missing target values detected.")

    target_values = set(df["Churn"].unique())

    if target_values != {"Yes", "No"}:
        raise ValueError(f"Unexpected target values: {target_values}")

    for column in ["tenure", "MonthlyCharges"]:
        values = pd.to_numeric(df[column], errors="coerce")

        if values.isna().any() or (values < 0).any():
            raise ValueError(f"Invalid values in {column}")

    total_charges = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_values": int(df.isna().sum().sum()),
        "invalid_or_missing_total_charges": int(
            total_charges.isna().sum()
        ),
        "churn_rate": float((df["Churn"] == "Yes").mean()),
        "status": "passed",
    }


if __name__ == "__main__":
    import json

    from src.data.ingest import load_dataset

    df = load_dataset("data/raw/telco_churn.csv")
    report = validate_dataset(df)

    print(json.dumps(report, indent=2))
