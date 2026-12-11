from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


YesNo = Literal["Yes", "No"]

InternetServiceOption = Literal[
    "Yes", "No", "No internet service"
]


class CustomerFeatures(BaseModel):
    """Validated customer information for churn prediction."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
    )

    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo

    tenure: int = Field(ge=0)

    PhoneService: YesNo
    MultipleLines: Literal[
        "Yes", "No", "No phone service"
    ]

    InternetService: Literal[
        "DSL", "Fiber optic", "No"
    ]

    OnlineSecurity: InternetServiceOption
    OnlineBackup: InternetServiceOption
    DeviceProtection: InternetServiceOption
    TechSupport: InternetServiceOption
    StreamingTV: InternetServiceOption
    StreamingMovies: InternetServiceOption

    Contract: Literal[
        "Month-to-month",
        "One year",
        "Two year",
    ]

    PaperlessBilling: YesNo

    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]

    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float | None = Field(default=None, ge=0)


class PredictionResponse(BaseModel):
    """Single customer prediction response."""

    prediction: Literal[0, 1]
    churn_probability: float = Field(ge=0, le=1)
    churn_label: Literal["Churn", "No churn"]
    model_name: str


class BatchPredictionRequest(BaseModel):
    """Batch customer prediction request."""

    customers: list[CustomerFeatures] = Field(
        min_length=1,
        max_length=1000,
    )


class BatchPredictionResponse(BaseModel):
    """Batch customer prediction response."""

    count: int
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    """Service health response."""

    status: str
    service: str


class ReadinessResponse(BaseModel):
    """Model readiness response."""

    status: str
    model_loaded: bool
