import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from src.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    CustomerFeatures,
    HealthResponse,
    PredictionResponse,
    ReadinessResponse,
)
from src.api.service import ModelService


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    service = ModelService(
        model_path=os.getenv(
            "MODEL_PATH", "models/churn_model.joblib"
        ),
        metrics_path=os.getenv(
            "METRICS_PATH", "models/metrics.json"
        ),
    )

    app.state.model_service = service

    try:
        service.load()
        logger.info("Model loaded successfully.")
    except Exception:
        logger.exception("Model loading failed.")

    yield


app = FastAPI(
    title="CloudML Ops API",
    description=(
        "Customer churn prediction API powered by "
        "scikit-learn and MLflow."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def get_service(request: Request) -> ModelService:
    return request.app.state.model_service


def require_model(request: Request) -> ModelService:
    service = get_service(request)

    if not service.is_ready:
        raise HTTPException(
            status_code=503,
            detail="Model is not ready.",
        )

    return service


@app.get("/", tags=["Service"])
def root():
    return {
        "service": "CloudML Ops",
        "version": "1.0.0",
        "description": "Customer churn prediction API",
        "documentation": "/docs",
        "health": "/health",
        "readiness": "/ready",
    }


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Service"],
)
def health():
    return HealthResponse(
        status="healthy",
        service="cloudml-ops",
    )


@app.get(
    "/ready",
    response_model=ReadinessResponse,
    tags=["Service"],
)
def ready(request: Request):
    require_model(request)

    return ReadinessResponse(
        status="ready",
        model_loaded=True,
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Predictions"],
)
def predict(
    customer: CustomerFeatures,
    request: Request,
):
    service = require_model(request)
    return service.predict(customer)


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    tags=["Predictions"],
)
def predict_batch(
    payload: BatchPredictionRequest,
    request: Request,
):
    service = require_model(request)

    predictions = service.predict_batch(
        payload.customers
    )

    return BatchPredictionResponse(
        count=len(predictions),
        predictions=predictions,
    )


@app.get("/model/info", tags=["Model"])
def model_info(request: Request):
    service = require_model(request)
    return service.get_model_info()
