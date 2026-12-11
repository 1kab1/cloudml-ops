# CloudML Ops

[![Release](https://img.shields.io/github/v/release/1kab1/cloudml-ops)](https://github.com/1kab1/cloudml-ops/releases/latest)

[![CI](https://github.com/1kab1/cloudml-ops/actions/workflows/ci.yml/badge.svg)](https://github.com/1kab1/cloudml-ops/actions/workflows/ci.yml)
[![Docker](https://github.com/1kab1/cloudml-ops/actions/workflows/docker.yml/badge.svg)](https://github.com/1kab1/cloudml-ops/actions/workflows/docker.yml)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![Tests](https://img.shields.io/badge/tests-58%20passed-brightgreen)
![Coverage](https://img.shields.io/badge/coverage-70.02%25-brightgreen)

An end-to-end cloud-native MLOps platform for customer churn prediction.


## Project Highlights

| Achievement | Result |
| --- | ---: |
| Customer records processed | 7,043 |
| Machine learning models evaluated | 3 |
| Holdout ROC-AUC | 0.8434 |
| Model accuracy | 80.62% |
| Automated tests passed | 58 |
| Overall code coverage | 70.02% |
| API code coverage | 100% |
| Monitoring code coverage | 100% |
| Kubernetes API replicas | 2 |
| Grafana dashboard panels | 10 |
| Synthetic traffic requests validated | 120 |

## System Architecture

See the [Architecture Documentation](docs/architecture.md)
for the system diagram, architectural decisions and deployment boundaries.

The platform has been validated locally using Docker Compose
and Docker Desktop Kubernetes.


## Overview

CloudML Ops demonstrates the machine learning lifecycle through
reproducible data pipelines, automated model training, experiment
tracking, API serving, infrastructure automation, and monitoring.

## Implemented Features

- CSV dataset ingestion
- Dataset schema validation
- Automated data quality reporting
- Eight passing automated data tests
- Centralized project configuration
- Version-pinned Python environment

## Dataset

IBM Telco Customer Churn sample dataset.

| Attribute | Value |
|---|---|
| Customer records | 7,043 |
| Dataset columns | 21 |
| Input features | 19 |
| Retained customers | 5,174 |
| Churned customers | 1,869 |
| Churn rate | 26.54% |
| Duplicate rows | 0 |
| Missing or invalid TotalCharges | 11 |

## Technology Stack

| Layer | Technologies |
|---|---|
| Language | Python 3.12 |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Experiment Tracking | MLflow |
| Model Serving | FastAPI |
| Testing | Pytest |
| Containerization | Docker, Docker Compose |
| Orchestration | Kubernetes |
| Infrastructure | Terraform |
| CI/CD | GitHub Actions |
| Monitoring | Prometheus, Grafana |

## Development Roadmap

- [x] Project initialization
- [x] Python environment setup
- [x] Dataset ingestion
- [x] Dataset validation
- [x] Automated data tests
- [x] Dependency version locking
- [x] Data preprocessing
- [x] Model training and evaluation
- [x] MLflow experiment tracking
- [x] FastAPI model serving
- [x] Docker containerization
- [x] GitHub Actions CI/CD
- [x] Kubernetes deployment
- [x] Terraform infrastructure
- [x] Prometheus and Grafana monitoring
- [x] Integration testing
- [x] Version 1.0.0 release

## Local Development

### Create the virtual environment

    py -3.12 -m venv .venv
    .\.venv\Scripts\Activate.ps1

### Install dependencies

    python -m pip install -r requirements-lock.txt

### Download the dataset using PowerShell

    Invoke-WebRequest -Uri "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv" -OutFile "data/raw/telco_churn.csv"

### Validate the dataset

    python -m src.data.validate

### Run automated tests

    python -m pytest -v

## Project Status

Core implementation completed and validated locally.
Public GitHub repository, GitHub-hosted CI/CD and GHCR publishing verified.

## Machine Learning Pipeline

- Stratified 80/20 train-test split
- Median imputation and standard scaling
- One-hot categorical encoding
- 19 original features transformed into 45 model features
- Leakage-safe preprocessing
- Five-fold stratified cross-validation
- Automated model selection using ROC-AUC

### Model Comparison

| Model | Mean CV ROC-AUC | Standard Deviation |
|---|---:|---:|
| Gradient Boosting | 0.8478 | 0.0122 |
| Logistic Regression | 0.8461 | 0.0125 |
| Random Forest | 0.8183 | 0.0123 |

### Selected Model Performance

Selected model: Gradient Boosting

Evaluated on 1,409 held-out customer records.

| Metric | Result |
|---|---:|
| Accuracy | 80.62% |
| ROC-AUC | 0.8434 |
| Precision | 67.35% |
| Recall | 52.41% |
| F1-score | 0.5895 |
| Average Precision | 0.6641 |

## Experiment Tracking

MLflow provides local experiment tracking using SQLite.

- Parent and nested candidate training runs
- Model hyperparameter logging
- Cross-validation metric tracking
- Dataset SHA-256 fingerprinting
- Evaluation artifact logging
- Joblib and Skops model serialization
- Verified prediction consistency across saved models
- Local experiment dashboard

### Train the Models

    python -m src.models.train

### Launch MLflow

    mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000

Dashboard: http://127.0.0.1:5000

## Current Testing Status

- 58 automated tests passing
- 70.02% overall source code coverage
- Successful end-to-end training execution
- Verified MLflow model loading
- Matching predictions and probabilities on ten sampled records

### Run Tests

    python -m pytest -v --cov=src --cov-report=term-missing

Containerization, CI/CD configuration, Kubernetes infrastructure
and operational monitoring have been implemented and tested locally.


## REST API

CloudML Ops exposes its trained machine learning model
through a FastAPI REST service.

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | Service information |
| GET | /health | Liveness check |
| GET | /ready | Model readiness |
| POST | /predict | Single customer prediction |
| POST | /predict/batch | Batch customer predictions |
| GET | /model/info | Model metadata and metrics |
| GET | /docs | Interactive Swagger documentation |
| GET | /metrics | Prometheus metrics |

### API Features

- Pydantic validation of 19 customer features
- Model loading during application startup
- Single and vectorized batch inference
- Batch support for up to 1,000 customers
- HTTP 422 responses for invalid inputs
- HTTP 503 responses when the model is unavailable
- Configurable model and metrics paths
- OpenAPI 3.1 documentation

### Start the API

    python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000

Swagger documentation: http://127.0.0.1:8000/docs

### Sample Prediction

    {
        "prediction": 1,
        "churn_probability": 0.7917938073976576,
        "churn_label": "Churn",
        "model_name": "gradient_boosting"
    }

### API Testing

The API test suite uses synthetic customer data and temporary
model artifacts, allowing tests to run independently of the
original dataset and a running HTTP server.



## Docker Deployment

CloudML Ops supports local containerized deployment using
Docker and Docker Compose.

### Container Features

- Python 3.12.10 slim Linux base image
- Pinned Linux-compatible Python dependencies
- Non-root container execution
- Read-only model artifact mounts
- Automated container health checks
- Dedicated Docker bridge network
- Persistent MLflow database and artifact storage
- Localhost-only service exposure

### Prerequisites

- Docker Engine
- Docker Compose
- Trained model and metrics files in the models directory

Generate model artifacts before starting the services:

    python -m src.models.train

### Build and Start

    docker compose build api
    docker compose up -d --wait

### Service Endpoints

| Service | URL |
|---|---|
| FastAPI | http://127.0.0.1:8001 |
| Swagger documentation | http://127.0.0.1:8001/docs |
| MLflow tracking | http://127.0.0.1:5001 |

### Container Management

    docker compose ps
    docker compose logs
    docker compose down

The MLflow named volume retains experiment records and
artifacts when containers are removed and recreated.

Do not use docker compose down -v unless persistent
tracking data should also be deleted.

### Integration Testing

With Docker Compose services running:

    python scripts/test_mlflow_docker.py

Verified deployment results:

- Successful Linux container image build
- Dependency integrity checks passed
- Non-root execution confirmed
- Windows and Linux prediction consistency verified
- Both Docker Compose services healthy
- Remote MLflow metric and artifact logging verified
- Database and artifact persistence verified
- 58 automated tests passing
- 70.02% overall source code coverage

This deployment is intended for local development and
demonstration. Production authentication, TLS and
managed cloud infrastructure are not configured.



## Continuous Integration and Delivery

The project includes two GitHub Actions workflows.

### Continuous Integration

- Python 3.12.10 environment
- Pinned Linux-compatible dependencies
- Ruff linting and formatting checks
- 58 automated tests
- Minimum 65% source code coverage
- HTML, XML and JUnit test reports
- Automated report artifact uploads

### Docker Build and Integration

- Reproducible dataset downloading
- SHA-256 dataset integrity verification
- Automated model training
- Docker image building
- FastAPI and MLflow health checks
- Nine HTTP container integration checks
- Remote MLflow metric and artifact logging
- Automated container cleanup

### Container Registry

The Docker workflow is configured to publish verified
images to GitHub Container Registry:

    ghcr.io/1kab1/cloudml-ops:latest
    ghcr.io/1kab1/cloudml-ops:sha-<commit>

Publishing is restricted to successful main-branch runs.
Pull requests perform validation without publishing.

The container image requires separately generated model
artifacts mounted into the models directory.


### Public Container Image

The verified container image is publicly available through GHCR.

    docker pull ghcr.io/1kab1/cloudml-ops:latest

Published image tags include `latest` and commit-specific SHA tags.

[View the public container package](https://github.com/users/1kab1/packages/container/package/cloudml-ops)

The image requires separately trained model artifacts.
It does not contain the training dataset or trained model.

### Remote CI/CD Verification

- Continuous Integration: passed.
- Docker Build and Integration: passed.
- Linux dependency installation verified.
- Automated training and container integration verified.
- Public GHCR image publishing verified.
- Anonymous registry manifest access verified.

### Local Quality Verification

    python -m ruff check src tests scripts
    python -m ruff format --check src tests scripts
    python -m pytest -q tests --cov=src --cov-fail-under=65

### Reproducible Training

    python scripts/download_dataset.py
    python -m src.data.validate
    python -m src.models.train

### Container Integration Tests

    docker compose up -d --wait
    python scripts/test_api_docker.py
    python scripts/test_mlflow_docker.py

Local verification results:

- 58 automated tests passed
- 70.02% source code coverage
- Nine API container integration checks passed
- MLflow tracking integration passed
- Dataset integrity verification passed

Both GitHub-hosted workflows completed successfully on Ubuntu 24.04.
Container publishing and anonymous registry access have been verified.


## Kubernetes Deployment

CloudML Ops supports local Kubernetes deployment using Docker Desktop.

### Infrastructure

| Component | Configuration |
| --- | --- |
| Namespace | cloudml-ops |
| FastAPI | 2 replicas |
| MLflow | 1 replica |
| API service | ClusterIP, port 8000 |
| MLflow service | ClusterIP, port 5000 |
| Model storage | 1 GiB persistent volume |
| MLflow storage | 5 GiB persistent volume |
| Storage class | hostpath |
| MLflow memory request | 2 GiB |
| MLflow memory limit | 3 GiB |

### Deployment Features

- Namespace isolation and centralized configuration
- Rolling API deployments
- Startup, readiness and liveness probes
- CPU and memory resource limits
- Non-root application containers
- Read-only model storage for inference
- Persistent MLflow database and artifact storage
- Kubernetes service discovery
- Automatic pod replacement


### Kubernetes Quick Start

Prerequisites: Docker Desktop with Kubernetes enabled,
Python dependencies installed, and sufficient cluster memory.

Generate the model and build the local container image:

    python scripts/download_dataset.py
    python -m src.data.validate
    python -m src.models.train
    docker compose build api

Confirm that the active Kubernetes context is docker-desktop:

    kubectl config current-context

For a fresh YAML-managed deployment:

    kubectl apply -f k8s/namespace.yaml
    kubectl apply -f k8s/storage.yaml
    kubectl apply -f k8s/configmap.yaml

Alternatively, provision the namespace and storage using
Terraform after reviewing its execution plan.
Do not manage these resources through both methods.

Populate the model persistent volume:

    kubectl apply -f k8s/model-loader.yaml
    kubectl wait --for=condition=Ready pod/cloudml-model-loader -n cloudml-ops --timeout=120s
    kubectl cp models/churn_model.joblib cloudml-ops/cloudml-model-loader:/app/models/churn_model.joblib
    kubectl cp models/metrics.json cloudml-ops/cloudml-model-loader:/app/models/metrics.json
    kubectl exec -n cloudml-ops cloudml-model-loader -- chmod 644 /app/models/churn_model.joblib /app/models/metrics.json
    kubectl delete pod cloudml-model-loader -n cloudml-ops

Deploy the application services:

    kubectl apply -f k8s/api-deployment.yaml
    kubectl apply -f k8s/api-service.yaml
    kubectl apply -f k8s/mlflow-deployment.yaml
    kubectl apply -f k8s/mlflow-service.yaml

Verify deployment readiness:

    kubectl rollout status deployment/cloudml-api -n cloudml-ops --timeout=300s
    kubectl rollout status deployment/cloudml-mlflow -n cloudml-ops --timeout=300s
    kubectl get deployments,pods,svc,pvc -n cloudml-ops

If Prometheus Operator is already installed and configured
with the matching release selector, enable monitoring:

    kubectl apply -f k8s/service-monitor.yaml

### Local Access

Run each port-forward command in a separate terminal:

    kubectl port-forward -n cloudml-ops svc/cloudml-api 8002:8000
    kubectl port-forward -n cloudml-ops svc/cloudml-mlflow 5002:5000

- FastAPI documentation: http://localhost:8002/docs
- MLflow dashboard: http://localhost:5002

### Kubernetes Verification

Verified on Docker Desktop Kubernetes:

- Two healthy FastAPI replicas
- Nine API integration checks passed
- Single and batch model predictions
- Consistent predictions across Docker and Kubernetes
- Internal service connectivity
- Automatic FastAPI pod replacement
- MLflow pod replacement and service recovery
- Experiment, metric, parameter and artifact persistence

MLflow initially exceeded its 1 GiB memory limit. Resource
diagnostics identified OOMKilled container terminations.
Increasing the limit to 3 GiB reduced observed utilization
to approximately 62.5 percent.

## Terraform Infrastructure as Code

Terraform manages the foundational Kubernetes infrastructure:

- Application namespace
- Model persistent volume claim
- MLflow persistent volume claim

Application deployments, services and configuration are managed
through Kubernetes manifests.

### Terraform Commands

    terraform -chdir=terraform init
    terraform -chdir=terraform fmt -check
    terraform -chdir=terraform validate
    terraform -chdir=terraform plan

### Import Existing Infrastructure

For infrastructure previously created using Kubernetes manifests:

    terraform -chdir=terraform import kubernetes_namespace_v1.cloudml cloudml-ops
    terraform -chdir=terraform import kubernetes_persistent_volume_claim_v1.models cloudml-ops/cloudml-models-pvc
    terraform -chdir=terraform import kubernetes_persistent_volume_claim_v1.mlflow cloudml-ops/cloudml-mlflow-pvc

### Infrastructure Verification

Terraform successfully imported the existing infrastructure.

Verified execution plan:

- Resources to add: 0
- Resources to change: 0
- Resources to destroy: 0
- Plan exit code: 0

The namespace and persistent volume claims include prevent_destroy
lifecycle protection.

Terraform configuration and the provider lock file are version
controlled. Local state and downloaded providers are excluded.

The namespace and storage YAML manifests are retained as an
alternative bootstrap method. Once imported, Terraform owns these
resources. Avoid managing them through both methods simultaneously.

The model-loader manifest is a temporary provisioning utility,
not a permanent application workload. Do not apply the entire
k8s directory indiscriminately.

### Current Infrastructure Limitations

- Local single-node Kubernetes environment
- Pod-level redundancy rather than node-level high availability
- SQLite-based MLflow tracking
- Local hostpath persistent storage
- Local Terraform state
- No public cloud deployment, authentication or TLS configuration


## Observability and Monitoring

CloudML Ops provides Prometheus instrumentation and a Grafana
dashboard for operational monitoring of the prediction service.

### Prometheus Metrics

| Metric | Type |
| --- | --- |
| cloudml_http_requests_total | Counter |
| cloudml_http_request_duration_seconds | Histogram |
| cloudml_predictions_total | Counter |
| cloudml_prediction_duration_seconds | Histogram |
| cloudml_prediction_errors_total | Counter |
| cloudml_model_ready | Gauge |

The FastAPI application exposes metrics through GET /metrics.
Metric scrapes are excluded from HTTP request statistics.
Prediction counters track individual customers, including batch
predictions. Customer information is not included in metric labels.

### Kubernetes Monitoring

The ServiceMonitor integrates with an existing Prometheus Operator
installation using the release label monitoring.

    kubectl apply -f k8s/service-monitor.yaml

Both API replicas are scraped independently every 15 seconds.

Access Prometheus and Grafana locally:

    kubectl port-forward -n monitoring svc/monitoring-kube-prometheus-prometheus 9091:9090

    kubectl port-forward -n monitoring svc/monitoring-grafana 3001:80

### Grafana Dashboard

Import monitoring/grafana/cloudml-dashboard.json into Grafana
and select the existing Prometheus data source.

The dashboard contains 10 panels covering:

- Healthy API replicas
- Model readiness
- HTTP request rate
- HTTP error rate
- Request throughput
- P95 HTTP request latency
- Customer prediction distribution
- P95 model inference latency
- HTTP errors by endpoint
- Model inference failures

### Live Traffic Validation

With the Kubernetes API port-forward running on port 8002:

    python scripts/generate_traffic.py

Measured synthetic traffic results:

| Metric | Result |
| --- | ---: |
| Total requests | 120 |
| Successful predictions | 108 |
| Intentional HTTP 422 responses | 12 |
| Churn predictions | 19 |
| No-churn predictions | 89 |
| Unexpected request failures | 0 |
| Healthy Prometheus targets | 2/2 |
| Ready model replicas | 2/2 |

### Monitoring Quality Assurance

- 58 automated tests passed.
- Overall statement coverage: 70.02%.
- API module statement coverage: 100%.
- Monitoring module statement coverage: 100%.
- All nine Docker API integration checks passed.
- Grafana visualization verified against live Kubernetes metrics.

### Limitations

Monitoring measures operational performance and prediction
distribution, not live model accuracy or data drift.
Traffic validation uses synthetic customers and is not a
production load benchmark.

The Kubernetes monitoring integration requires an existing
Prometheus Operator and Grafana installation.

The deployment is validated locally on Docker Desktop Kubernetes.
Production cloud deployment, authentication, TLS and alerting
policies are outside the current implementation.


## Platform Demonstration

The following screenshots demonstrate the locally validated
CloudML Ops platform.

### MLflow Experiment Tracking

Model evaluation metrics, cross-validation results and
training/testing dataset statistics.

![MLflow Experiment Tracking](docs/images/mlflow-experiments.png)

### Grafana Observability Dashboard

Live Kubernetes monitoring, API throughput, prediction
distribution, inference latency and validation errors.

![Grafana Observability](docs/images/grafana-dashboard.png)

The HTTP error rate includes intentional validation errors
generated during synthetic traffic testing.

### FastAPI Interactive Documentation

REST endpoints for single and batch predictions, health
checks, model readiness, metadata and Prometheus metrics.

![FastAPI Swagger UI](docs/images/fastapi-swagger.png)

### Kubernetes Infrastructure

Two healthy API replicas, one MLflow replica, internal
services and bound persistent volume claims.

![Kubernetes Workloads](docs/images/kubernetes-workloads.png)

All screenshots were captured from the actual local deployment.

