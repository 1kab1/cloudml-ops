# CloudML Ops

An end-to-end cloud-native MLOps platform for customer churn prediction.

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
- [ ] Data preprocessing
- [ ] Model training and evaluation
- [ ] MLflow experiment tracking
- [ ] FastAPI model serving
- [ ] Docker containerization
- [ ] GitHub Actions CI/CD
- [ ] Kubernetes deployment
- [ ] Terraform infrastructure
- [ ] Prometheus and Grafana monitoring
- [ ] Integration testing
- [ ] Version 1.0.0 release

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

Under active development. Technologies listed in the stack include
planned integrations that have not yet been implemented.
