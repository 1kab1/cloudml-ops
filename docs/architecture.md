# CloudML Ops Architecture

## System Overview

An end-to-end customer churn prediction platform combining
machine learning, model serving, containerization, CI/CD,
infrastructure as code and operational monitoring.

## Architecture

```mermaid
flowchart TD
    A[Telco Customer Dataset] --> B[Data Validation]
    B --> C[Preprocessing Pipeline]
    C --> D[Model Training and Cross Validation]
    D --> E[MLflow Experiment Tracking]
    D --> F[Selected Model Artifacts]
    F --> G[FastAPI Prediction Service]
    H[Client Requests] --> G
    G --> I[Churn Predictions]
    G --> J[Prometheus Metrics]
    J --> K[Grafana Dashboard]
    L[GitHub Actions] --> M[Quality Gates and Tests]
    M --> N[Docker Build and Integration]
    N --> O[GitHub Container Registry]
    P[Local Kubernetes Deployment] --> G
    P --> E
    Q[Terraform] --> R[Namespace and Persistent Storage]
    R --> P
```

## Architectural Decisions

| Technology | Purpose |
| --- | --- |
| Scikit-learn | Model training and preprocessing |
| MLflow | Experiment and artifact tracking |
| FastAPI | Validated REST inference |
| Docker | Reproducible runtime |
| Kubernetes | Replica management and recovery |
| Terraform | Declarative infrastructure |
| GitHub Actions | Automated quality gates |
| Prometheus | Operational metrics |
| Grafana | Monitoring dashboards |

## Deployment Boundaries

Kubernetes deployment is performed locally on Docker Desktop.
GitHub Actions is configured to build, test and publish images.

Model artifacts are generated separately and mounted into
the prediction service.

## Production Considerations

Future improvements include managed storage, authentication,
TLS, alerting, model drift detection and automated model promotion.
