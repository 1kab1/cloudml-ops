import mlflow
from mlflow.tracking import MlflowClient

TRACKING_URI = "http://127.0.0.1:5001"

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment("docker-integration-test")

with mlflow.start_run(run_name="docker-persistence-check") as run:
    mlflow.log_param("environment", "docker")
    mlflow.log_param("platform", "linux")
    mlflow.log_metric("integration_check", 1.0)

    mlflow.log_dict(
        {
            "service": "cloudml-ops",
            "environment": "docker",
            "status": "passed",
        },
        "integration_report.json",
    )

    run_id = run.info.run_id

client = MlflowClient()
saved_run = client.get_run(run_id)
artifacts = client.list_artifacts(run_id)

assert saved_run.info.status == "FINISHED"
assert saved_run.data.metrics["integration_check"] == 1.0
assert any(
    artifact.path == "integration_report.json"
    for artifact in artifacts
)

print("Tracking URI:", TRACKING_URI)
print("Run ID:", run_id)
print("Run status:", saved_run.info.status)
print("Metrics:", saved_run.data.metrics)
print("Artifacts:", [artifact.path for artifact in artifacts])
print("MLflow integration test: PASSED")
