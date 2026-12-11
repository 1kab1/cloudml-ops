import json
import sys
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

TRACKING_URI = "http://127.0.0.1:5002"
EXPERIMENT_NAME = "kubernetes-integration-test"
RUN_ID_FILE = Path("models/k8s_test_run_id.txt")


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()

    if "--verify" not in sys.argv:
        mlflow.set_experiment(EXPERIMENT_NAME)

        with mlflow.start_run(run_name="kubernetes-persistence-check") as run:
            mlflow.log_param("environment", "kubernetes")
            mlflow.log_param("platform", "docker-desktop")
            mlflow.log_metric("integration_check", 1.0)

            mlflow.log_dict(
                {
                    "service": "cloudml-ops",
                    "environment": "kubernetes",
                    "status": "passed",
                },
                "integration_report.json",
            )

            run_id = run.info.run_id

        RUN_ID_FILE.write_text(run_id, encoding="utf-8")
        print(f"Created run: {run_id}")
    else:
        run_id = RUN_ID_FILE.read_text(encoding="utf-8").strip()

    run = client.get_run(run_id)

    assert run.info.status == "FINISHED"
    assert run.data.metrics["integration_check"] == 1.0
    assert run.data.params["environment"] == "kubernetes"

    artifact_path = client.download_artifacts(run_id, "integration_report.json")

    report = json.loads(Path(artifact_path).read_text(encoding="utf-8"))

    assert report["status"] == "passed"
    assert report["environment"] == "kubernetes"

    print(f"Run ID: {run_id}")
    print("Experiment tracking: PASSED")
    print("Metric retrieval: PASSED")
    print("Parameter retrieval: PASSED")
    print("Artifact retrieval: PASSED")
    print("All Kubernetes MLflow checks PASSED")


if __name__ == "__main__":
    main()
