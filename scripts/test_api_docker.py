import math
import os

import httpx

BASE_URL = os.getenv("API_URL", "http://127.0.0.1:8001")

CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 95.50,
    "TotalCharges": 191.00,
}


def run_integration_tests():
    with httpx.Client(base_url=BASE_URL, timeout=30) as client:
        response = client.get("/health")
        response.raise_for_status()
        assert response.json()["status"] == "healthy"
        print("Health endpoint: PASSED")

        response = client.get("/ready")
        response.raise_for_status()
        assert response.json()["model_loaded"] is True
        print("Readiness endpoint: PASSED")

        response = client.get("/model/info")
        response.raise_for_status()
        model_info = response.json()
        assert model_info["model_loaded"] is True
        print("Model information: PASSED")

        response = client.post("/predict", json=CUSTOMER)
        response.raise_for_status()
        prediction = response.json()

        assert prediction["prediction"] in (0, 1)
        assert 0 <= prediction["churn_probability"] <= 1
        assert prediction["model_name"] == model_info["model_name"]

        print("Single prediction: PASSED")
        print("Prediction result:", prediction)

        response = client.post(
            "/predict/batch",
            json={"customers": [CUSTOMER, CUSTOMER]},
        )
        response.raise_for_status()
        batch = response.json()

        assert batch["count"] == 2
        assert len(batch["predictions"]) == 2
        print("Batch prediction: PASSED")

        for item in batch["predictions"]:
            assert item["prediction"] == prediction["prediction"]
            assert math.isclose(
                item["churn_probability"],
                prediction["churn_probability"],
                abs_tol=1e-10,
            )

        print("Single/batch consistency: PASSED")

        invalid_customer = {**CUSTOMER, "tenure": -5}
        response = client.post("/predict", json=invalid_customer)
        assert response.status_code == 422
        print("Invalid input rejection: PASSED")

        response = client.post("/predict/batch", json={"customers": []})
        assert response.status_code == 422
        print("Empty batch rejection: PASSED")

        response = client.get("/openapi.json")
        response.raise_for_status()
        assert "/predict" in response.json()["paths"]
        print("OpenAPI schema: PASSED")

    print("\nAll 9 container integration checks PASSED")


if __name__ == "__main__":
    run_integration_tests()
