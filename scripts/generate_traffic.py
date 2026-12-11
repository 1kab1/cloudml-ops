import random
import time

import httpx
from test_api_docker import CUSTOMER

BASE_URL = "http://127.0.0.1:8002"

random.seed(42)

counts = {
    "successful_requests": 0,
    "validation_errors": 0,
    "churn": 0,
    "no_churn": 0,
}

with httpx.Client(timeout=15) as client:
    for i in range(120):
        customer = CUSTOMER.copy()

        customer["tenure"] = random.randint(1, 72)
        customer["MonthlyCharges"] = round(random.uniform(20, 120), 2)
        customer["TotalCharges"] = round(
            customer["tenure"] * customer["MonthlyCharges"], 2
        )
        customer["Contract"] = random.choice(["Month-to-month", "One year", "Two year"])

        if i % 10 == 0:
            customer["tenure"] = -5

        response = client.post(
            f"{BASE_URL}/predict",
            json=customer,
        )

        if response.status_code == 200:
            counts["successful_requests"] += 1

            label = "churn" if response.json()["prediction"] == 1 else "no_churn"

            counts[label] += 1

        elif response.status_code == 422:
            counts["validation_errors"] += 1

        else:
            response.raise_for_status()

        if (i + 1) % 20 == 0:
            print(f"Progress: {i + 1}/120 requests")

        time.sleep(0.5)

print("\nTraffic generation results:")

for name, value in counts.items():
    print(f"{name}: {value}")

assert counts["successful_requests"] == 108
assert counts["validation_errors"] == 12

print("\nTraffic generation: PASSED")
