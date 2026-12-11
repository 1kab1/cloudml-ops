import hashlib
from pathlib import Path
from urllib.request import urlopen

DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/"
    "telco-customer-churn-on-icp4d/master/data/"
    "Telco-Customer-Churn.csv"
)

DATASET_PATH = Path("data/raw/telco_churn.csv")

EXPECTED_SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"


def download_dataset():
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)

    if DATASET_PATH.exists():
        content = DATASET_PATH.read_bytes()
    else:
        with urlopen(DATASET_URL, timeout=60) as response:
            content = response.read()

    checksum = hashlib.sha256(content).hexdigest()

    if checksum != EXPECTED_SHA256:
        raise ValueError(f"Dataset checksum mismatch: {checksum}")

    DATASET_PATH.write_bytes(content)

    print(f"Dataset: {DATASET_PATH}")
    print(f"Size: {len(content):,} bytes")
    print(f"SHA-256: {checksum}")
    print("Dataset integrity: PASSED")


if __name__ == "__main__":
    download_dataset()
