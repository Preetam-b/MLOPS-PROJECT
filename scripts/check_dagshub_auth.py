import os
import sys
import requests

URL = "https://dagshub.com/Preetam-b/MLOPS-PROJECT.mlflow/api/2.0/mlflow/experiments/search"


def main():
    try:
        token = os.getenv("DAGSHUB_TOKEN", "").strip()
        if not token:
            print("DAGSHUB_TOKEN is not set in this terminal")
            sys.exit(1)

        print(f"Token length: {len(token)} characters")
        r = requests.post(URL, json={"max_results": 1}, auth=(token, token), timeout=30)

        if r.status_code == 200:
            print("SUCCESS: token accepted by DagsHub")
        elif r.status_code == 401:
            print("FAILED (401): DagsHub rejected this token")
            sys.exit(1)
        else:
            print(f"Unexpected status {r.status_code}: {r.text[:200]}")
            sys.exit(1)
    except Exception as e:
        print(f"Check failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()