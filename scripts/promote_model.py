import os
import mlflow
import  sys
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

REPO_OWNER="Preetam-b"
REPO_NAME="MLOPS-PROJECT"
MODEL_NAME="my_model"
SOURCE_ALIAS="Staging"
TARGET_ALIAS="Production"

def promote_model():
    try:
       token=os.getenv("DAGSHUB_TOKEN","").strip()
       if not token:
           raise EnvironmentError("DAGSHUB_TOKEN environment variable is not set.")

       os.environ["MLFLOW_TRACKING_USERNAME"]=token
       os.environ["MLFLOW_TRACKING_PASSWORD"]=token

       mlflow.set_tracking_uri(f"https://dagshub.com/{REPO_OWNER}/{REPO_NAME}.mlflow")
       client=mlflow.MlflowClient()

       staging=client.get_model_version_by_alias(MODEL_NAME,SOURCE_ALIAS)

       try:
           current=client.get_model_version_by_alias(MODEL_NAME,TARGET_ALIAS)
       except MlflowException:
           current=None

       if current is not None and current.version == staging.version:
           print(f"Version {staging.version} is already in {TARGET_ALIAS}")
           return

       if current is not None:
           client.set_registered_model_alias(MODEL_NAME,"Archived",current.version)
           print(f"Version {current.version} marked Archived.")

       client.set_registered_model_alias(MODEL_NAME,TARGET_ALIAS,staging.version)
       print(f"Version {staging.version} promoted to {TARGET_ALIAS}.")
    except Exception as e:
        print(f"Promotion failed: {e}")
        sys.exit(1)

if __name__== "__main__":
    promote_model()