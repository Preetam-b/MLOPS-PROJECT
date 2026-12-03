import json
import sys
import os
import time

import mlflow
import dagshub
from src.logger import logging

REPO_OWNER='Preetam-b'
REPO_NAME='MLOPS-Project'
TRACKING_URI='https://dagshub.com/Preetam-b/MLOPS-PROJECT.mlflow'
MODEL_NAME="my_model"
MODEL_ALIAS="Staging"
INFO_PATH='reports/experiment_info.json'

def with_retries(func,*args,retries=3,wait_seconds=15,**kwargs):
    last_error=None
    for attempt in range(1,retries+1):
        try:
            return func(*args,**kwargs)
        except Exception as e:
            last_error=e
            logging.warning('Attempt %s/%s failed: %s',attempt,retries,e)
            if attempt<retries:
                time.sleep(wait_seconds)
    raise last_error

def setup_tracking()->None:
    try:
        token=os.getenv("DAGSHUB_TOKEN")
        if token:
            os.environ["MLFLOW_TRACKING_USERNAME"]=token
            os.environ["MLFLOW_TRACKING_PASSWORD"]=token
            mlflow.set_tracking_uri(TRACKING_URI)
            logging.info("MLflow tracking configured from DAGSHUB_TOKEN")
        else:
            with_retries(dagshub.init,repo_owner=REPO_OWNER,repo_name=REPO_NAME,mlflow=True,
                         retries=5,wait_seconds=15)
            mlflow.set_tracking_uri(TRACKING_URI)
    except Exception as e:
        logging.error("Could not set up MLflow tracking: %s",e)
        raise

def load_model_info(file_path:str)->dict:
    try:
        with open(file_path,'r') as file:
            model_info=json.load(file)
        logging.info('Model info loaded from %s',file_path)
        return model_info
    except FileNotFoundError:
        logging.error('File not found: %s',file_path)
        raise
    except Exception as e:
        logging.error('Unexpected error while loading the model info: %s',e)
        raise

def register_model(model_name:str,model_info:dict)->None:
    try:
        model_uri=model_info.get('model_path')
        if not model_info.get('run_id') or not model_uri:
            raise ValueError(
                "No MLflow model was recorded by the evaluation stage. "
                "Run: dvc repro --single-item -f model_evaluation"
            )

        model_version=with_retries(mlflow.register_model,model_uri,model_name,
                                   retries=3,wait_seconds=20)

        client=mlflow.tracking.MlflowClient()
        with_retries(
            client.set_registered_model_alias,
            name=model_name,
            alias=MODEL_ALIAS,
            version=model_version.version,
            retries=3,wait_seconds=20
        )
        logging.info("Model %s version %s registered with alias %s",
                     model_name,model_version.version,MODEL_ALIAS)
    except Exception as e:
        logging.error("Error during model registration: %s",e)
        raise

def main():
    try:
        model_info=load_model_info(INFO_PATH)
        setup_tracking()
        register_model(MODEL_NAME,model_info)
    except Exception as e:
        logging.error("Failed to complete the model registration process : %s",e)
        print(f"Error: {e}")
        sys.exit(1)

if __name__=="__main__":
    main()