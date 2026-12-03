import json
import mlflow
import logging
from src.logger import logging
import sys
import os
import dagshub
import pickle
import pandas as pd
import numpy as np

mlflow.set_tracking_uri('https://dagshub.com/Preetam-b/MLOPS-PROJECT.mlflow')
dagshub.init(repo_owner='Preetam-b',repo_name='MLOPS-Project',mlflow=True)

def load_model_info(file_path:str):
    try:
        with open(file_path,'r') as file:
            model_info=json.load(file)
        logging.info('Model loaded from %s',file_path)
        return model_info
    except FileNotFoundError:
        logging.error('File not found: %s',file_path)
        raise
    except Exception as e:
        logging.error('Unexpected error happened while loading the model')
        raise

def register_model(model_name:str,model_info:dict):
    try:
        model_uri=model_info['model_path']

        model_version=mlflow.register_model(model_uri,model_name)

        client=mlflow.tracking.MlflowClient()
        client.set_registered_model_alias(
            name=model_name,
            version=model_version.version,
            alias="Staging"
        )
        logging.debug(f"Model {model_name} version {model_version.version} registered and transitioned to staging0")
    except Exception as e:
        logging.error("Error during model registration: %s",e)
        raise

def main():
    try:
       model_info_path='reports/experiment_info.json'
       model_info=load_model_info(model_info_path)

       model_name="my_model"
       register_model(model_name,model_info)
    except Exception as e:
        logging.error("Failed to complete the model registration process : %s",e)
        print(f"Error: {e}")
        sys.exit(1)

if __name__=="__main__":
    main()