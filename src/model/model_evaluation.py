import os
import sys
import json
import time
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score
import mlflow
import mlflow.sklearn
import dagshub
from src.logger import logging

REPO_OWNER='Preetam-b'
REPO_NAME='MLOPS-Project'
TRACKING_URI='https://dagshub.com/Preetam-b/MLOPS-PROJECT.mlflow'
EXPERIMENT_NAME="my-dvc-pipeline"
INFO_PATH="reports/experiment_info.json"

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

def load_model(file_path:str):
    try:
        with open(file_path,'rb') as file:
            model=pickle.load(file)
        logging.info('Model loaded from %s',file_path)
        return model
    except FileNotFoundError:
        logging.error('File not Found: %s',file_path)
        raise
    except Exception as e:
        logging.error('Unexpected error occured while loading the model:  %s',e)
        raise

def load_data(file_path:str)->pd.DataFrame:
    try:
        df=pd.read_csv(file_path)
        logging.info('Data loaded from %s',file_path)
        return df
    except pd.errors.ParserError as e:
        logging.error('Failed to parse the csv file: %s',e)
        raise
    except Exception as e:
        logging.error('Unexpected error occured while loading the data:  %s',e)
        raise

def evaluate_model(clf,X_test:np.ndarray,y_test:np.ndarray)->dict:
    try:
        y_pred=clf.predict(X_test)
        y_pred_proba=clf.predict_proba(X_test)[:,1]

        metrics_dict={
            'accuracy':accuracy_score(y_test,y_pred),
            'precision':precision_score(y_test,y_pred),
            'recall':recall_score(y_test,y_pred),
            'f1_score':f1_score(y_test,y_pred),
            'roc_auc_score':roc_auc_score(y_test,y_pred_proba)
        }
        logging.info("Model evaluation metrics calculated")
        return metrics_dict
    except Exception as e:
        logging.error('Error during model evaluation:  %s',e)
        raise

def save_metrics(metrics:dict,file_path:str)->None:
    try:
        with open(file_path,'w') as file:
            json.dump(metrics,file,indent=4)
        logging.info('Metrics saved to %s',file_path)
    except Exception as e:
        logging.error('Error during saving the metrics : %s',e)
        raise

def save_model_info(run_id,model_path,file_path:str)->None:
    try:
        model_info={'run_id':run_id,'model_path':model_path}
        os.makedirs('reports',exist_ok=True)
        with open(file_path,'w') as file:
            json.dump(model_info,file,indent=4)
        logging.debug('Model info. saved to %s',file_path)
    except Exception as e:
        logging.error("Error occured while saving the model info: %s",e)
        raise

def setup_tracking()->bool:
    """Configure MLflow/DagsHub. Returns False if it could not be set up."""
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
        return True
    except Exception as e:
        logging.warning("Could not set up MLflow tracking: %s",e)
        return False

def log_to_mlflow(clf,metrics:dict):
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run() as run:
        for metric_name,metric_value in metrics.items():
            mlflow.log_metric(metric_name,metric_value)

        if hasattr(clf,'get_params'):
            for param_name,param_value in clf.get_params().items():
                mlflow.log_param(param_name,param_value)

        model_info=mlflow.sklearn.log_model(clf,name="model")
        mlflow.log_artifact('reports/metrics.json')
        return run.info.run_id,model_info.model_uri

def main():
    try:
        os.makedirs('reports',exist_ok=True)

        clf=load_model('./models/model.pkl')
        test_data=load_data('./data/processed/test_bow.csv')

        X_test=test_data.iloc[:,:-1].values
        y_test=test_data.iloc[:,-1].values

        metrics=evaluate_model(clf,X_test,y_test)
        save_metrics(metrics,'reports/metrics.json')

        # DVC expects this output to exist even if MLflow is unreachable
        save_model_info(None,None,INFO_PATH)

        if setup_tracking():
            try:
                run_id,model_uri=with_retries(log_to_mlflow,clf,metrics,retries=3,wait_seconds=30)
                save_model_info(run_id,model_uri,INFO_PATH)
                logging.info("Logged to MLflow (run %s)",run_id)
            except Exception as e:
                logging.warning("MLflow logging failed; metrics saved locally only: %s",e)
        else:
            logging.warning("Skipping MLflow logging; metrics saved locally only")
    except Exception as e:
        logging.error("Failed to complete the model evaluation process :  %s",e)
        print(f"Error : {e}")
        sys.exit(1)

if __name__=="__main__":
    main()