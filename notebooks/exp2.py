import setuptools
import os 
import re
import string
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import dagshub
from sklearn.feature_extraction.text import CountVectorizer,TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from xgboost import XGBClassifier
from sklearn.ensemble import GradientBoostingClassifier,RandomForestClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import scipy.sparse
import logging
import warnings
from sklearn.pipeline import Pipeline
import traceback

CONFIG={
    "data_path":"data.csv",
    "test_size":0.2,
     "mlflow_tracking_uri":"https://dagshub.com/Preetam-b/MLOPS-PROJECT.mlflow",
     "dagshub_repo_owner":"Preetam-b",
     "dagshub_repo_name":"MLOPS-Project",
     "experiment_name":"BOW vs TfIdf"
}
mlflow.set_tracking_uri(CONFIG["mlflow_tracking_uri"])
dagshub.init(repo_owner=CONFIG["dagshub_repo_owner"],repo_name=CONFIG["dagshub_repo_name"],mlflow=True)
mlflow.set_experiment(CONFIG["experiment_name"])
LEMMATIZER=WordNetLemmatizer()
STOP_WORDS=set(stopwords.words("english"))-{"no","not","nor"}
def lemmatization(text):
    return " ".join([LEMMATIZER.lemmatize(word) for word in text.split()])

def remove_stop_words(text):
    return " ".join([word for word in text.split() if word not in STOP_WORDS])

def removing_numbers(text):
    return ''.join([char for char in text if not char.isdigit()])

def lower_case(text):
    return text.lower()

def removing_punctuation(text):
    return re.sub(f"[{re.escape(string.punctuation)}]",' ',text)

def removing_urls(text):
    return re.sub(r'https?://\S+','',text)

def removing_html(text):
    return re.sub(r'<.*?>',' ',text)

def normalize_text(df):
    try:
        df['review']=df['review'].apply(lower_case)
        df['review']=df['review'].apply(removing_html)
        df['review']=df['review'].apply(removing_urls)
        df['review']=df['review'].apply(removing_numbers)
        df['review']=df['review'].apply(removing_punctuation)
        df['review']=df['review'].apply(remove_stop_words)
        df['review']=df['review'].apply(lemmatization)
        return df
    except Exception as e:
        print(f"Error during test normalization : {e}")
        raise

def load_data(file_path):
    try:
        df=pd.read_csv(file_path)
        df=normalize_text(df)
        df=df[df['sentiment'].isin(['positive','negative'])].copy()
        df['sentiment']=df['sentiment'].map({'negative':0,'positive':1})
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        raise

VECTORIZERS={
    'BOW':CountVectorizer,
    'TF-IDF':TfidfVectorizer
}
ALGORITHMS={
    'LogisticRegression':LogisticRegression,
    'MultinomialNB':MultinomialNB,
    "XGBoost":XGBClassifier,
    "RandomForest":RandomForestClassifier,
    "GradientBoosting":GradientBoostingClassifier
}

def train_and_evaluate(df):
    try:
        X_train,X_test,y_train,y_test=train_test_split(
            df['review'],df['sentiment'],test_size=CONFIG["test_size"],random_state=42,stratify=df['sentiment']
        )
    except Exception as e:
        print(f"Error splitting data : {e}")
        raise
    with mlflow.start_run(run_name="All Experiments") as parent_run:
        for algo_name,algo_cls in ALGORITHMS.items():
            for vec_name,vec_cls in VECTORIZERS.items():
                with mlflow.start_run(run_name=f"{algo_name} with {vec_name}",nested=True) as child_run:
                    try:
                        pipe=Pipeline([("vec",vec_cls()),("clf",algo_cls())])
                        mlflow.log_params({
                            "vectorizer":vec_name,
                            "algorithm":algo_name,
                            "test_size":CONFIG["test_size"]
                        })
                        pipe.fit(X_train,y_train)
                        log_model_params(algo_name,pipe.named_steps["clf"])
                        y_pred=pipe.predict(X_test)
                        metrics={
                            "accuracy":accuracy_score(y_test,y_pred),
                            "precision":precision_score(y_test,y_pred),
                            "recall":recall_score(y_test,y_pred),
                            "f1":f1_score(y_test,y_pred)
                        }
                        mlflow.log_metrics(metrics)
                        mlflow.sklearn.log_model(
                            pipe,name="model",serialization_format="cloudpickle"
                        )
                        print(f"\nAlgorithm: {algo_name}, Vectorizer: {vec_name}")
                        print(f"metrics: {metrics}")

                    except Exception as e:
                        traceback.print_exc()
                        print(f"Error in training {algo_name} with {vec_name}: {e}")
                        mlflow.log_param("error",str(e))


def log_model_params(algo_name,model):
    params_to_log={}
    if algo_name=='LogisticRegression':
        params_to_log["C"]=model.C
    elif algo_name=='MultinomialNB':
        params_to_log["alpha"]=model.alpha
    elif algo_name=='XGBoost':
        params_to_log["n_estimators"]=model.n_estimators
        params_to_log["learning_rate"]=model.learning_rate
    elif algo_name=='RandomForest':
        params_to_log["n_estimators"]=model.n_estimators
        params_to_log["max_depth"]=model.max_depth
    elif algo_name=='GradientBoosting':
        params_to_log["n_estimators"]=model.n_estimators
        params_to_log["learning_rate"]=model.learning_rate
        params_to_log["max_depth"]=model.max_depth

    mlflow.log_params(params_to_log)

if __name__=="__main__":
    df=load_data(CONFIG["data_path"])
    train_and_evaluate(df)


