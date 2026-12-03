import os
import re
import string
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
import dagshub
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
from sklearn.pipeline import Pipeline
from sklearn.base import clone

import warnings

MLFLOW_TRACKING_URI="https://dagshub.com/Preetam-b/MLOPS-PROJECT.mlflow"
dagshub.init(repo_owner="Preetam-b",repo_name="MLOPS-PROJECT",mlflow=True)
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment("Logistic Regression Hyperparameter Tuning")
LEMMATIZER=WordNetLemmatizer()
STOP_WORDS=set(stopwords.words("english"))-{"no","not","nor"}

def preprocess_text(text):
    try:
       text=text.lower()
       text=re.sub(r'<.*?>',' ',text)
       text=re.sub(r'https?://\S+|www\.\S+',' ',text)
       text=re.sub(r'\d+','',text)
       text=re.sub(f"[{re.escape(string.punctuation)}]"," ",text)
       words=([LEMMATIZER.lemmatize(word) for word in text.split() if word not in STOP_WORDS])
       return " ".join(words)
    except Exception as e:
        print(f"Preprocessing failed for a review : {e}")
        return ""

def load_and_prepare_data(filepath):
    try:
        df=pd.read_csv(filepath)
        df=df[df['sentiment'].isin(["positive","negative"])].copy()
        df['review']=df['review'].astype(str).apply(preprocess_text)
        df['sentiment']=df['sentiment'].map({"negative":0,"positive":1})
        return train_test_split(
            df['review'],df['sentiment'],test_size=0.2,random_state=42,stratify=df['sentiment']
        )
    except FileNotFoundError:
        print(f"{filepath} not found.Run the project root or fix the path.")
        raise
    except Exception as e:
        print(f"Error loading data : {e}")
        raise
       

def train_and_log_model(X_train, X_test, y_train, y_test):
    try:
        pipe = Pipeline([
            ("vec", CountVectorizer()),
            ("clf", LogisticRegression(max_iter=1000)),
        ])
        param_grid = {
            "clf__C": [0.1, 1, 10],
            "clf__penalty": ["l1", "l2"],
            "clf__solver": ["liblinear"],
        }

        with mlflow.start_run():
            grid_search = GridSearchCV(pipe, param_grid, cv=5, scoring='f1', n_jobs=-1)
            grid_search.fit(X_train, y_train)

            
            for params, mean_score, std_score in zip(
                grid_search.cv_results_["params"],
                grid_search.cv_results_["mean_test_score"],
                grid_search.cv_results_["std_test_score"],
            ):
                with mlflow.start_run(run_name=f"LR with params: {params}", nested=True):
                    try:
                        model = clone(pipe).set_params(**params)
                        model.fit(X_train, y_train)
                        y_pred = model.predict(X_test)

                        metrics = {
                            "accuracy": accuracy_score(y_test, y_pred),
                            "precision": precision_score(y_test, y_pred),
                            "recall": recall_score(y_test, y_pred),
                            "f1": f1_score(y_test, y_pred),
                            "mean_cv_score": mean_score,
                            "std_cv_score": std_score,
                        }
                        mlflow.log_params(params)
                        mlflow.log_metrics(metrics)

                        print(f"Params: {params} | Accuracy: {metrics['accuracy']:.4f} | f1: {metrics['f1']:.4f}")
                    except Exception as e:
                        print(f"Error for params {params}: {e}")
                        mlflow.log_param("error", str(e)[:250])

            
            best_params = grid_search.best_params_
            best_model = grid_search.best_estimator_
            best_f1 = grid_search.best_score_

            mlflow.log_params(best_params)
            mlflow.log_metric("best_cv_f1_score", best_f1)
            mlflow.sklearn.log_model(best_model, name="model")

            print(f"\nBest Params: {best_params} | Best CV F1 Score: {best_f1:.4f}")

    except Exception as e:
        print(f"Error during training: {e}")
        raise


if __name__=="__main__":
    try:
        (X_train,X_test,y_train,y_test)=load_and_prepare_data("data.csv")
        train_and_log_model(X_train,X_test,y_train,y_test)
    except Exception as e:
        print(f"Script failed  : {e}")
