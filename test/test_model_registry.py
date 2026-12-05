import os
import sys
import pickle
import unittest

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score

ROOT_DIR=os.path.abspath(os.path.join(os.path.dirname(__file__),".."))
sys.path.insert(0,os.path.join(ROOT_DIR,"app"))

from preprocessing_utility import preprocess_text

REPO_OWNER="Preetam-b"
REPO_NAME="MLOPS-PROJECT"
MODEL_NAME="my_model"
MODEL_ALIAS="Staging"

VECTORIZER_PATH=os.path.join(ROOT_DIR,"models","vectorizer.pkl")
HOLDOUT_PATH=os.path.join(ROOT_DIR,"data","processed","test_bow.csv")

MIN_ACCURACY=0.85
MIN_PRECISION=0.85
MIN_RECALL=0.85
MIN_F1=0.85

class TestRegisteredModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            token=os.getenv("DAGSHUB_TOKEN","").strip()
            if not token:
                if os.getenv("CI"):
                    raise EnvironmentError("Dagshub Token is not set in CI")
                raise unittest.SkipTest("DAGSHUB_TOKEN not set; skipping registry tests locally.")
            os.environ["MLFLOW_TRACKING_USERNAME"]=token
            os.environ["MLFLOW_TRACKING_PASSWORD"]=token
            mlflow.set_tracking_uri(f"https://dagshub.com/{REPO_OWNER}/{REPO_NAME}.mlflow")

            cls.model=mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}")

            with open(VECTORIZER_PATH,"rb") as f:
                cls.vectorizer=pickle.load(f)
            cls.holdout=pd.read_csv(HOLDOUT_PATH)
        except unittest.SkipTest as e:
            raise
        except Exception as e:
            raise RuntimeError(f"Test Setup failed: {e}") from e

    def test_model_loaded_properly(self):
        self.assertIsNotNone(self.model)

    def test_model_signature(self):
        cleaned=preprocess_text("hi how are you")
        features=self.vectorizer.transform([cleaned]).toarray()

        prediction=self.model.predict(features)

        self.assertEqual(features.shape[1],len(self.vectorizer.get_feature_names_out()))
        self.assertEqual(features.shape[1],self.model.coef_.shape[1])
        self.assertEqual(len(prediction),features.shape[0])
        self.assertEqual(len(prediction.shape),1)

    def test_holdout_matches_vectorizer(self):
        n_features=len(self.vectorizer.get_feature_names_out())
        self.assertEqual(self.holdout.shape[1]-1,n_features)

    def test_model_performance(self):
        X=self.holdout.iloc[:,0:-1]
        y=self.holdout.iloc[:,-1]
        self.assertTrue(set(y.unique()).issubset({0,1}),"Last column should be the 0/1 label")

        y_pred=self.model.predict(X)

        accuracy=accuracy_score(y,y_pred)
        precision=precision_score(y,y_pred)
        recall=recall_score(y,y_pred)
        f1=f1_score(y,y_pred)

        self.assertGreaterEqual(accuracy,MIN_ACCURACY,f"Accuracy {accuracy:.4f} below {MIN_ACCURACY}")
        self.assertGreaterEqual(precision,MIN_PRECISION,f"Precision {precision:.4f} below {MIN_PRECISION}")
        self.assertGreaterEqual(recall,MIN_RECALL,f"Recall {recall:.4f} below {MIN_RECALL}")
        self.assertGreaterEqual(f1,MIN_F1,f"F1 {f1:.4f} below {MIN_F1}")

if __name__=="__main__":
    unittest.main()