import os
import sys
import time
import pickle
import logging

APP_DIR=os.path.abspath(os.path.dirname(__file__))
ROOT_DIR=os.path.abspath(os.path.join(APP_DIR,".."))
if APP_DIR not in sys.path:
    sys.path.insert(0,APP_DIR)

import streamlit as st
from prometheus_client import Counter,Histogram,start_http_server

from preprocessing_utility import preprocess_text

logger=logging.getLogger("sentiment_app")
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler=logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    ))
    logger.addHandler(handler)

MODEL_SOURCE=os.getenv("MODEL_SOURCE","local")
MODEL_PATH=os.getenv("MODEL_PATH",os.path.join(ROOT_DIR,"models","model.pkl"))
VECTORIZER_PATH=os.getenv(
    "VECTORIZER_PATH",os.path.join(ROOT_DIR,"models","vectorizer.pkl")
)
METRICS_PORT=int(os.getenv("METRICS_PORT","8000"))
UNCERTAIN_THRESHOLD=float(os.getenv("UNCERTAIN_THRESHOLD","0.6"))
REGISTERED_MODEL_NAME=os.getenv("REGISTERED_MODEL_NAME","my_model")
MODEL_ALIAS=os.getenv("MODEL_ALIAS","Staging")
DAGSHUB_REPO_OWNER=os.getenv("DAGSHUB_REPO_OWNER","")
DAGSHUB_REPO_NAME=os.getenv("DAGSHUB_REPO_NAME","")

def load_model_from_registry():
    try:
        import mlflow
        import mlflow.sklearn

        token=os.getenv("DAGSHUB_TOKEN")
        if not token:
            raise EnvironmentError("DAGSHUB_TOKEN environment variable is not set")
        if not (DAGSHUB_REPO_OWNER and DAGSHUB_REPO_NAME):
            raise EnvironmentError("DAGSHUB_REPO_OWNER/DAGSHUB_REPO_NAME not set")
        os.environ["MLFLOW_TRACKING_USERNAME"]=token
        os.environ["MLFLOW_TRACKING_PASSWORD"]=token
        mlflow.set_tracking_uri(f"https://dagshub.com/{DAGSHUB_REPO_OWNER}/{DAGSHUB_REPO_NAME}.mlflow")
        uri=f"models:/{REGISTERED_MODEL_NAME}@{MODEL_ALIAS}"
        logger.info("Loading model from registry: %s",uri)
        return mlflow.sklearn.load_model(uri)
    except Exception as e:
        logger.error("Registry load failed: %s",e)
        raise

@st.cache_resource
def load_artifacts():
    try:
        if MODEL_SOURCE=="registry":
            model=load_model_from_registry()
        else:
            with open(MODEL_PATH,"rb") as f:
                model=pickle.load(f)
        with open(VECTORIZER_PATH,"rb") as f:
            vectorizer=pickle.load(f)
        logger.info("Artifacts loaded (source=%s)",MODEL_SOURCE)

        try:
            vectorizer.transform([preprocess_text("Warm up the lemmetazier")])
            logger.info("Warm-Up completed")
        except Exception as e:
            logger.warning("Warm-Up failed: %s",e)
        return model,vectorizer
    except Exception as e:
        logger.error("Failed to load artifacts: %s",e)
        raise

@st.cache_resource
def init_metrics():
    try:
        request_count=Counter(
            "app_request_count","Total prediction requests",["status"]
        )
        prediction_count=Counter(
            "model_prediction_count","Predictions per class",["prediction"]
        )
        latency=Histogram(
            "app_request_latency_seconds","Prediction latency in seconds"
        )
        try:
           start_http_server(METRICS_PORT)
           logger.info("Metrics server started on port %s",METRICS_PORT)
        except OSError:
            logger.info("Metrics server already running on port %s",METRICS_PORT)
        return request_count,prediction_count,latency
    except Exception as e:
        logger.error("Failed to start metrics: %s",e)
        raise

def predict_sentiment(text,model,vectorizer):
    cleaned=preprocess_text(text)
    if not cleaned:
        raise ValueError("Review has no usable words after cleaning")
    features=vectorizer.transform([cleaned])
    label=int(model.predict(features)[0])
    confidence=float(model.predict_proba(features)[0][label])
    return label,confidence


def main():
    st.set_page_config(page_title="IMDB Sentiment Analysis", page_icon="🎬")
    st.title("🎬 IMDB Movie Review Sentiment")
    st.write("Type a movie review and the model predicts whether it is "
             "positive or negative.")

    try:
        model, vectorizer = load_artifacts()
        request_count, prediction_count, latency = init_metrics()
    except Exception:
        st.error("The model could not be loaded. Check the server logs.")
        st.stop()

    text = st.text_area("Review", height=160,
                        placeholder="This movie was not good at all...")

    if st.button("Predict"):
        start = time.time()
        try:
            if not text.strip():
                request_count.labels(status="bad_request").inc()
                st.warning("Please enter a review first.")
            else:
                label, confidence = predict_sentiment(text, model, vectorizer)
                sentiment = "positive" if label == 1 else "negative"
                request_count.labels(status="success").inc()
                prediction_count.labels(prediction=sentiment).inc()

                if confidence<UNCERTAIN_THRESHOLD:
                    st.info(
                        f"Uncertain 🤔  (leaning {sentiment}, "
                        f"confidence {confidence:.1%})"
                    )
                elif label==1:
                    st.success(f"Positive 😀  (confidence {confidence:.1%})")
                else:
                    st.error(f"Negative 😞  (confidence {confidence:.1%})")
        except ValueError as e:
            request_count.labels(status="bad_request").inc()
            st.warning(str(e))
        except Exception as e:
            logger.error("Prediction failed: %s", e)
            request_count.labels(status="error").inc()
            st.error("Prediction failed. Please try again.")
        finally:
            latency.observe(time.time() - start)


main()

