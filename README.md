# IMDB Movie Sentiment: End-to-End MLOps Project

A movie-review sentiment classifier, built as a full MLOps pipeline: versioned data and models, experiment tracking, automated testing, container publishing, a Kubernetes deployment with autoscaling, and live monitoring.

> Deployed to a local Kubernetes cluster (minikube). Not a production deployment.

## Demo

| Positive | Negative | Uncertain |
|---|---|---|
| ![positive](docs/images/streamlit-positive.png) | ![negative](docs/images/streamlit-negative.png) | ![uncertain](docs/images/streamlit-uncertain.png) |

## Architecture

```
IMDB data -> DVC pipeline (ingest, preprocess, features, train, evaluate, register)
                 |                                   |
          S3 (DVC remote)                  MLflow on DagsHub (metrics, model registry)
                                                     |
GitHub push -> GitHub Actions: tests + quality gate -> Docker image -> AWS ECR
                                                     |
                          minikube: Deployment (2 pods) + Service + HPA (2-4 pods)
                                                     |
                  Streamlit app (:8501) + Prometheus metrics (:8000)
                                                     |
                                 Prometheus -> Grafana dashboard
```

## Tech stack

DVC, AWS S3, MLflow + DagsHub, scikit-learn, Streamlit, pytest, GitHub Actions, Docker, AWS ECR, Kubernetes (minikube), Prometheus, Grafana.

## Model

- CountVectorizer (5,000 features, unigrams and bigrams) + logistic regression
- Negation handling (for example "didn't like" becomes "did not like"), lemmatization
- Test results: accuracy 0.878, precision 0.877, recall 0.879, F1 0.878, ROC AUC 0.945
- Predictions below 60% confidence are shown as "Uncertain" instead of guessing

## Pipeline and CI/CD

- Six DVC stages, with data and models stored in S3 and metrics logged to MLflow
- Model registry uses aliases (Staging, Production, Archived). `scripts/promote_model.py` promotes a version.
- GitHub Actions on every push: pulls data, reproduces the pipeline, runs 10 tests, including a quality gate (accuracy, precision, recall and F1 must be at least 0.85)
- On `main`, CI builds the Docker image and pushes it to AWS ECR, tagged with `latest` and the commit SHA

![GitHub Actions](docs/images/github-actions.png)
![ECR images](docs/images/ecr-images.png)

## Kubernetes

Manifests are in `k8s/`: Deployment (2 replicas, health probes, resource limits), Service, and a Horizontal Pod Autoscaler (2 to 4 pods at 50% CPU). I also demonstrated rolling updates and self-healing (a deleted pod is recreated automatically).

![pods](docs/images/kubectl-pods.png)
![hpa](docs/images/hpa.png)

## Monitoring

The app exposes Prometheus metrics (request count by status, predictions by class, request latency). Prometheus scrapes every pod, and Grafana shows the dashboard (exported to `k8s/monitoring/grafana-dashboard-imdb.json`).

![Prometheus targets](docs/images/prometheus-targets.png)

**Grafana dashboard**

![requests and predictions](docs/images/grafana-requests.png)
![pods up and latency](docs/images/grafana-pods-latency.png)
![total requests](docs/images/grafana-total.png)

## Run it yourself

```powershell
# 1. Setup
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

# 2. Get data and models (needs AWS credentials for the S3 remote)
dvc pull
dvc repro

# 3. Run the app locally
streamlit run app/app.py

# 4. Run the tests (needs DAGSHUB_TOKEN for the registry test)
pytest test -v

# 5. Build and run the container
docker build -t imdb-sentiment:latest .
docker run -p 8501:8501 -p 8000:8000 imdb-sentiment:latest

# 6. Deploy to minikube
minikube start --driver=docker
minikube image load imdb-sentiment:latest
kubectl apply -f k8s/
kubectl apply -f k8s/monitoring/
```

Secrets (AWS keys, DagsHub token) are kept in GitHub repository secrets and environment variables, never in the repo.

## Known limitations

- Very short or idiomatic text is weak. "I hate this movie" or "hit it out of the park" gets low confidence and is labelled Uncertain, because the model is trained on long reviews and works on word counts, not meaning.
- Runs on a local minikube cluster, so it is not highly available and has no public URL.
- Planned improvements: larger vocabulary or TF-IDF, regularization tuning, a transformer-based model for short text.

## Project structure

```
src/        pipeline stages (ingestion to registration)
app/        Streamlit app, preprocessing, serve.py
test/       app and model-registry tests
scripts/    model promotion, auth check
k8s/        Kubernetes manifests, monitoring/
docs/       issues log, walkthrough, screenshots
```
