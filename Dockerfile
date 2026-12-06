FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /code

COPY app/requirements.txt app/requirements.txt
RUN pip install -r app/requirements.txt

RUN python -m nltk.downloader stopwords wordnet omw-1.4

COPY app/ app/
COPY models/model.pkl models/model.pkl
COPY models/vectorizer.pkl models/vectorizer.pkl

EXPOSE 8501 8000
CMD ["streamlit","run","app/app.py","--server.address=0.0.0.0","--server.port=8501","--server.headless=true"]