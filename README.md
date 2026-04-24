# Titanic Survival Predictor

ML service that predicts Titanic survival using FastAPI, MLflow, and Streamlit — all containerized with Docker.

## Stack

- **MLflow** — experiment tracking & model registry
- **FastAPI** — prediction API
- **Streamlit** — frontend UI
- **Docker Compose** — orchestration

## Run

```bash
docker-compose up --build
```

| Service   | URL                   |
|-----------|-----------------------|
| Streamlit | http://localhost:8501 |
| FastAPI   | http://localhost:8000 |
| MLflow    | http://localhost:5000 |

## How it works

1. `trainer` trains a RandomForest on the Titanic dataset and registers the model in MLflow
2. `fastapi` loads the model from MLflow and serves predictions at `/predict`
3. `streamlit` provides a UI to call the API

## API

```bash
POST /predict
{
  "age": 25,
  "pclass": "First",
  "alone": 0
}
```
