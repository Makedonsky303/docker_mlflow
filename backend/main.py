from fastapi import FastAPI
from contextlib import asynccontextmanager
import mlflow.pyfunc
import pandas as pd
from pydantic import BaseModel

import time

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model

    mlflow.set_tracking_uri("http://mlflow:5000")

    for i in range(10):
        try:
            model = mlflow.pyfunc.load_model("models:/MyModel/latest")
            # mlflow.pyfunc.load_model(
            #     "runs:/2bdd17f2ef2845fda31e4e3a1807d568/model"
            # )
            print("Model loaded successfully")
            break
        except Exception as e:
            print(f"Retry {i}: {e}")
            time.sleep(3)
    else:
        model = None

    yield


app = FastAPI(lifespan=lifespan)


class Model_Input(BaseModel):
    age: float
    pclass: str
    alone: int

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(data: Model_Input):
    if model is None:
        return {"error": "Model not loaded"}

    df = pd.DataFrame([{
        "age": data.age,
        "class": data.pclass,
        "alone": data.alone
    }])

    prediction = model.predict(df)
    result = "survived" if prediction[0] == 1 else "not survived"

    return {"prediction": result}