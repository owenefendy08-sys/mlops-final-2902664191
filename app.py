from contextlib import asynccontextmanager
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_PATH = "model.joblib"
ml_models = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    ml_models["model"] = joblib.load(MODEL_PATH)
    yield
    ml_models.clear()


app = FastAPI(title="CNC Predictive Maintenance API", lifespan=lifespan)


class MachineFeatures(BaseModel):
    air_temp_k: float
    process_temp_k: float
    rotational_speed_rpm: float
    torque_nm: float
    tool_wear_min: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(features: MachineFeatures):
    model = ml_models["model"]
    df = pd.DataFrame([features.model_dump()])
    pred = int(model.predict(df)[0])
    prob_failure = float(model.predict_proba(df)[0][1])
    return {
        "prediction": pred,
        "failure_probability": prob_failure,
    }