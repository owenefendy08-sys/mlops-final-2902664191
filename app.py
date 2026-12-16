from contextlib import asynccontextmanager
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_PATH = Path("model.joblib")
FEATURE_COLUMNS = [
    "air_temp_k",
    "process_temp_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
]
ml_models: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"{MODEL_PATH} tidak ditemukan. Jalankan 'python train.py' terlebih dahulu."
        )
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
    model = ml_models.get("model")
    if model is None:
        raise HTTPException(status_code=500, detail="Model belum dimuat.")

    df = pd.DataFrame([features.model_dump()])[FEATURE_COLUMNS]
    pred = int(model.predict(df)[0])
    prob_failure = float(model.predict_proba(df)[0][1])
    return {
        "prediction": pred,
        "failure_probability": prob_failure,
    }