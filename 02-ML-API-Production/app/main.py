import os
import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import List

ART_PATH = os.path.join(os.path.dirname(__file__), "..", "artifacts", "model.joblib")
ART_PATH = os.path.abspath(ART_PATH)

app = FastAPI(title="Production ML API", version="1.0.0")

artifact = None
feature_names: List[str] = []
auc: float = 0.0


class PredictRequest(BaseModel):
    # Expect same number of features as training dataset
    features: List[float] = Field(..., min_items=30, max_items=30)


@app.on_event("startup")
def _load():
    global artifact, feature_names, auc
    if not os.path.exists(ART_PATH):
        raise RuntimeError("Model artifact not found. Run `python train.py` first.")
    artifact = joblib.load(ART_PATH)
    feature_names = artifact["feature_names"]
    auc = artifact["auc"]


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": artifact is not None, "auc": auc}


@app.post("/predict")
def predict(req: PredictRequest):
    model = artifact["model"]
    proba = float(model.predict_proba([req.features])[0][1])
    pred = int(proba >= 0.5)
    return {"prediction": pred, "probability": proba}
