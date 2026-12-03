"""API FastAPI : /predict renvoie la probabilite de risque cardiaque + top-3 facteurs SHAP.

Usage : uvicorn src.app:app --port 8000
"""
from __future__ import annotations

import hashlib
import json
import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Literal, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.data import FEATURES, LABELS, ROOT, load_assets

AUDIT_LOG = os.environ.get("AUDIT_LOG", str(ROOT / "logs" / "predictions.jsonl"))
DISCLAIMER = ("Outil d'aide a la decision. Ne remplace pas le jugement clinique ; "
              "toute decision reste sous la responsabilite du medecin.")
STATE: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    STATE.update(load_assets())
    yield
    STATE.clear()


app = FastAPI(title="Risque cardiaque explicable", version="1.0.0", lifespan=lifespan)


class Patient(BaseModel):
    """Bornes physiologiques plausibles : toute valeur hors plage est rejetee (HTTP 422)."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "age": 63, "sex": 1, "cp": 4, "trestbps": 145, "chol": 233, "fbs": 1, "restecg": 2,
        "thalach": 150, "exang": 0, "oldpeak": 2.3, "slope": 3, "ca": 0, "thal": 6}})

    age: int = Field(ge=18, le=110)
    sex: Literal[0, 1]
    cp: Literal[1, 2, 3, 4]
    trestbps: float = Field(ge=60, le=250)
    chol: float = Field(ge=80, le=700)
    fbs: Literal[0, 1]
    restecg: Literal[0, 1, 2]
    thalach: float = Field(ge=50, le=230)
    exang: Literal[0, 1]
    oldpeak: float = Field(ge=0, le=10)
    slope: Literal[1, 2, 3]
    ca: Optional[Literal[0, 1, 2, 3]] = None  # manquant accepte (gere par XGBoost)
    thal: Optional[Literal[3, 6, 7]] = None


class Factor(BaseModel):
    feature: str
    label: str
    value: Optional[float]
    shap_value: float
    effect: Literal["augmente le risque", "diminue le risque"]


class Prediction(BaseModel):
    request_id: str
    probability: float
    prediction: int
    risk_level: Literal["faible", "modere", "eleve"]
    base_value: float
    top_factors: list[Factor]
    model_run_id: str
    explainer_fingerprint: str
    disclaimer: str


def explain(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    proba = STATE["model"].predict_proba(df)[:, 1]
    sv = np.asarray(STATE["explainer"].shap_values(df))
    return proba, sv


def audit(record: dict) -> None:
    """Journal d'audit append-only : pas d'identifiant patient, entree hachee, version du modele."""
    os.makedirs(os.path.dirname(AUDIT_LOG), exist_ok=True)
    with open(AUDIT_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in STATE}


@app.get("/model-info")
def model_info():
    info = STATE["info"]
    return {k: info[k] for k in ["run_id", "model_uri", "explainer_uri", "metrics",
                                 "top3", "mean_abs_shap_ranking", "explainer_fingerprint"]}


@app.post("/predict", response_model=Prediction)
def predict(patient: Patient):
    if "model" not in STATE:
        raise HTTPException(503, "Modele non charge")
    raw = patient.model_dump()
    df = pd.DataFrame([[raw[f] for f in FEATURES]], columns=FEATURES, dtype=float)
    proba, sv = explain(df)
    p, contrib = float(proba[0]), sv[0]

    top = np.argsort(-np.abs(contrib))[:3]
    factors = [Factor(
        feature=FEATURES[i], label=LABELS[FEATURES[i]], value=raw[FEATURES[i]],
        shap_value=round(float(contrib[i]), 4),
        effect="augmente le risque" if contrib[i] > 0 else "diminue le risque",
    ) for i in top]

    info = STATE["info"]
    out = Prediction(
        request_id=str(uuid.uuid4()), probability=round(p, 4), prediction=int(p >= 0.5),
        risk_level="faible" if p < 0.3 else "modere" if p < 0.6 else "eleve",
        base_value=round(info["expected_value"], 4), top_factors=factors,
        model_run_id=info["run_id"], explainer_fingerprint=info["explainer_fingerprint"],
        disclaimer=DISCLAIMER,
    )
    audit({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": out.request_id,
        "input_sha256": hashlib.sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest(),
        "model_run_id": info["run_id"], "explainer_fingerprint": info["explainer_fingerprint"],
        "features": raw, "shap": dict(zip(FEATURES, map(float, contrib))),
        "probability": out.probability, "prediction": out.prediction,
    })
    return out
