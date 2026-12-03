import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import src.app as app_module
from src.data import FEATURES

PATIENT = {"age": 63, "sex": 1, "cp": 4, "trestbps": 145, "chol": 233, "fbs": 1, "restecg": 2,
           "thalach": 150, "exang": 0, "oldpeak": 2.3, "slope": 3, "ca": 0, "thal": 6}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    app_module.AUDIT_LOG = str(tmp_path_factory.mktemp("logs") / "audit.jsonl")
    with TestClient(app_module.app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_predict_returns_probability_and_top3(client):
    r = client.post("/predict", json=PATIENT)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["probability"] <= 1
    assert body["prediction"] == int(body["probability"] >= 0.5)
    shap_abs = [abs(f["shap_value"]) for f in body["top_factors"]]
    assert len(shap_abs) == 3 and shap_abs == sorted(shap_abs, reverse=True)
    for f in body["top_factors"]:
        assert f["effect"] == ("augmente le risque" if f["shap_value"] > 0 else "diminue le risque")
    assert body["disclaimer"]


def test_api_explanation_matches_explainer(client):
    """Le top-3 servi par l'API correspond exactement au calcul direct de l'explainer."""
    body = client.post("/predict", json=PATIENT).json()
    df = pd.DataFrame([[PATIENT[f] for f in FEATURES]], columns=FEATURES, dtype=float)
    sv = np.asarray(app_module.STATE["explainer"].shap_values(df))[0]
    expected = [FEATURES[i] for i in np.argsort(-np.abs(sv))[:3]]
    assert [f["feature"] for f in body["top_factors"]] == expected


def test_missing_optional_values_accepted(client):
    p = {**PATIENT, "ca": None, "thal": None}
    assert client.post("/predict", json=p).status_code == 200


@pytest.mark.parametrize("bad", [{"age": 5}, {"cp": 9}, {"chol": -1}, {"patient_name": "X"}])
def test_invalid_input_rejected(client, bad):
    assert client.post("/predict", json={**PATIENT, **bad}).status_code == 422


def test_audit_log_written_without_identifiers(client):
    rid = client.post("/predict", json=PATIENT).json()["request_id"]
    lines = [json.loads(line) for line in open(app_module.AUDIT_LOG, encoding="utf-8")]
    rec = next(r for r in lines if r["request_id"] == rid)
    assert rec["model_run_id"] and rec["explainer_fingerprint"] and len(rec["input_sha256"]) == 64
    assert set(rec["shap"]) == set(FEATURES)
