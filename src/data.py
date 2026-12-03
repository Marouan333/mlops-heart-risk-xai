"""Chargement du jeu UCI Heart Disease (Cleveland) et constantes partagees."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed.cleveland.data"
ARTIFACTS = ROOT / "artifacts"
LATEST_RUN = ARTIFACTS / "latest_run.json"
BASELINE_RANKING = ROOT / "monitoring" / "baseline_shap_ranking.json"

FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]

# Libelles cliniques renvoyes par l'API (explications lisibles par un medecin).
LABELS = {
    "age": "Age (annees)",
    "sex": "Sexe (1 = homme)",
    "cp": "Type de douleur thoracique (4 = asymptomatique)",
    "trestbps": "Pression arterielle au repos (mm Hg)",
    "chol": "Cholesterol serique (mg/dl)",
    "fbs": "Glycemie a jeun > 120 mg/dl",
    "restecg": "ECG au repos",
    "thalach": "Frequence cardiaque maximale atteinte",
    "exang": "Angine induite par l'effort",
    "oldpeak": "Depression ST induite par l'effort",
    "slope": "Pente du segment ST a l'effort",
    "ca": "Nombre de vaisseaux colores (fluoroscopie)",
    "thal": "Thalassemie (3 normal, 6 fixe, 7 reversible)",
}


def data_sha256(path: Path = DATA_PATH) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_data(path: Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Retourne (X, y). Les '?' (ca, thal) restent NaN : XGBoost et TreeSHAP les gerent nativement."""
    df = pd.read_csv(path, header=None, names=FEATURES + ["num"], na_values="?")
    X = df[FEATURES].astype(float)
    y = (df["num"] > 0).astype(int).rename("target")  # 0 = sain, 1..4 = maladie
    return X, y


def mean_abs_ranking(shap_values: np.ndarray, features=FEATURES) -> dict[str, float]:
    """Importance globale SHAP : moyenne des |SHAP|, triee par ordre decroissant."""
    imp = np.abs(np.asarray(shap_values)).mean(axis=0)
    order = np.argsort(-imp)
    return {features[i]: round(float(imp[i]), 6) for i in order}


def load_assets() -> dict:
    """Charge depuis MLflow le modele et l'explainer SHAP du dernier run (artifacts/latest_run.json)."""
    import json

    import mlflow
    import mlflow.xgboost

    from src.explainer import load_explainer

    if not LATEST_RUN.exists():
        raise RuntimeError("Aucun modele entraine : lancez d'abord `python -m src.train`.")
    info = json.loads(LATEST_RUN.read_text())
    mlflow.set_tracking_uri(info["tracking_uri"])
    return {
        "info": info,
        "model": mlflow.xgboost.load_model(info["model_uri"]),
        "explainer": load_explainer(info["explainer_uri"]),
    }
