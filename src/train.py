"""Entrainement XGBoost + versionnement du modele ET de l'explainer SHAP dans MLflow.

Usage : python -m src.train [--update-baseline]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.pyfunc
import mlflow.xgboost
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from mlflow.models import infer_signature
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from src.explainer import ShapExplainerModel
from src.data import (ARTIFACTS, BASELINE_RANKING, FEATURES, LATEST_RUN, ROOT,
                      data_sha256, load_data, mean_abs_ranking)

SEED = 42
EXPERIMENT = "heart-risk-xai"
MODEL_NAME = "heart-risk-xgb"
EXPLAINER_NAME = "heart-risk-shap-explainer"
PARAMS = dict(
    n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
    colsample_bytree=0.8, min_child_weight=2, reg_lambda=1.0,
    tree_method="hist", eval_metric="logloss", random_state=SEED, n_jobs=1,
)


def tracking_uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI", (ROOT / "mlruns").as_uri())


def fingerprint(values: np.ndarray) -> str:
    """Empreinte de l'explainer : hash des SHAP de reference arrondis (stable entre plateformes)."""
    return hashlib.sha256(np.round(values, 4).tobytes()).hexdigest()[:16]


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def main(update_baseline: bool = False) -> dict:
    X, y = load_data()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)

    model = xgb.XGBClassifier(**PARAMS)
    cv_auc = cross_val_score(xgb.XGBClassifier(**PARAMS), X_tr, y_tr, scoring="roc_auc",
                             cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    model.fit(X_tr, y_tr)

    proba = model.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {
        "test_auc": roc_auc_score(y_te, proba),
        "test_accuracy": accuracy_score(y_te, pred),
        "test_f1": f1_score(y_te, pred),
        "test_brier": brier_score_loss(y_te, proba),
        "cv_auc_mean": float(cv_auc.mean()),
        "cv_auc_std": float(cv_auc.std()),
    }

    # Explainer TreeSHAP (sortie en log-odds). Reference = jeu d'entrainement.
    explainer = shap.TreeExplainer(model)
    ref_shap = explainer.shap_values(X_tr)
    test_shap = explainer.shap_values(X_te)
    ranking = mean_abs_ranking(ref_shap)
    fp = fingerprint(ref_shap)

    ARTIFACTS.mkdir(exist_ok=True)
    X_tr.to_csv(ARTIFACTS / "reference_features.csv", index=False)
    pd.DataFrame(ref_shap, columns=FEATURES).to_csv(ARTIFACTS / "reference_shap.csv", index=False)
    X_te.assign(target=y_te.values).to_csv(ARTIFACTS / "test_set.csv", index=False)
    pd.DataFrame(test_shap, columns=FEATURES).to_csv(ARTIFACTS / "test_shap.csv", index=False)
    summary = {
        "expected_value": float(np.ravel(explainer.expected_value)[0]),
        "mean_abs_shap_ranking": ranking,
        "top3": list(ranking)[:3],
        "explainer_fingerprint": fp,
        "shap_version": shap.__version__,
        "xgboost_version": xgb.__version__,
    }
    (ARTIFACTS / "shap_global_summary.json").write_text(json.dumps(summary, indent=2))

    shap.summary_plot(test_shap, X_te, show=False)
    plt.tight_layout(); plt.savefig(ARTIFACTS / "shap_beeswarm.png", dpi=150); plt.close()
    shap.summary_plot(test_shap, X_te, plot_type="bar", show=False)
    plt.tight_layout(); plt.savefig(ARTIFACTS / "shap_bar.png", dpi=150); plt.close()

    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="xgb-treeshap") as run:
        mlflow.set_tags({
            "data_sha256": data_sha256(), "git_commit": git_commit(),
            "explainer_fingerprint": fp, "shap_version": shap.__version__,
            "explainer_type": "TreeExplainer(tree_path_dependent, log-odds)",
            "intended_use": "aide a la decision, non diagnostique",
        })
        mlflow.log_params(PARAMS | {"test_size": 0.25, "split_seed": SEED})
        mlflow.log_metrics(metrics)
        mlflow.log_dict(summary, "shap/shap_global_summary.json")
        for f in ["shap_beeswarm.png", "shap_bar.png", "reference_features.csv",
                  "reference_shap.csv", "test_set.csv", "test_shap.csv"]:
            mlflow.log_artifact(str(ARTIFACTS / f), "shap" if f.startswith("shap") else "reference")

        signature = infer_signature(X_te, proba)
        model_info = mlflow.xgboost.log_model(
            model, "model", signature=signature, input_example=X_te.head(3),
            registered_model_name=MODEL_NAME, model_format="json",
        )
        # L'explainer est un actif versionne a part entiere (modele enregistre distinct).
        booster_path = ARTIFACTS / "booster.json"
        model.get_booster().save_model(str(booster_path))
        mlflow.pyfunc.log_model(
            "shap_explainer", python_model=ShapExplainerModel(),
            artifacts={"booster": str(booster_path)}, code_paths=[str(ROOT / "src")],
            signature=infer_signature(X_te, pd.DataFrame(test_shap, columns=FEATURES)),
            input_example=X_te.head(3), registered_model_name=EXPLAINER_NAME,
            metadata={"explainer": "shap.TreeExplainer", "output": "log-odds",
                      "shap_version": shap.__version__, "explainer_fingerprint": fp},
        )
        explainer_uri = f"runs:/{run.info.run_id}/shap_explainer"

    info = {
        "run_id": run.info.run_id,
        "tracking_uri": tracking_uri(),
        "model_uri": model_info.model_uri,
        "explainer_uri": explainer_uri,
        "metrics": metrics,
        **summary,
    }
    LATEST_RUN.write_text(json.dumps(info, indent=2))
    if update_baseline:
        BASELINE_RANKING.write_text(json.dumps(
            {"mean_abs_shap_ranking": ranking, "top3": summary["top3"]}, indent=2))
    print(json.dumps({k: info[k] for k in ["run_id", "metrics", "top3", "explainer_fingerprint"]}, indent=2))
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--update-baseline", action="store_true",
                    help="ecrase monitoring/baseline_shap_ranking.json (revue humaine requise)")
    main(ap.parse_args().update_baseline)
