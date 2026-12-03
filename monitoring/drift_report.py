"""Monitoring de la derive des explications : PSI + KS sur la distribution SHAP (et rapports Evidently).

Lot courant au choix :
  --current logs/predictions.jsonl     (journal d'audit de l'API)
  --current lot.csv                    (colonnes = features, + `target` optionnelle)
  --scenario measurement --severity 0.6  (lot simule, voir make_batch)
Usage : python -m monitoring.drift_report --scenario measurement --severity 0.6 [--fail-on-alert]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, spearmanr
from sklearn.metrics import accuracy_score, roc_auc_score

from src.data import ARTIFACTS, FEATURES, load_assets, mean_abs_ranking

# Donnees de sante : aucune telemetrie sortante d'Evidently.
os.environ.setdefault("DO_NOT_TRACK", "1")

REPORTS = Path(__file__).resolve().parent / "reports"
PSI_WARN, PSI_ALERT = 0.10, 0.25  # seuils usuels : <0.1 stable, 0.1-0.25 modere, >0.25 significatif
KS_ALPHA = 0.01
MIN_BATCH = 30  # en dessous, PSI/KS ne sont pas interpretables


def psi(ref, cur, bins: int = 5, eps: float = 1e-4) -> float:
    """Population Stability Index, bacs = quantiles de la reference.

    simplified: 5 bacs car les lots sont petits (~100 patients) ; avec 10 bacs le bruit
    d'echantillonnage seul depasse 0.25. Passer a 10 bacs au-dela de ~1000 patients par lot.
    """
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:  # variable constante dans la reference
        return 0.0 if np.allclose(cur, ref[0]) else float("inf")
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, eps, None), np.clip(c, eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def status(p: float, ks_pvalue: float = 0.0) -> str:
    """Alerte = derive ample (PSI) ET statistiquement significative (KS) : evite les fausses
    alertes dues au bruit d'echantillonnage sur les petits lots."""
    if p > PSI_ALERT and ks_pvalue < KS_ALPHA:
        return "alerte"
    return "surveillance" if p > PSI_WARN else "stable"


def drift_table(ref: pd.DataFrame, cur: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for f in FEATURES:
        r, c = ref[f].dropna(), cur[f].dropna()
        ks = ks_2samp(r, c) if len(c) else None
        p = psi(r, c)
        rows.append({"feature": f, "psi": round(p, 4), "ks_stat": round(ks.statistic, 4),
                     "ks_pvalue": float(f"{ks.pvalue:.3g}"), "status": status(p, ks.pvalue)})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def make_batch(X: pd.DataFrame, y: pd.Series, scenario: str, severity: float,
               n: int | None = None, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    """Lot de production simule a partir de donnees reelles (labels conserves).

    - population  : changement de recrutement (centre de cardiologie : patients plus ages,
                    masculins, asymptomatiques). La relation X -> y est preservee.
    - measurement : derive de mesure (nouvel appareil d'effort : thalach sous-estime,
                    oldpeak surestime ; fluoroscopie non renseignee). Les labels ne changent
                    pas : le modele "change d'avis" a tort.
    """
    rng = np.random.default_rng(seed)
    n = min(n or len(X), len(X))  # sans remise : un bootstrap de 76 patients cree des doublons qui faussent le PSI
    if scenario == "population":
        z = ((X["age"] - 54) / 9 + X["sex"] + (X["cp"] == 4)).to_numpy()
        w = np.exp(severity * 2.0 * z)
        idx = rng.choice(len(X), n, replace=False, p=w / w.sum())
        Xb = X.iloc[idx].copy()
    elif scenario == "measurement":
        idx = rng.choice(len(X), n, replace=False)
        Xb = X.iloc[idx].copy()
        Xb["thalach"] = Xb["thalach"] - 25 * severity
        Xb["oldpeak"] = Xb["oldpeak"] + 1.0 * severity
        Xb.loc[rng.random(n) < 0.7 * severity, "ca"] = np.nan
    elif scenario == "none":
        idx = rng.choice(len(X), n, replace=False)
        Xb = X.iloc[idx].copy()
    else:
        raise ValueError(scenario)
    return Xb.reset_index(drop=True), y.iloc[idx].reset_index(drop=True)


def load_current(path: str) -> tuple[pd.DataFrame, pd.Series | None]:
    if path.endswith(".jsonl"):
        recs = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
        return pd.DataFrame([r["features"] for r in recs])[FEATURES].astype(float), None
    df = pd.read_csv(path)
    return df[FEATURES].astype(float), df["target"] if "target" in df else None


def evidently_reports(ref_f, cur_f, ref_s, cur_s, out: Path) -> list[str]:
    from evidently.metric_preset import DataDriftPreset
    from evidently.report import Report

    paths = []
    for name, r, c in [("features", ref_f, cur_f), ("shap", ref_s, cur_s)]:
        rep = Report(metrics=[DataDriftPreset()])
        rep.run(reference_data=r, current_data=c)
        p = out.with_name(f"{out.stem}_evidently_{name}.html")
        rep.save_html(str(p))
        paths.append(str(p))
    return paths


def build_report(cur_X: pd.DataFrame, cur_y=None, assets=None, evidently: bool = True,
                 tag: str = "batch") -> dict:
    assets = assets or load_assets()
    ref_X = pd.read_csv(ARTIFACTS / "reference_features.csv")
    ref_S = pd.read_csv(ARTIFACTS / "reference_shap.csv")
    model, explainer = assets["model"], assets["explainer"]

    cur_S = pd.DataFrame(np.asarray(explainer.shap_values(cur_X)), columns=FEATURES)
    ref_p, cur_p = model.predict_proba(ref_X)[:, 1], model.predict_proba(cur_X)[:, 1]
    shap_tab, feat_tab = drift_table(ref_S, cur_S), drift_table(ref_X, cur_X)

    ref_rank, cur_rank = list(mean_abs_ranking(ref_S.values)), list(mean_abs_ranking(cur_S.values))
    rho = spearmanr([ref_rank.index(f) for f in FEATURES], [cur_rank.index(f) for f in FEATURES]).statistic

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tag": tag, "n_current": len(cur_X), "model_run_id": assets["info"]["run_id"],
        "explainer_fingerprint": assets["info"]["explainer_fingerprint"],
        "shap_drift": shap_tab.to_dict("records"),
        "feature_drift": feat_tab.to_dict("records"),
        "shap_psi_max": float(shap_tab["psi"].max()),
        "feature_psi_max": float(feat_tab["psi"].max()),
        "prediction_psi": round(psi(ref_p, cur_p), 4),
        "ranking": {"reference_top3": ref_rank[:3], "current_top3": cur_rank[:3],
                    "spearman": round(float(rho), 4)},
        "mean_probability": {"reference": round(float(ref_p.mean()), 4),
                             "current": round(float(cur_p.mean()), 4)},
    }
    if cur_y is not None and cur_y.nunique() == 2:
        report["performance"] = {"auc": round(roc_auc_score(cur_y, cur_p), 4),
                                 "accuracy": round(accuracy_score(cur_y, cur_p >= 0.5), 4),
                                 "reference_test_auc": round(assets["info"]["metrics"]["test_auc"], 4)}
    alerts = [f"SHAP[{r['feature']}] PSI={r['psi']}" for r in report["shap_drift"] if r["status"] == "alerte"]
    if set(ref_rank[:3]) != set(cur_rank[:3]):
        alerts.append(f"top-3 SHAP modifie : {ref_rank[:3]} -> {cur_rank[:3]}")
    report["alerts"] = alerts
    report["status"] = "alerte" if alerts else ("surveillance" if report["shap_psi_max"] > PSI_WARN else "stable")
    if len(cur_X) < MIN_BATCH:
        report["status"] = "insuffisant"
        report["alerts"] = [f"lot de {len(cur_X)} patients < {MIN_BATCH} : derive non evaluee"]

    if evidently:
        REPORTS.mkdir(exist_ok=True)
        out = REPORTS / f"drift_{tag}.json"
        report["evidently_html"] = evidently_reports(ref_X, cur_X, ref_S, cur_S, out)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        report["json_path"] = str(out)
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--current")
    ap.add_argument("--scenario", choices=["none", "population", "measurement"])
    ap.add_argument("--severity", type=float, default=0.5)
    ap.add_argument("--fail-on-alert", action="store_true")
    a = ap.parse_args()
    if a.current:
        X, y = load_current(a.current)
        tag = Path(a.current).stem
    else:
        test = pd.read_csv(ARTIFACTS / "test_set.csv")
        X, y = make_batch(test[FEATURES], test["target"], a.scenario or "none", a.severity)
        tag = f"{a.scenario or 'none'}_{a.severity}"
    rep = build_report(X, y, tag=tag)
    print(json.dumps({k: rep[k] for k in ["status", "shap_psi_max", "feature_psi_max",
                                          "prediction_psi", "ranking", "alerts"]
                      + (["performance"] if "performance" in rep else [])}, indent=2))
    print("rapport :", rep["json_path"])
    return 1 if (a.fail_on_alert and rep["status"] == "alerte") else 0


if __name__ == "__main__":
    sys.exit(main())
