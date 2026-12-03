"""Experience : la derive des explications SHAP precede-t-elle le changement d'avis du modele ?

Simule 10 semaines de production avec une derive progressive (severite = semaine / 10),
REPEATS lots par semaine, et mesure a chaque semaine :
  - shap_psi_max    : PSI max sur les distributions SHAP (sans label, disponible immediatement)
  - feature_psi_max : PSI max sur les variables d'entree
  - prediction_psi  : PSI sur la probabilite predite
  - shap_alert      : alerte du monitoring (PSI > 0.25 ET KS p < 0.01 sur au moins une variable SHAP)
  - flip_rate       : part des patients dont la classe predite change vs. leur version non derivee
  - auc             : performance (necessite les labels, connus avec LABEL_DELAY semaines de retard)
Usage : python -m monitoring.simulate_drift
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from monitoring.drift_report import PSI_ALERT, REPORTS, build_report, make_batch
from src.data import ARTIFACTS, FEATURES, load_assets

WEEKS, REPEATS, LABEL_DELAY, BATCH = 10, 30, 4, 50
FLIP_ALERT, AUC_DROP_ALERT = 0.10, 0.05


def first_week(series: pd.Series, cond) -> int | None:
    hit = series[cond(series)]
    return int(hit.index[0]) if len(hit) else None


def run(scenario: str, assets: dict, test: pd.DataFrame) -> pd.DataFrame:
    X, y = test[FEATURES], test["target"]
    model = assets["model"]
    rows = []
    for week in range(WEEKS + 1):
        sev = week / WEEKS
        for r in range(REPEATS):
            Xb, yb = make_batch(X, y, scenario, sev, n=BATCH, seed=r)
            X0, _ = make_batch(X, y, scenario, 0.0 if scenario == "measurement" else sev, n=BATCH, seed=r)
            rep = build_report(Xb, yb, assets=assets, evidently=False)
            flip = float(np.mean((model.predict_proba(Xb)[:, 1] >= .5) != (model.predict_proba(X0)[:, 1] >= .5)))
            rows.append({"week": week, "severity": sev, "repeat": r,
                         "shap_psi_max": rep["shap_psi_max"], "feature_psi_max": rep["feature_psi_max"],
                         "prediction_psi": rep["prediction_psi"], "flip_rate": flip,
                         "shap_alert": rep["status"] == "alerte",
                         "auc": rep.get("performance", {}).get("auc", np.nan),
                         "top3_changed": rep["ranking"]["current_top3"] != rep["ranking"]["reference_top3"]})
    return pd.DataFrame(rows)


def main():
    assets = load_assets()
    test = pd.read_csv(ARTIFACTS / "test_set.csv")
    REPORTS.mkdir(exist_ok=True)
    summary = {}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, scenario in zip(axes, ["measurement", "population"]):
        df = run(scenario, assets, test)
        df.to_csv(REPORTS / f"experiment_{scenario}.csv", index=False)
        m = df.groupby("week").mean(numeric_only=True)
        auc0 = m["auc"].iloc[0]
        w_shap = first_week(m["shap_alert"], lambda s: s >= 0.5)  # >= 50 % des lots en alerte
        w_pred = first_week(m["prediction_psi"], lambda s: s > PSI_ALERT)
        w_flip = first_week(m["flip_rate"], lambda s: s > FLIP_ALERT)
        w_auc = first_week(m["auc"], lambda s: auc0 - s > AUC_DROP_ALERT)
        summary[scenario] = {
            "baseline_week0": {k: round(float(m[k].iloc[0]), 4) for k in
                               ["shap_alert", "shap_psi_max", "feature_psi_max", "prediction_psi", "auc"]},
            "first_alert_week": {"shap_psi": w_shap, "prediction_psi": w_pred,
                                 "flip_rate>10%": w_flip, "auc_drop>0.05": w_auc,
                                 "auc_drop_observable (label delay)":
                                     None if w_auc is None else w_auc + LABEL_DELAY},
            "per_week": m.round(4).reset_index().to_dict("records"),
        }
        ax.plot(m.index, m["shap_alert"], "o-", label="taux d'alerte SHAP (PSI+KS)")
        ax.plot(m.index, m["prediction_psi"], "s-", label="PSI prediction")
        ax.plot(m.index, m["flip_rate"], "^-", label="taux de changement d'avis")
        ax.plot(m.index, auc0 - m["auc"], "d-", label="baisse d'AUC")
        ax.axhline(PSI_ALERT, ls="--", c="grey", lw=1)
        ax.set_title(f"Scenario : {scenario}")
        ax.set_xlabel("semaine (severite = semaine/10)")
        ax.grid(alpha=.3)
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(REPORTS / "experiment_drift.png", dpi=150)
    (REPORTS / "experiment_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({s: v["first_alert_week"] | {"week0": v["baseline_week0"]}
                      for s, v in summary.items()}, indent=2))


if __name__ == "__main__":
    main()
