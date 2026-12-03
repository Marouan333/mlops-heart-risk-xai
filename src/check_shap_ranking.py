"""Controle CI du classement SHAP global : bloque le merge si l'explication du modele change.

Compare le classement mean|SHAP| du dernier entrainement au baseline valide
(monitoring/baseline_shap_ranking.json). Echec (exit 1) si :
  - le top-3 change d'ensemble, ou
  - la correlation de Spearman entre classements < MIN_SPEARMAN.
Usage : python -m src.check_shap_ranking
"""
from __future__ import annotations

import json
import sys

from scipy.stats import spearmanr

from src.data import BASELINE_RANKING, FEATURES, LATEST_RUN

MIN_SPEARMAN = 0.85


def compare(baseline: dict, current: dict) -> dict:
    b, c = list(baseline["mean_abs_shap_ranking"]), list(current["mean_abs_shap_ranking"])
    rho = spearmanr([b.index(f) for f in FEATURES], [c.index(f) for f in FEATURES]).statistic
    top3_ok = set(b[:3]) == set(c[:3])
    return {"spearman": round(float(rho), 4), "top3_baseline": b[:3], "top3_current": c[:3],
            "top3_ok": top3_ok, "passed": bool(top3_ok and rho >= MIN_SPEARMAN)}


def main() -> int:
    res = compare(json.loads(BASELINE_RANKING.read_text()), json.loads(LATEST_RUN.read_text()))
    print(json.dumps(res, indent=2))
    if not res["passed"]:
        print("ECHEC : le classement SHAP a change. Revue clinique requise puis "
              "`python -m src.train --update-baseline`.", file=sys.stderr)
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
