import numpy as np
import pandas as pd
import pytest

from monitoring.drift_report import PSI_ALERT, build_report, make_batch, psi
from src.check_shap_ranking import compare
from src.data import ARTIFACTS, FEATURES, load_assets


def test_psi_identical_is_zero_and_shift_is_large():
    rng = np.random.default_rng(0)
    a = rng.normal(size=5000)
    assert psi(a, a) == pytest.approx(0, abs=1e-9)
    assert psi(a, rng.normal(size=5000)) < 0.02
    assert psi(a, rng.normal(1.5, 1, size=5000)) > PSI_ALERT


@pytest.fixture(scope="module")
def ctx():
    test = pd.read_csv(ARTIFACTS / "test_set.csv")
    return load_assets(), test[FEATURES], test["target"]


def test_measurement_drift_raises_shap_alert(ctx):
    assets, X, y = ctx
    Xb, yb = make_batch(X, y, "measurement", 1.0, n=300)
    rep = build_report(Xb, yb, assets=assets, evidently=False)
    assert rep["status"] == "alerte" and rep["shap_psi_max"] > PSI_ALERT
    assert {"psi", "ks_stat", "ks_pvalue"} <= set(rep["shap_drift"][0])


def test_no_drift_is_quieter_than_drift(ctx):
    assets, X, y = ctx
    calm = build_report(*make_batch(X, y, "none", 0, n=300), assets=assets, evidently=False)
    drift = build_report(*make_batch(X, y, "measurement", 1.0, n=300), assets=assets, evidently=False)
    assert calm["shap_psi_max"] < drift["shap_psi_max"]


def test_ranking_check():
    base = {"mean_abs_shap_ranking": dict.fromkeys(FEATURES, 0)}
    assert compare(base, base)["passed"]
    swapped = {"mean_abs_shap_ranking": dict.fromkeys(FEATURES[::-1], 0)}
    assert not compare(base, swapped)["passed"]


def test_small_batch_not_evaluated(ctx):
    assets, X, y = ctx
    rep = build_report(X.head(5), assets=assets, evidently=False)
    assert rep["status"] == "insuffisant"
