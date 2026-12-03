"""Les SHAP produits par l'explainer recharge depuis MLflow doivent etre identiques
a ceux enregistres a l'entrainement (sinon l'explication servie en production n'est pas auditable)."""
import mlflow.artifacts
import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from src.data import ARTIFACTS, FEATURES, load_assets, mean_abs_ranking
from src.train import EXPLAINER_NAME, MODEL_NAME, fingerprint


@pytest.fixture(scope="module")
def assets():
    return load_assets()


def test_reference_shap_reproduced(assets):
    X = pd.read_csv(ARTIFACTS / "reference_features.csv")
    recorded = pd.read_csv(ARTIFACTS / "reference_shap.csv")[FEATURES].to_numpy()
    recomputed = np.asarray(assets["explainer"].shap_values(X))
    np.testing.assert_allclose(recomputed, recorded, atol=1e-5)


def test_test_set_shap_reproduced(assets):
    X = pd.read_csv(ARTIFACTS / "test_set.csv")[FEATURES]
    recorded = pd.read_csv(ARTIFACTS / "test_shap.csv")[FEATURES].to_numpy()
    np.testing.assert_allclose(np.asarray(assets["explainer"].shap_values(X)), recorded, atol=1e-5)


def test_fingerprint_matches(assets):
    X = pd.read_csv(ARTIFACTS / "reference_features.csv")
    assert fingerprint(np.asarray(assets["explainer"].shap_values(X))) == assets["info"]["explainer_fingerprint"]


def test_global_ranking_matches_recorded(assets):
    X = pd.read_csv(ARTIFACTS / "reference_features.csv")
    ranking = mean_abs_ranking(assets["explainer"].shap_values(X))
    assert list(ranking) == list(assets["info"]["mean_abs_shap_ranking"])


def test_local_accuracy_against_loaded_model(assets):
    """Additivite SHAP : base + somme des contributions = marge (log-odds) du modele charge.
    Garantit que l'explainer et le modele servis appartiennent a la meme version."""
    X = pd.read_csv(ARTIFACTS / "test_set.csv")[FEATURES]
    sv = np.asarray(assets["explainer"].shap_values(X))
    base = float(np.ravel(assets["explainer"].expected_value)[0])
    margin = assets["model"].predict(X, output_margin=True)
    np.testing.assert_allclose(base + sv.sum(axis=1), margin, atol=1e-4)
    assert base == pytest.approx(assets["info"]["expected_value"], abs=1e-6)


def test_explainer_versioned_in_mlflow(assets):
    client = MlflowClient(tracking_uri=assets["info"]["tracking_uri"])
    run = client.get_run(assets["info"]["run_id"])
    assert run.data.tags["explainer_fingerprint"] == assets["info"]["explainer_fingerprint"]
    assert "data_sha256" in run.data.tags
    for name in (MODEL_NAME, EXPLAINER_NAME):
        versions = client.search_model_versions(f"name='{name}'")
        assert any(v.run_id == run.info.run_id for v in versions), name
    summary = mlflow.artifacts.load_dict(f"runs:/{run.info.run_id}/shap/shap_global_summary.json")
    assert summary["top3"] == assets["info"]["top3"]
