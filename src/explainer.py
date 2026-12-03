"""L'explainer SHAP comme actif MLflow versionne (flavor pyfunc).

Pourquoi pas mlflow.shap.log_explainer ? Il delegue a TreeExplainer.save(), qui echoue pour
les modeles d'arbres (shap 0.46 : 'TreeEnsemble' object has no attribute 'save' ; shap 0.49 :
'Unsupported encoder type'). On versionne donc un pyfunc qui embarque le booster XGBoost
exact qu'il explique et reconstruit le TreeExplainer au chargement. predict() renvoie les SHAP.
"""
from __future__ import annotations

import mlflow.pyfunc
import numpy as np
import pandas as pd


class ShapExplainerModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        import shap
        import xgboost as xgb

        booster = xgb.Booster()
        booster.load_model(context.artifacts["booster"])
        self.explainer = shap.TreeExplainer(booster)

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        return pd.DataFrame(self.shap_values(model_input), columns=model_input.columns)

    # API identique a shap.TreeExplainer pour l'API et les tests
    def shap_values(self, X: pd.DataFrame) -> np.ndarray:
        import xgboost as xgb

        return self.explainer.shap_values(xgb.DMatrix(X, feature_names=list(X.columns)))

    @property
    def expected_value(self) -> float:
        return float(np.ravel(self.explainer.expected_value)[0])


def load_explainer(uri: str) -> ShapExplainerModel:
    return mlflow.pyfunc.load_model(uri).unwrap_python_model()
