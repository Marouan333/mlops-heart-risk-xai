# Pipeline MLOps explicable pour la prediction du risque cardiaque

Mini-projet MLOps et Cloud computing (ENSAM Rabat, filiere INDIA, Pr. El Qadi).

Realise par Marouan Ezbakhe et Mohammed Hamdouch.

Un modele XGBoost predit le risque de maladie coronarienne (UCI Heart Disease, Cleveland).
Chaque prediction est accompagnee de ses 3 principaux facteurs SHAP. L'explainer SHAP est
traite comme un actif MLOps a part entiere : il est versionne dans MLflow, controle en CI et
surveille en production.

Question de recherche : **lorsque le modele "change d'avis" en environnement clinique,
peut-on le detecter a l'avance grace a la derive des explications ?**
Reponse obtenue (section Resultats) : oui pour une derive de mesure, avec 6 semaines d'avance
sur le changement de decisions et 7 semaines sur la derive des predictions.

## Demarrage en 3 commandes

```bash
pip install -r requirements.txt
python -m src.train
uvicorn src.app:app --port 8000
```

Puis ouvrir http://localhost:8000/docs, ou :

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"age":63,"sex":1,"cp":4,"trestbps":145,"chol":233,"fbs":1,"restecg":2,"thalach":150,"exang":0,"oldpeak":2.3,"slope":3,"ca":0,"thal":6}'
```

Reponse (extrait) :

```json
{
  "probability": 0.534, "prediction": 1, "risk_level": "modere", "base_value": -0.1551,
  "top_factors": [
    {"feature": "ca", "label": "Nombre de vaisseaux colores (fluoroscopie)", "value": 0.0, "shap_value": -1.0767, "effect": "diminue le risque"},
    {"feature": "cp", "label": "Type de douleur thoracique (4 = asymptomatique)", "value": 4.0, "shap_value": 0.8459, "effect": "augmente le risque"},
    {"feature": "age", "label": "Age (annees)", "value": 63.0, "shap_value": 0.5075, "effect": "augmente le risque"}
  ],
  "model_run_id": "...", "explainer_fingerprint": "...", "disclaimer": "Outil d'aide a la decision..."
}
```

Avec Docker : `docker build -t heart-risk-api . && docker run -p 8000:8000 heart-risk-api`.

## Structure

```
data/processed.cleveland.data      jeu UCI Cleveland (303 patients), versionne + hash SHA-256 trace dans MLflow
src/data.py                        chargement, libelles cliniques, chargement modele + explainer depuis MLflow
src/train.py                       entrainement XGBoost, resume SHAP global, enregistrement MLflow
src/explainer.py                   l'explainer SHAP comme modele MLflow (pyfunc) versionne
src/app.py                         API FastAPI : /predict, /health, /model-info, journal d'audit
src/check_shap_ranking.py          controle CI du classement SHAP global
monitoring/drift_report.py         PSI + KS sur la distribution SHAP, rapports Evidently
monitoring/simulate_drift.py       experience : derive progressive sur 10 semaines
monitoring/baseline_shap_ranking.json   classement SHAP valide (reference du controle CI)
tests/                             coherence SHAP, API, monitoring (20 tests)
.github/workflows/ci.yml           pipeline CI
report/rapport.tex, rapport.pdf     rapport du projet (LaTeX, 10 pages ; compiler : cd report && pdflatex rapport.tex x2)
```

## Pipeline MLOps

1. **Entrainement** (`python -m src.train`) : split stratifie 75/25 (graine 42), validation croisee
   5 plis, XGBoost (`max_depth=3`, 200 arbres). Les valeurs manquantes (`ca`, `thal`) sont
   laissees a XGBoost et TreeSHAP, qui les gerent nativement.
2. **Explications** : `shap.TreeExplainer` (sortie en log-odds). On calcule les SHAP de reference
   (jeu d'entrainement) et de test, le classement global mean|SHAP| et une empreinte
   (`explainer_fingerprint`, hash des SHAP de reference).
3. **Versionnement MLflow** : un run contient les parametres, les metriques, les tags de tracabilite
   (`data_sha256`, `git_commit`, `explainer_fingerprint`, `shap_version`) et les graphes SHAP.
   Deux modeles sont enregistres dans le registre : `heart-risk-xgb` (flavor xgboost) et
   `heart-risk-shap-explainer` (flavor pyfunc, qui embarque le booster exact qu'il explique).
4. **Controle CI** (`.github/workflows/ci.yml`) : reentrainement, puis controle bloquant du
   classement SHAP (le top-3 doit rester le meme ensemble et la correlation de Spearman doit
   etre >= 0.85 face au baseline valide), puis tests, puis deux rapports de derive : un lot
   sans derive (ne doit pas alerter) et un lot derive (doit alerter).
5. **Service** : l'API recharge modele et explainer depuis MLflow et renvoie probabilite,
   niveau de risque, top-3 SHAP lisibles, version du modele et empreinte de l'explainer.
6. **Monitoring** : `python -m monitoring.drift_report --current logs/predictions.jsonl`
   compare la distribution SHAP de production a la reference (PSI et KS par variable,
   stabilite du classement, PSI des predictions, performance si labels) et produit deux
   rapports HTML Evidently (variables et SHAP).

Mettre a jour le baseline apres une revue clinique : `python -m src.train --update-baseline`.

### Pourquoi l'explainer n'utilise pas `mlflow.shap.log_explainer`

`mlflow.shap.log_explainer` appelle `TreeExplainer.save()`, qui echoue pour les modeles
d'arbres (shap 0.46 : `'TreeEnsemble' object has no attribute 'save'`, shap 0.49 :
`Unsupported encoder type`). L'explainer est donc enregistre comme modele pyfunc MLflow
(`src/explainer.py`). On conserve ce que `mlflow.shap` apporte (artefact versionne, registre,
signature, `predict()` qui renvoie les SHAP) et on garantit en plus que l'explainer reste
apparie au modele qu'il explique (test d'additivite).

## Monitoring de la derive des explications

- **PSI** par variable SHAP, 5 bacs quantiles de la reference (seuils : 0.10 surveillance,
  0.25 derive significative).
- **KS** a deux echantillons par variable SHAP.
- **Regle d'alerte** : PSI > 0.25 **et** p(KS) < 0.01 sur au moins une variable, ou top-3 SHAP
  modifie. Un lot de moins de 30 patients n'est pas evalue. Sur 120 lots sans derive, cette regle ne donne aucune fausse alerte, alors que le
  PSI seul en donnait 30 %.
- Evidently `DataDriftPreset` sur les variables et sur les SHAP (telemetrie desactivee).

### Resultats (`python -m monitoring.simulate_drift`)

Derive progressive sur 10 semaines, 30 lots de 50 patients par semaine, issus du jeu de test :

| Scenario | Alerte SHAP | Alerte PSI prediction | Changement d'avis > 10 % | Baisse AUC > 0.05 |
|---|---|---|---|---|
| Derive de mesure (appareil d'effort, fluoroscopie non renseignee) | semaine 1 | semaine 8 | semaine 7 | jamais (0.92 vers 0.89) |
| Changement de population (patients plus ages, asymptomatiques) | semaine 4 | semaine 9 | sans objet | jamais |

![experience](monitoring/reports/experiment_drift.png)

## Conformite medicale

- **Usage prevu** : aide a la decision, non diagnostique. Chaque reponse de l'API porte cet
  avertissement. Dans l'UE, un tel logiciel serait un dispositif medical (MDR 2017/745,
  classe IIa ou plus) et un systeme d'IA a haut risque (AI Act). Au Maroc, il releve de la
  loi 09-08 (CNDP) pour les donnees de sante.
- **Minimisation et confidentialite** : l'API n'accepte aucun identifiant patient
  (`extra="forbid"`, un champ `patient_name` est rejete). Le journal d'audit stocke un hash
  SHA-256 de l'entree. Les variables cliniques et les SHAP ne sont gardes que pour le
  monitoring, avec une duree de conservation a definir avec le DPO. Aucune telemetrie ne sort
  (Evidently `DO_NOT_TRACK`).
- **Tracabilite d'audit** : chaque prediction enregistre l'horodatage, l'id de requete,
  l'id du run MLflow et l'empreinte de l'explainer. On peut donc retrouver le modele, les
  donnees (hash), le code (commit) et l'explainer qui ont produit une explication.
- **Validation des entrees** : bornes physiologiques et modalites autorisees (HTTP 422 sinon).
- **Limites** : 303 patients d'un seul centre (1988), donc validation externe obligatoire
  avant tout usage. Les SHAP expliquent le modele, pas la causalite clinique. Une derive de
  concept pure (meme X, autre y) n'est pas visible sans labels.

## Tests

```bash
pytest -v                          # 20 tests (necessite python -m src.train)
python -m src.check_shap_ranking   # controle du classement SHAP
```
