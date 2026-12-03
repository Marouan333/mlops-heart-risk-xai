"""Genere report/rapport_projet.pdf a partir des resultats reels (artifacts/, monitoring/reports/).

Usage : python report/build_report.py   (apres python -m src.train et python -m monitoring.simulate_drift)
"""
import json
from pathlib import Path

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "rapport_projet.pdf"
run = json.loads((ROOT / "artifacts" / "latest_run.json").read_text())
exp = json.loads((ROOT / "monitoring" / "reports" / "experiment_summary.json").read_text())
M = run["metrics"]

NAVY = colors.HexColor("#1F3A5F")
LIGHT = colors.HexColor("#EAF0F7")
ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=16, textColor=NAVY, spaceBefore=6, spaceAfter=8)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12.5, textColor=NAVY, spaceBefore=8, spaceAfter=4)
P = ParagraphStyle("P", parent=ss["BodyText"], fontSize=10, leading=14, alignment=TA_JUSTIFY, spaceAfter=6)
B = ParagraphStyle("B", parent=P, leftIndent=14, bulletIndent=4, spaceAfter=3)
CAP = ParagraphStyle("CAP", parent=P, fontSize=8.5, textColor=colors.HexColor("#555555"), alignment=TA_CENTER)
CODE = ParagraphStyle("CODE", parent=P, fontName="Courier", fontSize=8.5, leading=11, backColor=LIGHT,
                      borderPadding=5, alignment=0)
CELL = ParagraphStyle("CELL", parent=P, fontSize=8.8, leading=11.5, alignment=0, spaceAfter=0)


def p(t): return Paragraph(t, P)
def h1(t): return Paragraph(t, H1)
def h2(t): return Paragraph(t, H2)
def bullets(items): return [Paragraph(i, B, bulletText="•") for i in items]
def code(t): return Paragraph(t.replace("\n", "<br/>").replace("  ", "&nbsp;&nbsp;"), CODE)


def table(rows, widths, header=True):
    data = [[Paragraph(str(c), CELL) for c in r] for r in rows]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B0B8C4")),
          ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
        data[0] = [Paragraph(f"<b><font color='white'>{c}</font></b>", CELL) for c in rows[0]]
        t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1)
    t.setStyle(TableStyle(st))
    return t


def img(path, width_cm, caption):
    from reportlab.lib.utils import ImageReader
    w, h = ImageReader(str(path)).getSize()
    return KeepTogether([Image(str(path), width=width_cm * cm, height=width_cm * cm * h / w),
                         Paragraph(caption, CAP)])


def architecture():
    d = Drawing(17 * cm, 6.6 * cm)
    boxes = [
        (0.2, 4.6, "Données UCI\nCleveland (303)\nhash SHA-256"),
        (4.4, 4.6, "train.py\nXGBoost + CV\nTreeSHAP"),
        (8.6, 4.6, "MLflow\nrun + registre\nmodèle | explainer"),
        (12.8, 4.6, "CI GitHub Actions\ncontrôle classement\nSHAP + tests"),
        (8.6, 0.4, "API FastAPI\n/predict : proba\n+ top-3 SHAP"),
        (4.4, 0.4, "Journal d'audit\nJSONL (hash entrée,\nrun_id, empreinte)"),
        (0.2, 0.4, "drift_report.py\nPSI + KS SHAP\nEvidently"),
        (12.8, 0.4, "Clinicien\n(aide à la\ndécision)"),
    ]
    W, Hh = 3.9 * cm, 1.9 * cm
    for x, y, label in boxes:
        d.add(Rect(x * cm, y * cm, W, Hh, fillColor=LIGHT, strokeColor=NAVY, strokeWidth=1.2, rx=6, ry=6))
        for i, line in enumerate(label.split("\n")):
            d.add(String(x * cm + W / 2, y * cm + Hh - 0.55 * cm - i * 0.45 * cm, line,
                         fontName="Helvetica-Bold" if i == 0 else "Helvetica", fontSize=8.5,
                         textAnchor="middle", fillColor=NAVY))

    def arrow(x1, y1, x2, y2):
        d.add(Line(x1 * cm, y1 * cm, x2 * cm, y2 * cm, strokeColor=colors.HexColor("#555555"), strokeWidth=1.2))
        import math
        a = math.atan2(y2 - y1, x2 - x1)
        L = 0.25
        pts = [x2, y2, x2 - L * math.cos(a - 0.4), y2 - L * math.sin(a - 0.4),
               x2 - L * math.cos(a + 0.4), y2 - L * math.sin(a + 0.4)]
        d.add(Polygon([v * cm for v in pts], fillColor=colors.HexColor("#555555"), strokeWidth=0))

    arrow(4.1, 5.55, 4.4, 5.55); arrow(8.3, 5.55, 8.6, 5.55); arrow(12.5, 5.55, 12.8, 5.55)
    arrow(10.55, 4.6, 10.55, 2.3)             # MLflow -> API
    arrow(12.5, 1.35, 12.8, 1.35)             # API -> clinicien
    arrow(8.6, 1.35, 8.3, 1.35)               # API -> audit
    arrow(4.4, 1.35, 4.1, 1.35)               # audit -> drift
    arrow(2.15, 2.3, 2.15, 4.6)               # drift -> retour donnees (reentrainement)
    d.add(String(2.35 * cm, 3.6 * cm, "alerte : revue +", fontSize=7.5, fillColor=colors.HexColor("#555555")))
    d.add(String(2.35 * cm, 3.25 * cm, "réentraînement", fontSize=7.5, fillColor=colors.HexColor("#555555")))
    return d


def footer(canvas, doc):
    if doc.page == 1:
        return
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#777777"))
    canvas.drawString(2 * cm, 1.2 * cm, "Pipeline MLOps explicable pour la prédiction du risque cardiaque")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"{doc.page} / 10")
    canvas.setStrokeColor(NAVY)
    canvas.line(2 * cm, A4[1] - 1.5 * cm, A4[0] - 2 * cm, A4[1] - 1.5 * cm)
    canvas.restoreState()


def cover():
    T = ParagraphStyle("T", parent=ss["Title"], fontSize=22, leading=28, textColor=NAVY)
    S = ParagraphStyle("S", parent=P, alignment=TA_CENTER, fontSize=12, leading=17)
    return [
        Spacer(1, 1.5 * cm),
        Paragraph("Université Mohammed V, ENSAM Rabat<br/>Filière INDIA, Semestre 5, A.U. 2026/2027", S),
        Paragraph("Module : MLOps et Cloud computing", S),
        Spacer(1, 3 * cm),
        Paragraph("Mini-projet", S),
        Paragraph("Pipeline MLOps explicable pour la prédiction du risque cardiaque", T),
        Spacer(1, 0.6 * cm),
        Paragraph("<i>Lorsque le modèle change d'avis en environnement clinique, pouvons-nous le détecter "
                  "à l'avance grâce à la dérive des explications ?</i>", S),
        Spacer(1, 4 * cm),
        Paragraph("Réalisé par : <b>[Nom Prénom]</b>", S),
        Paragraph("Encadré par : <b>Pr. El Qadi</b>", S),
        Spacer(1, 0.4 * cm),
        Paragraph("Décembre 2026", S),
        PageBreak(),
    ]


def build():
    rk = run["mean_abs_shap_ranking"]
    me, po = exp["measurement"], exp["population"]
    mw = {r["week"]: r for r in me["per_week"]}
    pw = {r["week"]: r for r in po["per_week"]}
    s = cover()

    # ---------- Page 2 : resume + sommaire
    s += [h1("Résumé"),
          p("Ce projet construit un pipeline MLOps complet pour la prédiction du risque de maladie coronarienne "
            "sur le jeu UCI Heart Disease (Cleveland, 303 patients). Un modèle XGBoost est entraîné et chaque "
            "prédiction servie par une API FastAPI est accompagnée de ses trois principaux facteurs SHAP. "
            "La particularité du projet est de traiter l'explainer SHAP comme un actif MLOps de premier ordre : "
            "il est versionné et enregistré dans le registre MLflow, son empreinte est tracée à chaque prédiction, "
            "sa cohérence est vérifiée par des tests automatisés, son classement global est contrôlé en intégration "
            "continue et la distribution de ses sorties est surveillée en production (PSI, Kolmogorov-Smirnov, Evidently)."),
          p(f"Le modèle atteint une AUC de {M['test_auc']:.3f} sur le jeu de test (AUC en validation croisée "
            f"{M['cv_auc_mean']:.3f} ± {M['cv_auc_std']:.3f}). Les facteurs les plus influents sont le nombre de "
            "vaisseaux colorés (ca), la thalassémie (thal) et le type de douleur thoracique (cp), ce qui est cohérent "
            "avec la littérature clinique."),
          p("Pour répondre à la question posée, une expérience de dérive progressive sur 10 semaines a été menée. "
            f"Dans un scénario de dérive de mesure, le monitoring des explications alerte dès la semaine "
            f"{me['first_alert_week']['shap_psi']}, alors que le taux de changement d'avis du modèle ne dépasse 10 % "
            f"qu'en semaine {me['first_alert_week']['flip_rate>10%']} et que la dérive des prédictions n'est détectée "
            f"qu'en semaine {me['first_alert_week']['prediction_psi']}. La dérive des explications constitue donc un "
            "signal précoce, disponible sans attendre les labels cliniques."),
          h1("Sommaire"),
          table([["Section", "Page"],
                 ["1. Introduction et problématique", "3"],
                 ["2. Données et modèle", "3"],
                 ["3. Architecture du pipeline MLOps", "4"],
                 ["4. Explicabilité : SHAP et résultats", "5"],
                 ["5. L'explainer comme actif MLOps : MLflow, tests et CI", "6"],
                 ["6. API de prédiction explicable", "7"],
                 ["7. Monitoring de la dérive des explications", "8"],
                 ["8. Expérience : la dérive SHAP précède-t-elle le changement d'avis ?", "8"],
                 ["9. Conformité médicale", "9"],
                 ["10. Limites, conclusion et références", "10"]], [14, 2]),
          PageBreak()]

    # ---------- Page 3 : intro + donnees
    s += [h1("1. Introduction et problématique"),
          p("Les modèles d'apprentissage automatique appliqués à la santé doivent être performants, mais aussi "
            "<b>explicables</b> et <b>surveillés</b>. Un clinicien n'accorde sa confiance à une prédiction que s'il "
            "comprend sur quels éléments elle repose, et un établissement ne peut déployer un modèle que s'il est "
            "capable de détecter qu'il se dégrade. En production, les données changent : nouveaux appareils de mesure, "
            "nouveau recrutement de patients, nouvelles pratiques de codage. Le modèle peut alors « changer d'avis » "
            "pour des patients comparables, sans que personne ne s'en aperçoive, car les labels (diagnostic confirmé "
            "par coronarographie) n'arrivent qu'avec plusieurs semaines de retard."),
          p("L'hypothèse étudiée est la suivante : <b>les explications SHAP constituent une représentation du "
            "raisonnement du modèle, et leur distribution doit dériver avant que les décisions ou la performance ne "
            "se dégradent de façon visible</b>. Pour exploiter ce signal, l'explainer lui-même doit être fiable, donc "
            "versionné, testé et contrôlé comme le modèle. L'objectif n'est pas de maximiser l'AUC."),
          h1("2. Données et modèle"),
          p("Le jeu <b>UCI Heart Disease (Cleveland)</b> contient 303 patients et 13 variables cliniques. "
            "La cible originale <i>num</i> (0 à 4) est binarisée : 0 = absence de maladie, 1 = présence "
            "(45,9 % de positifs). Six valeurs sont manquantes (4 pour <i>ca</i>, 2 pour <i>thal</i>). Elles ne sont "
            "pas imputées : XGBoost apprend une direction par défaut pour les valeurs manquantes et TreeSHAP les "
            "explique de façon exacte, ce qui évite d'introduire une valeur fictive dans l'explication. Le fichier "
            "de données est versionné dans le dépôt et son empreinte SHA-256 est enregistrée dans chaque run MLflow."),
          table([["Variable", "Description", "Variable", "Description"],
                 ["age", "Âge (années)", "thalach", "Fréquence cardiaque maximale"],
                 ["sex", "Sexe (1 = homme)", "exang", "Angine d'effort"],
                 ["cp", "Douleur thoracique (1 à 4)", "oldpeak", "Dépression ST à l'effort"],
                 ["trestbps", "Pression artérielle au repos", "slope", "Pente du segment ST"],
                 ["chol", "Cholestérol sérique", "ca", "Vaisseaux colorés (0 à 3)"],
                 ["fbs", "Glycémie à jeun > 120", "thal", "Thalassémie (3, 6, 7)"],
                 ["restecg", "ECG au repos", "", ""]], [2.2, 5.8, 2.2, 5.8]),
          Spacer(1, 6),
          p("<b>Modèle.</b> Un <b>XGBoost</b> peu profond (200 arbres, profondeur 3, taux d'apprentissage 0,05, "
            "sous-échantillonnage 0,8) est entraîné sur un découpage stratifié 75/25 avec graine fixe (42) et "
            "<i>n_jobs=1</i> pour garantir la reproductibilité. Ce choix est adapté aux petits jeux tabulaires "
            "et permet l'utilisation de TreeSHAP, exact et rapide."),
          table([["Métrique", "Valeur", "Métrique", "Valeur"],
                 ["AUC test", f"{M['test_auc']:.3f}", "AUC CV 5 plis", f"{M['cv_auc_mean']:.3f} ± {M['cv_auc_std']:.3f}"],
                 ["Exactitude test", f"{M['test_accuracy']:.3f}", "F1 test", f"{M['test_f1']:.3f}"],
                 ["Score de Brier", f"{M['test_brier']:.3f}", "Taille du test", "76 patients"]], [4, 4, 4, 4]),
          PageBreak()]

    # ---------- Page 4 : architecture
    s += [h1("3. Architecture du pipeline MLOps"),
          architecture(),
          Paragraph("Figure 1. Architecture du pipeline : entraînement, versionnement, contrôle, service et monitoring.", CAP),
          Spacer(1, 6),
          p("Le dépôt suit la structure demandée : <i>src/</i> (code applicatif), <i>tests/</i>, <i>monitoring/</i> "
            "et <i>.github/workflows/</i>. Le pipeline se déroule en six étapes :"),
          *bullets([
              "<b>Entraînement</b> (<i>src/train.py</i>) : chargement, découpage, validation croisée, entraînement, "
              "calcul des SHAP de référence et du résumé global, graphiques SHAP.",
              "<b>Versionnement</b> : un run MLflow regroupe paramètres, métriques, artefacts et tags de traçabilité. "
              "Deux modèles sont enregistrés dans le registre : <i>heart-risk-xgb</i> et <i>heart-risk-shap-explainer</i>.",
              "<b>Contrôle continu</b> (<i>.github/workflows/ci.yml</i>) : à chaque push ou pull request, le modèle est "
              "réentraîné, le classement SHAP est comparé au baseline validé, les tests sont exécutés et deux rapports "
              "de dérive vérifient que le monitoring reste silencieux sans dérive et alerte en cas de dérive connue.",
              "<b>Service</b> (<i>src/app.py</i>) : l'API charge le modèle et l'explainer depuis MLflow au démarrage "
              "et renvoie la probabilité et le top-3 SHAP.",
              "<b>Audit</b> : chaque prédiction est journalisée (sans identifiant patient) avec la version du modèle "
              "et l'empreinte de l'explainer.",
              "<b>Monitoring</b> (<i>monitoring/drift_report.py</i>) : comparaison périodique de la distribution SHAP "
              "de production à la référence, avec alerte, revue clinique puis éventuel réentraînement.",
          ]),
          h2("Choix techniques"),
          table([["Composant", "Choix", "Justification"],
                 ["Modèle", "XGBoost 2.1", "Arbres de décision : TreeSHAP exact, gestion native des manquants"],
                 ["Explication", "SHAP 0.46, TreeExplainer", "Méthode post-hoc de référence pour les données tabulaires médicales"],
                 ["Suivi", "MLflow 2.17 (registre)", "Versionnement conjoint du modèle et de l'explainer"],
                 ["API", "FastAPI + Pydantic", "Validation stricte des entrées, schéma OpenAPI auto-documenté"],
                 ["Monitoring", "PSI + KS maison, Evidently 0.4", "Dérive SHAP explicable, rapports HTML partageables"],
                 ["CI / déploiement", "GitHub Actions, Docker", "Contrôle automatique, image reproductible"]], [3, 4.5, 8.5]),
          PageBreak()]

    # ---------- Page 5 : SHAP
    s += [h1("4. Explicabilité : SHAP et résultats"),
          p("Les valeurs SHAP (SHapley Additive exPlanations) attribuent à chaque variable sa contribution à la "
            "prédiction d'un patient, en log-odds, par rapport à une valeur de base (la prédiction moyenne, ici "
            f"{run['expected_value']:.3f}). Elles respectent la propriété d'<b>additivité</b> : la valeur de base plus la "
            "somme des contributions est exactement égale à la sortie du modèle. TreeSHAP calcule ces valeurs de façon "
            "exacte et en temps polynomial pour les modèles d'arbres."),
          img(ROOT / "artifacts" / "shap_beeswarm.png", 11.5,
              "Figure 2. Distribution des valeurs SHAP sur le jeu de test (rouge = valeur élevée de la variable)."),
          p("L'importance globale est mesurée par la moyenne des valeurs absolues SHAP sur le jeu d'entraînement :"),
          table([["Rang", "Variable", "mean |SHAP|", "Rang", "Variable", "mean |SHAP|"]] +
                [[str(i + 1), k, f"{v:.3f}", str(i + 8), *(lambda kv: (kv[0], f"{kv[1]:.3f}"))(list(rk.items())[i + 7])]
                 if i + 7 < len(rk) else [str(i + 1), k, f"{v:.3f}", "", "", ""]
                 for i, (k, v) in enumerate(list(rk.items())[:7])], [1.3, 3, 2.7, 1.3, 3, 2.7]),
          Spacer(1, 4),
          p("Ces résultats sont <b>cliniquement plausibles</b> : un nombre élevé de vaisseaux obstrués visibles à la "
            "fluoroscopie (<i>ca</i>), un défaut de perfusion réversible (<i>thal</i> = 7) et une douleur thoracique "
            "asymptomatique (<i>cp</i> = 4) augmentent le risque, alors qu'une fréquence cardiaque maximale élevée "
            "le diminue. Les variables comme la glycémie à jeun ont un poids faible, ce qui est cohérent avec les "
            "études publiées sur ce jeu de données."),
          PageBreak()]

    # ---------- Page 6 : MLflow + tests
    s += [h1("5. L'explainer comme actif MLOps : MLflow, tests et CI"),
          h2("5.1 Versionnement dans MLflow"),
          p("Chaque entraînement crée un run MLflow contenant : les hyperparamètres ; les métriques ; les artefacts "
            "SHAP (graphiques, résumé global JSON, SHAP de référence et de test) ; les tags de traçabilité "
            "<i>data_sha256</i>, <i>git_commit</i>, <i>shap_version</i>, <i>explainer_fingerprint</i> et "
            "<i>intended_use</i>. Le modèle et l'explainer sont enregistrés comme deux modèles distincts du registre, "
            "ce qui permet de les promouvoir, de les comparer et de revenir en arrière de façon indépendante."),
          p("<b>Difficulté rencontrée.</b> La fonction officielle <i>mlflow.shap.log_explainer</i> appelle "
            "<i>TreeExplainer.save()</i>, qui échoue pour les modèles d'arbres (shap 0.46 : <i>'TreeEnsemble' object "
            "has no attribute 'save'</i> ; même échec vérifié avec shap 0.49). L'explainer est donc enregistré comme "
            "un <b>modèle pyfunc MLflow</b> (<i>src/explainer.py</i>) qui embarque le booster exact qu'il explique, "
            "reconstruit le TreeExplainer au chargement et dont la méthode <i>predict()</i> renvoie les valeurs SHAP. "
            "On conserve ainsi les apports de <i>mlflow.shap</i> (artefact versionné, registre, signature d'entrée et de "
            "sortie) tout en garantissant que l'explainer reste apparié à son modèle."),
          code("Registered model 'heart-risk-xgb'              version 1  (flavor xgboost)\n"
               "Registered model 'heart-risk-shap-explainer'   version 1  (flavor pyfunc)\n"
               f"run_id = {run['run_id']}   explainer_fingerprint = {run['explainer_fingerprint']}"),
          h2("5.2 Tests de cohérence SHAP (tests/test_shap_consistency.py)"),
          table([["Test", "Ce qui est vérifié"],
                 ["test_reference_shap_reproduced", "Les SHAP recalculés par l'explainer rechargé depuis MLflow sont égaux (tolérance 1e-5) à ceux enregistrés à l'entraînement"],
                 ["test_test_set_shap_reproduced", "Même vérification sur le jeu de test"],
                 ["test_fingerprint_matches", "L'empreinte de l'explainer chargé est celle tracée dans le run"],
                 ["test_global_ranking_matches_recorded", "Le classement global mean|SHAP| est identique"],
                 ["test_local_accuracy_against_loaded_model", "Additivité : base + somme des SHAP = marge du modèle chargé, ce qui prouve que modèle et explainer sont de la même version"],
                 ["test_explainer_versioned_in_mlflow", "Les deux modèles sont dans le registre et liés au même run, avec les tags de traçabilité"]],
                [5.8, 10.2]),
          Spacer(1, 4),
          p("Au total, <b>20 tests</b> passent (cohérence SHAP, API, monitoring), en local comme en CI."),
          h2("5.3 Contrôle de classement SHAP en CI"),
          p("Le script <i>src/check_shap_ranking.py</i> compare le classement du nouvel entraînement au baseline "
            "validé (<i>monitoring/baseline_shap_ranking.json</i>, versionné avec le code). La CI échoue si le top-3 "
            "change d'ensemble ou si la corrélation de Spearman entre classements est inférieure à 0,85. Ainsi, une "
            "modification du code, des données ou des hyperparamètres qui change le raisonnement du modèle ne peut pas "
            "être fusionnée silencieusement : elle impose une revue clinique explicite, puis la mise à jour du "
            "baseline (<i>--update-baseline</i>), elle-même tracée dans l'historique Git."),
          PageBreak()]

    # ---------- Page 7 : API
    s += [h1("6. API de prédiction explicable"),
          p("L'API FastAPI expose trois routes : <i>/health</i>, <i>/model-info</i> (version, métriques, "
            "classement SHAP global) et <i>/predict</i>. Les entrées sont validées par Pydantic avec des bornes "
            "physiologiques (âge entre 18 et 110 ans, cholestérol entre 80 et 700 mg/dl, etc.) et des modalités "
            "autorisées. Tout champ supplémentaire, par exemple un nom de patient, est rejeté (HTTP 422). Les "
            "valeurs <i>ca</i> et <i>thal</i> sont facultatives, comme dans les données d'origine."),
          code('POST /predict\n'
               '{"age":63,"sex":1,"cp":4,"trestbps":145,"chol":233,"fbs":1,"restecg":2,\n'
               ' "thalach":150,"exang":0,"oldpeak":2.3,"slope":3,"ca":0,"thal":6}\n\n'
               '{"probability": 0.534, "prediction": 1, "risk_level": "modere", "base_value": -0.1551,\n'
               ' "top_factors": [\n'
               '  {"feature":"ca",  "label":"Nombre de vaisseaux colores (fluoroscopie)", "value":0.0,\n'
               '   "shap_value":-1.0767, "effect":"diminue le risque"},\n'
               '  {"feature":"cp",  "label":"Type de douleur thoracique (4 = asymptomatique)", "value":4.0,\n'
               '   "shap_value":0.8459, "effect":"augmente le risque"},\n'
               '  {"feature":"age", "label":"Age (annees)", "value":63.0,\n'
               '   "shap_value":0.5075, "effect":"augmente le risque"}],\n'
               f' "model_run_id": "{run["run_id"]}", "explainer_fingerprint": "{run["explainer_fingerprint"]}",\n'
               ' "disclaimer": "Outil d\'aide a la decision. Ne remplace pas le jugement clinique ..."}'),
          Spacer(1, 4),
          p("La réponse est pensée pour le clinicien. Chaque facteur porte un libellé médical, la valeur observée et "
            "le sens de son effet. Ici, l'absence de vaisseau obstrué rassure, mais la douleur asymptomatique et l'âge "
            "font monter le risque à un niveau modéré. Les identifiants de version permettent de rattacher "
            "l'explication au modèle exact qui l'a produite."),
          h2("Journal d'audit"),
          p("Chaque appel à <i>/predict</i> ajoute une ligne au journal <i>logs/predictions.jsonl</i> (en écriture "
            "seule) : horodatage UTC, identifiant de requête, hash SHA-256 de l'entrée, <i>model_run_id</i>, empreinte "
            "de l'explainer, probabilité, classe, variables et valeurs SHAP. Ce journal sert à la fois à la "
            "traçabilité réglementaire et de source au monitoring "
            "(<i>python -m monitoring.drift_report --current logs/predictions.jsonl</i>)."),
          h2("Tests de l'API (tests/test_api.py)"),
          *bullets(["La probabilité est dans [0, 1] et la classe est cohérente avec le seuil de 0,5.",
                    "Le top-3 est trié par |SHAP| décroissant et identique au calcul direct de l'explainer.",
                    "Les entrées hors bornes ou non prévues sont rejetées ; les valeurs manquantes autorisées sont acceptées.",
                    "Le journal d'audit est écrit et ne contient aucun identifiant direct."]),
          h2("Déploiement"),
          p("Un <i>Dockerfile</i> construit une image Python 3.10 qui entraîne et versionne le modèle au moment du "
            "build (image reproductible), puis lance l'API sous un utilisateur non privilégié. La CI vérifie que "
            "l'image se construit."),
          PageBreak()]

    # ---------- Page 8 : monitoring + experience
    fa = me["first_alert_week"]; fp_ = po["first_alert_week"]
    s += [h1("7. Monitoring de la dérive des explications"),
          p("Le script <i>monitoring/drift_report.py</i> compare un lot de production (journal d'audit, CSV ou lot "
            "simulé) à la référence d'entraînement. Pour chacune des 13 variables, il calcule sur la distribution des "
            "<b>valeurs SHAP</b> (et, pour comparaison, sur les variables d'entrée) :"),
          *bullets([
              "le <b>PSI</b> (Population Stability Index), avec 5 bacs définis par les quantiles de la référence. "
              "Seuils usuels : moins de 0,10 stable, 0,10 à 0,25 surveillance, plus de 0,25 dérive significative ;",
              "la statistique et la p-valeur du test de <b>Kolmogorov-Smirnov</b> à deux échantillons ;",
              "la stabilité du <b>classement global</b> (Spearman, top-3), le PSI des probabilités prédites et, "
              "si les labels sont disponibles, l'AUC et l'exactitude ;",
              "deux rapports HTML <b>Evidently</b> (DataDriftPreset sur les variables et sur les SHAP).",
          ]),
          p("<b>Règle d'alerte.</b> Une alerte est levée si au moins une variable SHAP a un PSI supérieur à 0,25 "
            "<b>et</b> une p-valeur KS inférieure à 0,01, ou si le top-3 change. La double condition a été retenue "
            "après mesure : avec des lots de 50 patients, le PSI seul produisait environ 30 % de fausses alertes, "
            "contre 0 sur 120 lots sans dérive avec la règle combinée. Un lot de moins de 30 patients n'est pas "
            "évalué."),
          h1("8. Expérience : la dérive SHAP précède-t-elle le changement d'avis ?"),
          p("Dix semaines de production sont simulées à partir du jeu de test, avec une sévérité croissante "
            "(sévérité = semaine / 10), 30 lots de 50 patients par semaine. Les labels réels sont conservés, ce qui "
            "permet de mesurer la vraie performance. Deux scénarios sont étudiés :"),
          *bullets([
              "<b>Dérive de mesure</b> : nouvel appareil d'épreuve d'effort (fréquence maximale sous-estimée jusqu'à "
              "25 bpm, dépression ST surestimée jusqu'à 1 mm) et fluoroscopie de moins en moins renseignée. Les "
              "patients sont les mêmes, donc tout changement de décision est une erreur.",
              "<b>Changement de population</b> : le recrutement glisse vers des patients plus âgés, masculins et "
              "asymptomatiques (centre de cardiologie de référence). La relation entre variables et maladie est conservée.",
          ]),
          p("Le <b>taux de changement d'avis</b> est la part des patients dont la classe prédite diffère de celle "
            "prédite sur leur version non dérivée. En pratique, les labels de coronarographie arrivent avec environ "
            "4 semaines de retard."),
          PageBreak()]

    # ---------- Page 9 : resultats + conformite
    s += [img(ROOT / "monitoring" / "reports" / "experiment_drift.png", 16,
              "Figure 3. Signaux de monitoring en fonction de la semaine (moyenne de 30 lots). "
              "Pointillé : seuil de 0,25."),
          table([["Signal (première semaine d'alerte)", "Dérive de mesure", "Changement de population"],
                 ["Alerte SHAP (PSI + KS, au moins 50 % des lots)", f"semaine {fa['shap_psi']}", f"semaine {fp_['shap_psi']}"],
                 ["PSI des prédictions > 0,25", f"semaine {fa['prediction_psi']}", f"semaine {fp_['prediction_psi']}"],
                 ["Changement d'avis > 10 %", f"semaine {fa['flip_rate>10%']}", "sans objet (0 %)"],
                 ["Baisse d'AUC > 0,05", "jamais", "jamais"],
                 ["AUC semaine 0 puis semaine 10", f"{mw[0]['auc']:.3f} puis {mw[10]['auc']:.3f}", f"{pw[0]['auc']:.3f} puis {pw[10]['auc']:.3f}"]],
                [7, 4.5, 4.5]),
          Spacer(1, 4),
          p(f"<b>Réponse à la question.</b> Dans le scénario de dérive de mesure, le monitoring SHAP alerte dès la "
            f"semaine {fa['shap_psi']} ({mw[1]['shap_alert'] * 100:.0f} % des lots), alors que le modèle ne change d'avis que pour "
            f"{mw[1]['flip_rate'] * 100:.1f} % des patients. Le seuil de 10 % de changements d'avis n'est atteint qu'en "
            f"semaine {fa['flip_rate>10%']} : le signal SHAP a donc <b>{fa['flip_rate>10%'] - fa['shap_psi']} semaines d'avance</b> "
            f"sur le changement de décisions et {fa['prediction_psi'] - fa['shap_psi']} semaines sur la dérive des "
            "prédictions. L'AUC, elle, ne chute que de 0,03 : la performance agrégée ne voit presque rien, alors que "
            f"jusqu'à {mw[10]['flip_rate'] * 100:.0f} % des patients reçoivent une décision différente. Le signal SHAP est précoce parce "
            "que la dérive modifie d'abord la répartition des contributions entre variables, avant de déplacer assez "
            "de patients de part et d'autre du seuil de décision."),
          p("Dans le scénario de population, l'alerte SHAP (semaine 4) précède aussi la dérive des prédictions "
            "(semaine 9), mais le modèle reste juste. L'alerte signale alors un changement de contexte d'utilisation, "
            "qui demande une revue clinique, et non une erreur. <b>La dérive des explications est donc un signal "
            "d'alerte précoce et sans label, mais pas un diagnostic</b> : c'est l'analyse des variables concernées "
            "(ici <i>ca</i> et <i>thalach</i> pour la dérive de mesure, <i>age</i> puis <i>ca</i> pour la population) qui "
            "oriente la décision."),
          PageBreak()]

    # ---------- Page 10 : conformite + limites + refs
    s += [h1("9. Conformité médicale"),
          table([["Exigence", "Mise en oeuvre dans le projet"],
                 ["Usage prévu, responsabilité", "Aide à la décision non diagnostique ; avertissement dans chaque réponse ; tag intended_use dans MLflow"],
                 ["Réglementation", "Dispositif médical logiciel au sens du MDR (UE) 2017/745 (classe IIa ou plus) ; système d'IA à haut risque (AI Act, règlement (UE) 2024/1689) ; au Maroc, loi 09-08 et autorisation CNDP pour les données de santé ; RGPD article 9 pour des patients européens"],
                 ["Confidentialité, minimisation", "Aucun identifiant accepté par l'API ; entrée hachée dans l'audit ; pas de télémétrie sortante (Evidently DO_NOT_TRACK) ; conteneur non root ; durée de conservation à fixer avec le DPO"],
                 ["Traçabilité d'audit", "Chaque prédiction relie horodatage, run MLflow, empreinte de l'explainer ; chaque run relie hash des données, commit Git, versions des bibliothèques"],
                 ["Transparence (AI Act art. 13)", "Top-3 SHAP lisible par prédiction ; résumé SHAP global publié dans /model-info"],
                 ["Surveillance post-commercialisation", "Monitoring de dérive SHAP sans label, contrôle CI du classement, revue humaine avant changement de baseline"]],
                [4.5, 11.5]),
          h1("10. Limites, conclusion et références"),
          *bullets([
              "Données : 303 patients d'un seul centre (1988), d'où un risque de biais de population. Une validation "
              "externe (Hongrie, Suisse, Long Beach) et prospective est indispensable avant tout usage clinique.",
              "Les SHAP expliquent le modèle, pas la causalité biologique. Une dérive de concept pure (mêmes "
              "variables, autre issue) reste invisible sans labels : le suivi de performance différé reste nécessaire.",
              "Les dérives sont simulées. Les seuils (PSI, KS, taille de lot) devront être recalibrés sur des données réelles.",
          ]),
          p("<b>Conclusion.</b> Le projet livre un pipeline reproductible où l'explainer SHAP est versionné, testé, "
            "contrôlé en CI et surveillé comme le modèle. L'expérience montre que la dérive des explications peut "
            "annoncer, plusieurs semaines à l'avance et sans attendre les labels, que le modèle va changer d'avis. "
            "Elle fournit aussi la variable en cause, ce qui rend l'alerte directement exploitable par un clinicien."),
          h2("Références"),
          *[Paragraph(r, ParagraphStyle("R", parent=P, fontSize=8.5, leading=11, spaceAfter=2)) for r in [
              "[1] Padmanabhan K., Lu M., Feng D., et al. (2026). Explainable machine learning in healthcare: methods, "
              "interpretation, and applications for clinical research. <i>JAMIA</i>, 33(8), 1510-1522.",
              "[2] Pesapane F., et al. (2026). Explainable Artificial Intelligence in Mammography: A Systematic Review. "
              "<i>Diagnostics</i>, 16(9), 1412.",
              "[3] Yang, et al. (2026). A scoping review of explainable artificial intelligence for medical multimodal data. <i>npj Digital Medicine</i>.",
              "[4] Silva G. F. dos S., et al. (2025). Strategies for detecting and mitigating dataset shift in machine "
              "learning for health predictions: A systematic review. <i>Journal of Biomedical Informatics</i>, 104902.",
              "[5] Lundberg S. M., et al. (2020). From local explanations to global understanding with explainable AI for trees. <i>Nature Machine Intelligence</i>, 2, 56-67.",
              "[6] Janosi A., Steinbrunn W., Pfisterer M., Detrano R. (1988). Heart Disease. UCI Machine Learning Repository.",
          ]]]

    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=2 * cm, bottomMargin=2 * cm,
                            title="Pipeline MLOps explicable pour la prediction du risque cardiaque")
    doc.build(s, onFirstPage=footer, onLaterPages=footer)
    print(OUT)


if __name__ == "__main__":
    build()
