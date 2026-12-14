# customer-churn-mlops

TP MLOps : prédiction du désabonnement (Telco Customer Churn), avec optimisation par Optuna
et suivi des expériences dans MLflow.

## Contenu

| Fichier | Rôle |
|---|---|
| `PreTraitement/main.py` | Analyse exploratoire, nettoyage, découpage commun 70 / 15 / 15 (graine 42) |
| `RandomForest/optimize_random_forest.py` | Étude Optuna `study_RandomForest`, 30 trials |
| `RegressionLogistique/optimize_logistic_regression.py` | Étude Optuna `study_LogisticRegression`, 30 trials |
| `evaluation_finale.py` | Comparaison, réentraînement, évaluation sur le test, Model Registry |
| `Resultats/` | Sorties de l'évaluation finale |

## Installation

Télécharger le jeu de données [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
et placer `WA_Fn-UseC_-Telco-Customer-Churn.csv` à la racine du projet (les CSV ne sont pas versionnés).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Sous macOS ou Linux : `source .venv/bin/activate`. Versions testées avec Python 3.14.

## Serveur MLflow

À lancer à la racine du projet, dans un terminal qui reste ouvert :

```powershell
mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db
```

- Interface : <http://127.0.0.1:5000>
- Expérience : `Telco_Customer_Churn_Optuna`
- Métadonnées et registre : `mlflow.db` ; artefacts : `mlartifacts/` (tous deux hors Git)

## Reproduire le meilleur modèle

Dans un second terminal, environnement activé, dans cet ordre :

```powershell
python PreTraitement/main.py
python RandomForest/optimize_random_forest.py
python RegressionLogistique/optimize_logistic_regression.py
python evaluation_finale.py
```

Le dernier script prend la dernière étude terminée de chaque modèle, retient le meilleur F1 de
validation, réentraîne sur train + validation, évalue sur le test et enregistre le résultat dans le
registre sous le nom `TelcoChurn_BestModel`. Les graines sont fixées (découpage, modèles, TPE d'Optuna).

Recharger le modèle enregistré (il contient le prétraitement et attend les données nettoyées) :

```python
import mlflow

mlflow.set_tracking_uri("http://127.0.0.1:5000")
model = mlflow.sklearn.load_model("models:/TelcoChurn_BestModel/latest")
```

## Résultats

| Meilleur trial (validation) | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Random Forest (trial 10) | 0,756 | 0,528 | 0,776 | **0,628** | 0,835 |
| Logistic Regression (trial 15) | 0,746 | 0,515 | 0,776 | 0,619 | 0,829 |

Modèle retenu : **Random Forest** (`n_estimators=270`, `max_depth=10`, `min_samples_split=17`,
`min_samples_leaf=4`, `max_features="sqrt"`, `class_weight="balanced"`).

| Évaluation sur le test | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Random Forest réentraîné sur train + validation | 0,762 | 0,533 | 0,807 | 0,642 | 0,848 |
