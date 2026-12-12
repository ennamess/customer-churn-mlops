
import sys
import tempfile
import warnings
from pathlib import Path

# Rend le dossier PreTraitement importable, quel que soit le dossier de lancement
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import matplotlib

matplotlib.use("Agg")  # graphiques enregistrés en fichiers, sans fenêtre
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import optuna
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)

from PreTraitement.main import RANDOM_STATE, get_data

# Avertissement MLflow sans conséquence ici (colonnes entières comme SeniorCitizen)
warnings.filterwarnings("ignore", message=".*Inferred schema contains integer column.*")

# Configuration MLflow (partie 3)
TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "Telco_Customer_Churn_Optuna"
MODEL_TYPE = "LogisticRegression"
STUDY_NAME = "study_LogisticRegression"
N_TRIALS = 30  # 3 pour un essai rapide, mais 30 dans la version commitée


def suggest_params(trial):

    return {
        # échelle log : autant d'essais entre 0,001 et 0,01 qu'entre 10 et 100
        "C": trial.suggest_float("C", 1e-3, 100, log=True),
        "solver": trial.suggest_categorical("solver", ["liblinear", "lbfgs"]),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        "penalty": "l2",   # valeurs fixées par le TP
        "max_iter": 1000,
    }


def build_model(params):

    model_params = {k: v for k, v in params.items() if k != "penalty"}
    return LogisticRegression(random_state=RANDOM_STATE, **model_params)