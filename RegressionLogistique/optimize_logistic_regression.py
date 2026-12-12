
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

def compute_metrics(y_true, y_pred, y_proba):
    """Partie 4.1.e : les métriques demandées. La F1 est celle qu'Optuna maximise."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_proba),
    }


def log_evaluation_plots(y_true, y_pred, y_proba, title):
    with tempfile.TemporaryDirectory() as tmp:
        fig, ax = plt.subplots(figsize=(5, 5))
        RocCurveDisplay.from_predictions(y_true, y_proba, ax=ax)
        ax.plot([0, 1], [0, 1], "--", color="grey")
        ax.set_title(f"Courbe ROC ({title})")
        fig.savefig(Path(tmp) / "roc_curve.png", dpi=100, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(5, 5))
        ConfusionMatrixDisplay.from_predictions(
            y_true, y_pred, display_labels=["Reste", "Part"], cmap="Blues", ax=ax)
        ax.set_title(f"Matrice de confusion ({title})")
        fig.savefig(Path(tmp) / "confusion_matrix.png", dpi=100, bbox_inches="tight")
        plt.close(fig)

        mlflow.log_artifacts(tmp, artifact_path="plots")


def make_objective(data):

    def objective(trial):
        params = suggest_params(trial)                                    # a

        with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}") as child_run:
            model = build_model(params)                                   # b
            model.fit(data["X_train"], data["y_train"])                   # c
            y_pred = model.predict(data["X_val"])                         # d
            y_proba = model.predict_proba(data["X_val"])[:, 1]
            metrics = compute_metrics(data["y_val"], y_pred, y_proba)     # e

            # Partie 4.1.4 : enregistrement dans MLflow
            mlflow.set_tags({"run_type": "trial", "model_type": MODEL_TYPE,
                             "trial_number": trial.number})
            mlflow.log_params(params)                                     # a
            mlflow.log_metrics(metrics)                                   # b
            mlflow.sklearn.log_model(model, name="model",                 # c
                                     input_example=data["X_val"].head(3))
            log_evaluation_plots(data["y_val"], y_pred, y_proba,          # d
                                 f"trial {trial.number}")

            # Gardés par Optuna pour retrouver le meilleur trial dans MLflow
            trial.set_user_attr("run_id", child_run.info.run_id)
            trial.set_user_attr("params", params)
            trial.set_user_attr("metrics", metrics)

        return metrics["f1"]

    return objective