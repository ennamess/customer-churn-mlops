
import sys
import tempfile
import warnings
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import optuna
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)

from PreTraitement.main import RANDOM_STATE, get_data

warnings.filterwarnings("ignore", message=".*Inferred schema contains integer column.*")

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "Telco_Customer_Churn_Optuna"
MODEL_TYPE = "LogisticRegression"
STUDY_NAME = "study_LogisticRegression"
N_TRIALS = 30


def suggest_params(trial):

    return {

        "C": trial.suggest_float("C", 1e-3, 100, log=True),
        "solver": trial.suggest_categorical("solver", ["liblinear", "lbfgs"]),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        "penalty": "l2",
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
        params = suggest_params(trial)

        with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}") as child_run:
            model = build_model(params)
            model.fit(data["X_train"], data["y_train"])
            y_pred = model.predict(data["X_val"])
            y_proba = model.predict_proba(data["X_val"])[:, 1]
            metrics = compute_metrics(data["y_val"], y_pred, y_proba)


            mlflow.set_tags({"run_type": "trial", "model_type": MODEL_TYPE,
                             "trial_number": trial.number})
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(model, name="model",
                                     input_example=data["X_val"].head(3))
            log_evaluation_plots(data["y_val"], y_pred, y_proba,
                                 f"trial {trial.number}")


            trial.set_user_attr("run_id", child_run.info.run_id)
            trial.set_user_attr("params", params)
            trial.set_user_attr("metrics", metrics)

        return metrics["f1"]

    return objective

def log_f1_history(study):
    values = [t.value for t in study.trials]
    best_so_far = [max(values[: i + 1]) for i in range(len(values))]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(values, "o", alpha=0.5, color="#1565C0", label="F1 du trial")
    ax.plot(best_so_far, "-", color="#1565C0", label="Meilleure F1 jusqu'ici")
    ax.set_xlabel("Numéro du trial")
    ax.set_ylabel("F1-score (validation)")
    ax.set_title(f"{STUDY_NAME} : F1 au fil des trials")
    ax.legend()
    with tempfile.TemporaryDirectory() as tmp:
        fig.savefig(Path(tmp) / "f1_par_trial.png", dpi=100, bbox_inches="tight")
        mlflow.log_artifacts(tmp, artifact_path="plots")
    plt.close(fig)


def main():

    mlflow.set_tracking_uri(uri=TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    data = get_data()


    with mlflow.start_run(run_name=STUDY_NAME):
        mlflow.set_tags({"run_type": "study", "model_type": MODEL_TYPE})
        mlflow.log_params({"n_trials": N_TRIALS, "direction": "maximize",
                           "objective_metric": "f1", "sampler": f"TPE(seed={RANDOM_STATE})"})

        study = optuna.create_study(
            study_name=STUDY_NAME,
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        )
        study.optimize(make_objective(data), n_trials=N_TRIALS)

        best = study.best_trial
        best_params = best.user_attrs["params"]
        mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
        mlflow.log_metrics({f"best_{k}": v for k, v in best.user_attrs["metrics"].items()})
        mlflow.set_tags({"best_trial": best.number,
                         "best_trial_run_id": best.user_attrs["run_id"]})
        mlflow.log_dict(best_params, "best_params.json")
        log_f1_history(study)

    print(f"\nMeilleur trial : n°{best.number} | F1 validation = {best.value:.4f}")
    print(f"Hyperparamètres : {best_params}")


if __name__ == "__main__":
    main()