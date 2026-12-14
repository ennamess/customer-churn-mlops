"""Optimisation d'un Random Forest avec Optuna, suivi des trials dans MLflow."""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)

from PreTraitement.main import RANDOM_STATE, get_data

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "Telco_Customer_Churn_Optuna"
MODEL_TYPE = "RandomForest"
STUDY_NAME = "study_RandomForest"
N_TRIALS = 30
# Format de sauvegarde skops : les arbres doivent être déclarés comme type de confiance.
TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]


def suggest_params(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300),
        "max_depth": trial.suggest_int("max_depth", 3, 20),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }


def build_model(params):
    return RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1, **params)


def compute_metrics(model, X, y):
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]
    return {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred, zero_division=0),
        "recall": recall_score(y, y_pred),
        "f1": f1_score(y, y_pred),
        "roc_auc": roc_auc_score(y, y_proba),
    }


def log_figure(fig, filename):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / filename
        fig.savefig(path, dpi=100, bbox_inches="tight")
        mlflow.log_artifact(str(path), artifact_path="plots")
    plt.close(fig)


def log_evaluation_plots(model, X, y, title):
    fig, ax = plt.subplots(figsize=(5, 5))
    RocCurveDisplay.from_estimator(model, X, y, ax=ax)
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set_title(f"Courbe ROC ({title})")
    log_figure(fig, "roc_curve.png")

    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay.from_estimator(
        model, X, y, display_labels=["Reste", "Part"], cmap="Blues", ax=ax)
    ax.set_title(f"Matrice de confusion ({title})")
    log_figure(fig, "confusion_matrix.png")


def objective(trial, data):
    params = suggest_params(trial)

    with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}"):
        model = build_model(params).fit(data["X_train"], data["y_train"])
        metrics = compute_metrics(model, data["X_val"], data["y_val"])

        mlflow.set_tags({"run_type": "trial", "model_type": MODEL_TYPE,
                         "trial_number": trial.number})
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, name="model", input_example=data["X_val"].head(3),
                                 skops_trusted_types=TRUSTED_TYPES)
        log_evaluation_plots(model, data["X_val"], data["y_val"], f"trial {trial.number}")

        trial.set_user_attr("metrics", metrics)

    return metrics["f1"]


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
        study.optimize(lambda trial: objective(trial, data), n_trials=N_TRIALS)

        best = study.best_trial
        mlflow.log_params({f"best_{k}": v for k, v in best.params.items()})
        mlflow.log_metrics({f"best_{k}": v for k, v in best.user_attrs["metrics"].items()})
        mlflow.set_tag("best_trial", best.number)
        mlflow.log_dict(best.params, "best_params.json")
        for step, trial in enumerate(study.trials):
            mlflow.log_metric("f1_par_trial", trial.value, step=step)

        fig, ax = plt.subplots(figsize=(7, 4))
        values = [t.value for t in study.trials]
        ax.plot(values, "o", alpha=0.5, label="F1 du trial")
        ax.plot([max(values[:i + 1]) for i in range(len(values))], label="Meilleure F1")
        ax.set(xlabel="Trial", ylabel="F1 (validation)", title=f"{STUDY_NAME} : F1 par trial")
        ax.legend()
        log_figure(fig, "f1_par_trial.png")

    print(f"\nMeilleur trial : n°{best.number} | F1 validation = {best.value:.4f}")
    print(f"Hyperparamètres : {best.params}")


if __name__ == "__main__":
    main()
