"""Compare les deux études, réentraîne le meilleur modèle, l'évalue sur le test
et l'enregistre dans le MLflow Model Registry.

À lancer après les deux scripts d'optimisation, serveur MLflow démarré.
"""

import json
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline

from PreTraitement.main import RANDOM_STATE, build_preprocessor, get_splits

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "Telco_Customer_Churn_Optuna"
REGISTERED_NAME = "TelcoChurn_BestModel"
MODELS = {"RandomForest": RandomForestClassifier, "LogisticRegression": LogisticRegression}
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]
OUT_DIR = Path(__file__).resolve().parent / "Resultats"


def last_study(model_type):
    """Dernière étude terminée pour ce modèle, avec son meilleur trial et tous ses trials."""
    studies = mlflow.search_runs(
        experiment_names=[EXPERIMENT_NAME],
        filter_string=(f"tags.run_type = 'study' and tags.model_type = '{model_type}' "
                       "and attributes.status = 'FINISHED'"),
        order_by=["attributes.start_time DESC"], max_results=1)
    if studies.empty:
        raise SystemExit(f"Aucune étude {model_type} : lancer d'abord son script d'optimisation.")
    parent = studies.iloc[0]

    trials = mlflow.search_runs(
        experiment_names=[EXPERIMENT_NAME],
        filter_string=f"tags.`mlflow.parentRunId` = '{parent.run_id}'")
    trials["trial"] = trials["tags.trial_number"].astype(int)
    trials = trials.sort_values("trial").reset_index(drop=True)

    best = trials.loc[trials["metrics.f1"].idxmax()]  # à F1 égale : le premier trial
    params = mlflow.artifacts.load_dict(f"runs:/{parent.run_id}/best_params.json")
    return {"trials": trials, "best": best, "params": params}


def save_comparison(studies):
    rows = {name: {"trial": int(s["best"]["trial"]),
                   **{m: s["best"][f"metrics.{m}"] for m in METRICS}}
            for name, s in studies.items()}
    table = pd.DataFrame(rows).T
    print("\nMeilleurs trials (validation) :")
    print(table.to_string())
    (OUT_DIR / "meilleurs_trials.json").write_text(
        json.dumps({n: {**rows[n], "params": s["params"]} for n, s in studies.items()}, indent=2),
        encoding="utf-8")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, s in studies.items():
        ax.plot(s["trials"]["trial"], s["trials"]["metrics.f1"], marker="o", label=name)
    ax.set(xlabel="Trial", ylabel="F1 (validation)", title="F1 au fil des trials")
    ax.legend()
    fig.savefig(OUT_DIR / "f1_par_trial.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    OUT_DIR.mkdir(exist_ok=True)

    studies = {name: last_study(name) for name in MODELS}
    save_comparison(studies)

    winner = max(studies, key=lambda n: studies[n]["best"]["metrics.f1"])
    params = studies[winner]["params"]
    model_params = {k: v for k, v in params.items() if k != "penalty"}
    if winner == "LogisticRegression":
        model_params.setdefault("max_iter", 1000)
    print(f"\nModèle retenu : {winner} {params}")

    X_train, X_val, X_test, y_train, y_val, y_test = get_splits()
    X_fit, y_fit = pd.concat([X_train, X_val]), pd.concat([y_train, y_val])

    # Le prétraitement fait partie du modèle : il accepte directement les données brutes nettoyées.
    pipeline = Pipeline([
        ("preprocessing", build_preprocessor(X_fit)),
        ("model", MODELS[winner](random_state=RANDOM_STATE, **model_params)),
    ]).fit(X_fit, y_fit)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    test_metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }

    with mlflow.start_run(run_name="final_model"):
        mlflow.set_tags({"run_type": "final", "model_type": winner})
        mlflow.log_params(params)
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})

        with tempfile.TemporaryDirectory() as tmp:
            for filename, display in (
                ("roc_curve.png", lambda ax: RocCurveDisplay.from_predictions(y_test, y_proba, ax=ax)),
                ("confusion_matrix.png", lambda ax: ConfusionMatrixDisplay.from_predictions(
                    y_test, y_pred, display_labels=["Reste", "Part"], cmap="Blues", ax=ax)),
            ):
                fig, ax = plt.subplots(figsize=(5, 5))
                display(ax)
                ax.set_title(f"{winner} : test")
                fig.savefig(Path(tmp) / filename, dpi=120, bbox_inches="tight")
                fig.savefig(OUT_DIR / f"test_{filename}", dpi=120, bbox_inches="tight")
                plt.close(fig)
                mlflow.log_artifact(str(Path(tmp) / filename), artifact_path="plots")

        info = mlflow.sklearn.log_model(
            pipeline, name="model", input_example=X_test.head(3),
            skops_trusted_types=["sklearn.tree._tree.Tree"] if winner == "RandomForest" else None)

    version = mlflow.register_model(model_uri=info.model_uri, name=REGISTERED_NAME)

    (OUT_DIR / "resultats_test.json").write_text(
        json.dumps({"modele": winner, "params": params, "test": test_metrics,
                    "registre": {"nom": REGISTERED_NAME, "version": int(version.version)}}, indent=2),
        encoding="utf-8")
    print("\nMétriques sur le test :")
    for name, value in test_metrics.items():
        print(f"  {name:9s} {value:.4f}")
    print(f"\nEnregistré : {REGISTERED_NAME} version {version.version}")


if __name__ == "__main__":
    main()
