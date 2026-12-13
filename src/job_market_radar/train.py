"""Train the final models on train + cv and evaluate them ONCE on the held-out test companies.

Model choices come from company-grouped 5-fold CV (notebooks 07-09):
logistic regression (alpha = 0.3) tied with tree ensembles on seniority and beat them on salary.
"""
import json
import mlflow
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline, make_pipeline

from .config import PROJECT_ROOT
from .dataset import DATASET_PATH
from .features import build_preprocessor, prepare_features
from . import tracking

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

TASKS = {
    # seniority words stay removed: the labels come from them (leakage)
    "seniority": {"target": "seniority", "labels": ["junior", "mid", "senior"], "features": {}},
    # for salary they are a legitimate signal; location matters for pay
    "salary": {"target": "salary_band", "labels": ["low", "mid", "high"],
               "features": {"keep_seniority_words": True, "add_location": True}},
}
ALPHA = 0.3
EXPERIMENT = "final-models"


def make_model(alpha: float = ALPHA) -> Pipeline:
    return make_pipeline(build_preprocessor(),
                         LogisticRegression(alpha=alpha, class_weight="balanced", max_iter=2000))

def task_data(raw: pd.DataFrame, task: str) -> pd.DataFrame:
    spec = TASKS[task]
    df = prepare_features(raw, **spec["features"])
    return df[df[spec["target"]].notna()]


def evaluate(y_true: pd.Series, y_pred, labels: list[str], markets: pd.Series) -> dict:
    report = {
        "n": int(len(y_true)),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 3),
        "per_class": {k: {m: round(v, 3) for m, v in d.items()}
                      for k, d in classification_report(y_true, y_pred, labels=labels,
                                                        output_dict=True, zero_division=0).items()
                      if k in labels},
        "confusion_matrix": {"labels": labels,
                             "matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist()},
        "per_market_macro_f1": {},
    }
    for market in sorted(markets.unique()):
        rows = (markets == market).to_numpy()
        report["per_market_macro_f1"][market] = {
            "n": int(rows.sum()),
            "macro_f1": round(f1_score(y_true[rows], y_pred[rows], average="macro"), 3),
        }
    # ordinal labels: how often is the model off by two levels (low <-> high, junior <-> senior)?
    rank = {label: i for i, label in enumerate(labels)}
    far = [abs(rank[t] - rank[p]) == 2 for t, p in zip(y_true, y_pred)]
    report["far_error_rate"] = round(sum(far) / len(far), 3)
    return report


def train_and_evaluate(raw: pd.DataFrame, task: str) -> tuple[Pipeline, dict]:
    spec = TASKS[task]
    data = task_data(raw, task)
    fit_rows = data[data["split"].isin(["train", "cv"])]      # all non-test data for the final fit
    test = data[data["split"] == "test"]                       # unseen companies, used ONCE

    model = make_model().fit(fit_rows, fit_rows[spec["target"]])
    pred = model.predict(test)
    metrics = evaluate(test[spec["target"]], pred, spec["labels"], test["market"])

    if task == "seniority":                                    # labels that came from a real title word
        explicit = (test["seniority_explicit"] & test["seniority"].isin(["junior", "senior"])).to_numpy()
        metrics["explicit_junior_vs_senior_macro_f1"] = round(
            f1_score(test["seniority"][explicit], pred[explicit], labels=["junior", "senior"],
                     average="macro"), 3)
    return model, metrics


def log_final_run(task: str, metrics: dict, model_path) -> None:
    """One MLflow run per final model: what we trained, how it scored on test, and the file itself."""
    with mlflow.start_run(run_name=f"final-{task}"):
        mlflow.log_params({"task": task, "model": "logreg", "alpha": ALPHA,
                           "fit_on": "train+cv", "evaluated_on": "test (unseen companies)",
                           **TASKS[task]["features"]})
        mlflow.log_metrics({"test_macro_f1": metrics["macro_f1"],
                            "test_far_error_rate": metrics["far_error_rate"]})
        for market, m in metrics["per_market_macro_f1"].items():
            mlflow.log_metric(f"test_macro_f1_{market}", m["macro_f1"])
        if "explicit_junior_vs_senior_macro_f1" in metrics:
            mlflow.log_metric("test_explicit_junior_vs_senior_f1", metrics["explicit_junior_vs_senior_macro_f1"])
        mlflow.log_dict(metrics, "test_metrics.json")
        mlflow.log_artifact(str(model_path))


def main() -> None:
    tracking.setup(EXPERIMENT)
    raw = pd.read_parquet(DATASET_PATH)
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    all_metrics = {}
    for task in TASKS:
        model, metrics = train_and_evaluate(raw, task)
        model_path = MODELS_DIR / f"{task}_logreg.joblib"
        joblib.dump(model, model_path)
        log_final_run(task, metrics, model_path)
        all_metrics[task] = metrics
        print(f"\n=== {task} (test = unseen companies, n={metrics['n']}) ===")
        print(f"macro-F1: {metrics['macro_f1']}   far-error rate: {metrics['far_error_rate']}")
        for market, m in metrics["per_market_macro_f1"].items():
            print(f"  {market}: macro-F1 {m['macro_f1']} (n={m['n']})")
        if "explicit_junior_vs_senior_macro_f1" in metrics:
            print(f"  explicit junior vs senior macro-F1: {metrics['explicit_junior_vs_senior_macro_f1']}")
    (REPORTS_DIR / "test_metrics.json").write_text(json.dumps(all_metrics, indent=2))
    print(f"\nsaved → {REPORTS_DIR / 'test_metrics.json'} and models/ ")


if __name__ == "__main__":
    main()