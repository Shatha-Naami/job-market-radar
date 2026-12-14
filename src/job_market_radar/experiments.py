"""Regularization sweep with company-grouped 5-fold CV, every run logged to MLflow.

Only train + cv rows are used: the test companies stay untouched until train.py.
Run:  uv run python -m job_market_radar.experiments
"""
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from . import tracking
from .dataset import DATASET_PATH
from .train import TASKS, make_model, task_data

EXPERIMENT = "regularization-sweep"
ALPHAS = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
N_SPLITS = 5
SEED = 42

def grouped_cv_scores(data: pd.DataFrame, target: str, make_estimator, n_splits: int = N_SPLITS) -> np.ndarray:
    """Macro-F1 per fold, where each company appears in exactly one validation fold.

    make_estimator: a function that returns a NEW unfitted model, so every fold starts from scratch.
    """
    groups = data["company"].fillna("unknown").str.strip().str.lower()
    folds = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    scores = []
    for train_idx, val_idx in folds.split(data, data[target], groups):
        fit, val = data.iloc[train_idx], data.iloc[val_idx]
        model = make_estimator().fit(fit, fit[target])
        scores.append(f1_score(val[target], model.predict(val), average="macro"))
    return np.array(scores)


def run_sweep(raw: pd.DataFrame, alphas=ALPHAS, n_splits: int = N_SPLITS) -> pd.DataFrame:
    rows = []
    for task, spec in TASKS.items():
        data = task_data(raw, task)
        data = data[data["split"].isin(["train", "cv"])]          # never touch test here
        with mlflow.start_run(run_name=f"sweep-{task}"):            # parent run: one per task
            mlflow.log_params({"task": task, "n_rows": len(data), "n_splits": n_splits,
                               "cv": "StratifiedGroupKFold by company", **spec["features"]})
            for alpha in alphas:
                with mlflow.start_run(run_name=f"{task}-alpha={alpha}", nested=True):
                    scores = grouped_cv_scores(data, spec["target"], lambda: make_model(alpha), n_splits)
                    mlflow.log_params({"task": task, "model": "logreg", "alpha": alpha})
                    for fold, score in enumerate(scores):
                        mlflow.log_metric("fold_macro_f1", score, step=fold)
                    mlflow.log_metrics({"cv_macro_f1_mean": scores.mean(), "cv_macro_f1_std": scores.std()})
                rows.append({"task": task, "alpha": alpha,
                             "mean": round(scores.mean(), 3), "std": round(scores.std(), 3)})
                print(f"{task:9}  alpha={alpha:<5}  macro-F1 {scores.mean():.3f} ± {scores.std():.3f}")
    return pd.DataFrame(rows)


def main() -> None:
    tracking.setup(EXPERIMENT)
    results = run_sweep(pd.read_parquet(DATASET_PATH))
    print("\nbest alpha per task:")
    print(results.loc[results.groupby("task")["mean"].idxmax()].to_string(index=False))


if __name__ == "__main__":
    main()