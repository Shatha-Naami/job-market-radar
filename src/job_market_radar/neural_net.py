"""A small neural network (Course 2) compared with logistic regression on the same grouped CV.

Same features, same folds, same metric as experiments.py, so the comparison is fair.
Every configuration is logged to MLflow under the "model-comparison" experiment.
Run:  uv run python -m job_market_radar.neural_net
"""
import mlflow
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline

from . import tracking
from .dataset import DATASET_PATH
from .experiments import N_SPLITS, SEED, grouped_cv_scores
from .features import build_preprocessor
from .train import ALPHA, TASKS, make_model, task_data

EXPERIMENT = "model-comparison"
# (hidden layers, L2 strength). alpha here is the same λ as in the course, on the network's weights.
CONFIGS = [((64,), 1e-4), ((64,), 1e-2), ((128,), 1e-2), ((64, 32), 1e-2)]


def make_mlp(hidden: tuple[int, ...], alpha: float) -> Pipeline:
    """TF-IDF + one-hot → dense layers with ReLU → softmax over the 3 classes."""
    return make_pipeline(build_preprocessor(), MLPClassifier(
        hidden_layer_sizes=hidden,
        activation="relu",
        alpha=alpha,                  # L2 regularization (λ)
        early_stopping=True,          # hold out 10% of the fold's training rows, stop when it stops improving
        n_iter_no_change=5,
        max_iter=200,
        random_state=SEED,
    ))


def compare(raw: pd.DataFrame, configs=CONFIGS, n_splits: int = N_SPLITS) -> pd.DataFrame:
    rows = []
    for task, spec in TASKS.items():
        data = task_data(raw, task)
        data = data[data["split"].isin(["train", "cv"])]           # never touch test here
        candidates = [("logreg", {"alpha": ALPHA}, lambda: make_model(ALPHA))]
        candidates += [(f"mlp{list(h)}", {"hidden": str(h), "alpha": a}, lambda h=h, a=a: make_mlp(h, a))
                       for h, a in configs]
        for name, params, make in candidates:
            with mlflow.start_run(run_name=f"{task}-{name}-alpha={params['alpha']}"):
                scores = grouped_cv_scores(data, spec["target"], make, n_splits)
                mlflow.log_params({"task": task, "model": name, "n_splits": n_splits, **params})
                for fold, score in enumerate(scores):
                    mlflow.log_metric("fold_macro_f1", score, step=fold)
                mlflow.log_metrics({"cv_macro_f1_mean": scores.mean(), "cv_macro_f1_std": scores.std()})
            rows.append({"task": task, "model": name, "alpha": params["alpha"],
                         "mean": round(scores.mean(), 3), "std": round(scores.std(), 3)})
            print(f"{task:9}  {name:12}  alpha={params['alpha']:<7}  "
                  f"macro-F1 {scores.mean():.3f} ± {scores.std():.3f}")
    return pd.DataFrame(rows)


def main() -> None:
    tracking.setup(EXPERIMENT)
    results = compare(pd.read_parquet(DATASET_PATH))
    print("\nranked within each task:")
    print(results.sort_values(["task", "mean"], ascending=[True, False]).to_string(index=False))


if __name__ == "__main__":
    main()