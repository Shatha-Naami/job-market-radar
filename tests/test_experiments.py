import mlflow
import numpy as np
import pandas as pd

from job_market_radar import tracking
from job_market_radar.experiments import run_sweep


def fake_dataset(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    level = rng.choice(["junior", "mid", "senior"], n)
    words = {"junior": "graduate python intern", "mid": "python sql models", "senior": "lead strategy mentor"}
    return pd.DataFrame({
        "title": [f"ml engineer {words[s]}" for s in level],
        "description": [f"we build models {words[s]} team" for s in level],
        "company": [f"company{i % 24}" for i in range(n)],          # 24 companies → grouped folds work
        "country": rng.choice(["gb", "us"], n),
        "contract_type": "permanent", "contract_time": "full_time", "location": "London",
        "seniority": level,
        "salary_band": rng.choice(["low", "mid", "high"], n),
        "split": rng.choice(["train", "cv", "test"], n, p=[0.6, 0.2, 0.2]),
        "market": "GB",
    })


def test_sweep_logs_one_parent_and_one_child_per_alpha(tmp_path):
    tracking.setup("test-sweep", tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
                   artifact_root=(tmp_path / "mlruns").as_uri())
    results = run_sweep(fake_dataset(), alphas=[0.1, 1.0], n_splits=3)

    assert len(results) == 4                                         # 2 tasks × 2 alphas
    assert results["mean"].between(0, 1).all()
    runs = mlflow.search_runs(experiment_names=["test-sweep"])
    assert len(runs) == 6                                            # 2 parents + 4 children
    children = runs[runs["tags.mlflow.parentRunId"].notna()]
    assert set(children["params.alpha"]) == {"0.1", "1.0"}
    assert children["metrics.cv_macro_f1_mean"].notna().all()