import mlflow

from job_market_radar import tracking
from job_market_radar.neural_net import compare
from test_experiments import fake_dataset


def test_compare_logs_logreg_and_each_network(tmp_path):
    tracking.setup("test-nn", tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
                   artifact_root=(tmp_path / "mlruns").as_uri())
    results = compare(fake_dataset(240), configs=[((8,), 1e-2)], n_splits=3)

    assert len(results) == 4                                         # 2 tasks × (logreg + 1 network)
    assert set(results["model"]) == {"logreg", "mlp[8]"}
    assert results["mean"].between(0, 1).all()
    runs = mlflow.search_runs(experiment_names=["test-nn"])
    assert len(runs) == 4
    assert runs["metrics.cv_macro_f1_std"].notna().all()