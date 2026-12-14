import pytest
from job_market_radar.predict import TRAINED_DESCRIPTION_CHARS, band_ranges, predict_posting, to_frame

from job_market_radar.predict import TRAINED_DESCRIPTION_CHARS, predict_posting, to_frame
from job_market_radar.train import TASKS, make_model, task_data
from test_experiments import fake_dataset


def test_unknown_country_is_refused():
    with pytest.raises(ValueError):
        to_frame("ML Engineer", "build models", country="jo")


def test_long_description_is_cut_like_the_training_data():
    posting = to_frame("ML Engineer", "x" * 5_000, country="GB")
    assert len(posting.loc[0, "description"]) == TRAINED_DESCRIPTION_CHARS
    assert posting.loc[0, "country"] == "gb"


def test_predict_posting_returns_a_class_and_probabilities_per_task():
    raw = fake_dataset(240)
    models = {task: make_model().fit(task_data(raw, task), task_data(raw, task)[spec["target"]])
              for task, spec in TASKS.items()}
    result = predict_posting(to_frame("ML engineer", "lead strategy mentor team", "gb", "London"), models)

    assert set(result) == set(TASKS)
    for task, r in result.items():
        assert r["prediction"] in TASKS[task]["labels"]
        assert sum(r["probabilities"].values()) == pytest.approx(1, abs=0.02)

def test_band_ranges_reads_the_saved_thresholds(tmp_path):
    path = tmp_path / "band_thresholds.json"
    path.write_text('{"GB": [75667, 110000], "EU": [50000, 79500], "US": [167900, 215167]}')
    assert band_ranges("gb", path) == "GB: low ≤ 75,667 < mid ≤ 110,000 < high (local currency, per year)"
    assert band_ranges("de", path).startswith("EU:")        