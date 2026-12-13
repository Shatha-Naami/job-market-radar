import numpy as np
import pandas as pd

from job_market_radar.train import evaluate


def test_evaluate_counts_far_errors_and_markets():
    y_true = pd.Series(["low", "mid", "high", "high"])
    y_pred = np.array(["low", "high", "low", "high"])        # one far error: high → low
    markets = pd.Series(["US", "US", "EU", "EU"])
    m = evaluate(y_true, y_pred, ["low", "mid", "high"], markets)
    assert m["n"] == 4
    assert m["far_error_rate"] == 0.25
    assert set(m["per_market_macro_f1"]) == {"EU", "US"}
    assert m["confusion_matrix"]["matrix"][2] == [1, 0, 1]   # true high: 1 → low, 1 → high