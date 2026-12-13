import numpy as np
import pandas as pd
from job_market_radar.dataset import (add_market, add_seniority, apply_bands, assign_split,
                                      fit_band_thresholds)


def make_dataset(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    salaries = rng.uniform(40_000, 200_000, n)
    salaries[rng.random(n) < 0.5] = np.nan            # half the postings have no salary
    return pd.DataFrame({
        "country": rng.choice(["us", "gb", "de", "fr"], n),
        "company": [f"company_{i}" for i in rng.integers(0, 60, n)],
        "salary_annual": salaries,
    })


def test_countries_map_to_three_markets():
    df = add_market(pd.DataFrame({"country": ["us", "gb", "at", "de", "fr", "nl"]}))
    assert df["market"].tolist() == ["US", "GB", "EU", "EU", "EU", "EU"]


def test_split_is_60_20_20_and_reproducible():
    df = add_market(make_dataset())
    a, b = assign_split(df), assign_split(df)
    shares = a["split"].value_counts(normalize=True)
    assert abs(shares["train"] - 0.6) < 0.05
    assert abs(shares["cv"] - 0.2) < 0.05
    assert abs(shares["test"] - 0.2) < 0.05
    assert (a["split"] == b["split"]).all()           # same seed → same split


def test_thresholds_ignore_rows_outside_train():
    df = assign_split(add_market(make_dataset()))
    before = fit_band_thresholds(df[df["split"] == "train"])
    df.loc[df["split"] == "test", "salary_annual"] = 10_000_000   # absurd test salaries
    after = fit_band_thresholds(df[df["split"] == "train"])
    assert before == after


def test_bands_follow_the_thresholds():
    df = pd.DataFrame({"market": ["US"] * 4, "salary_annual": [50_000, 100_000, 150_000, np.nan]})
    out = apply_bands(df, {"US": (80_000, 120_000)})
    assert out["salary_band"].tolist()[:3] == ["low", "mid", "high"]
    assert pd.isna(out["salary_band"].iloc[3])


def test_unmarked_titles_default_to_mid_and_are_flagged():
    df = add_seniority(pd.DataFrame({"title": ["Senior AI Engineer", "Data Scientist", "ML Engineer I"]}))
    assert df["seniority"].tolist() == ["senior", "mid", "junior"]
    assert df["seniority_explicit"].tolist() == [True, False, True]    


def test_each_company_is_in_exactly_one_split():
    df = assign_split(add_market(make_dataset()))
    assert (df.groupby("company")["split"].nunique() == 1).all()    