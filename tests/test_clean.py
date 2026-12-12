import pandas as pd
import math
import pytest

from job_market_radar.clean import annualize, deduplicate, normalize


def make_posting(**overrides) -> dict:
    posting = {
        "id": "1", "title": "ML Engineer", "company": "Acme", "description": "Build models",
        "salary_min": None, "salary_is_predicted": None, "created": "2026-12-01",
    }
    posting.update(overrides)
    return posting


def test_normalize_collapses_case_and_whitespace():
    assert normalize("  Senior   ML\nEngineer ") == "senior ml engineer"
    assert normalize(None) == ""


def test_duplicates_keep_the_copy_with_a_real_salary():
    df = pd.DataFrame([
        make_posting(id="1"),
        make_posting(id="2", salary_min=90000.0, salary_is_predicted=0),
    ])
    out = deduplicate(df)
    assert len(out) == 1
    assert out.iloc[0]["id"] == "2"


def test_an_estimated_salary_is_not_preferred():
    df = pd.DataFrame([
        make_posting(id="1", salary_min=70000.0, salary_is_predicted=1),
        make_posting(id="2", salary_min=95000.0, salary_is_predicted=0),
    ])
    assert deduplicate(df).iloc[0]["id"] == "2"


def test_same_title_at_different_companies_is_not_merged():
    df = pd.DataFrame([make_posting(id="1"), make_posting(id="2", company="Other Corp")])
    assert len(deduplicate(df)) == 2


@pytest.mark.parametrize("amount, expected_annual, expected_period", [
    (85_000, 85_000, "annual"),
    (1_550, 18_600, "monthly"),           # internship stipend per month
    (7_280, 87_360, "monthly"),           # German monthly salary
    (4.0, None, "dropped_unreliable"),    # parsing error
    (500, None, "dropped_unreliable"),    # UK contractor day rate
    (1_000, None, "dropped_implausible"), # ×12 = 12,000 → below the floor
    (500_000, None, "dropped_implausible"),
    (None, None, "missing"),
    (math.nan, None, "missing"),
])
def test_annualize(amount, expected_annual, expected_period):
    annual, period = annualize(amount)
    assert period == expected_period
    assert annual == expected_annual    