import pandas as pd

from job_market_radar.clean import deduplicate, normalize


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