import pandas as pd
import pytest

from job_market_radar.features import build_preprocessor, clean_text, mask_company, prepare_features

@pytest.mark.parametrize("raw, expected", [
    ("Data Scientist (m/w/d)", "Data Scientist"),
    ("AI Engineer (x/f/m)", "AI Engineer"),
    ("Machine learning Engineer H/F", "Machine learning Engineer"),
    ("Data Engineer (all genders)", "Data Engineer"),
    ("Senior AI/ML Engineer", "AI/ML Engineer"),        # AI/ML is not a gender tag
    ("We're hiring a Senior ML Engineer to lead the team", "We're hiring a ML Engineer to the team"),
    (None, ""),
])
def test_clean_text(raw, expected):
    assert clean_text(raw) == expected


def make_postings(titles, descriptions) -> pd.DataFrame:
    n = len(titles)
    return pd.DataFrame({
        "title": titles, "description": descriptions,
        "country": ["gb"] * n, "contract_type": [None] * n, "contract_time": ["full_time"] * n,
    })


def test_vocabulary_is_learned_from_train_only_and_has_no_seniority_words():
    train = prepare_features(make_postings(
        ["Senior ML Engineer"] * 3 + ["Junior Data Scientist"] * 3,
        ["python pytorch models"] * 3 + ["python sql dashboards"] * 3,
    ))
    test = prepare_features(make_postings(["ML Engineer"], ["rust kubernetes"]))

    pre = build_preprocessor().fit(train)
    vocab = set(pre.named_transformers_["text"].vocabulary_)

    assert "pytorch" in vocab
    assert "python" not in vocab                               # in 100% of postings → dropped by max_df
    assert "senior" not in vocab and "junior" not in vocab     # no label leakage
    assert "rust" not in vocab                                 # test-only word, never learned
    assert pre.transform(test).shape[0] == 1                   # unseen words don't break transform


@pytest.mark.parametrize("text, company, expected", [
    ("Apple is where imaginations gather", "Apple Inc.", "is where imaginations gather"),
    ("About Mirakl: Founded in 2012", "Mirakl", "About : Founded in 2012"),
    ("Kroo Bank is charting the future", "Kroo Bank", "is charting the future"),
    ("The team builds the platform", "The Woodmark Group", "The team builds the platform"),  # "The" is generic
    ("Pineapple pricing models", "Apple", "Pineapple pricing models"),                         # whole words only
    ("Some text", None, "Some text"),
    ("Some text", "   ", "Some text"),
    ("Some text", float("nan"), "Some text"),     # pandas stores a missing company as NaN
])
def test_mask_company(text, company, expected):
    assert mask_company(text, company) == expected


def test_seniority_words_can_be_kept_for_the_salary_task():
    assert clean_text("Senior ML Engineer (m/w/d)", keep_seniority_words=True) == "Senior ML Engineer"
    assert clean_text("Senior ML Engineer (m/w/d)") == "ML Engineer"     # default: removed        