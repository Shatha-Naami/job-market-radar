import pytest

from job_market_radar.seniority import remove_seniority_terms, seniority_from_title


@pytest.mark.parametrize("title, expected", [
    ("Senior Machine Learning Engineer", "senior"),
    ("Lead Data Scientist – NLP & Machine Learning", "senior"),
    ("Staff AI Engineer", "senior"),
    ("Head of ML / Head of Quant Research (Crypto Trading)", "senior"),
    ("Machine Learning Engineer III", "senior"),
    ("Medior Machine Learning Engineer Digital - Up To €70.000 A Year", "mid"),
    ("Machine Learning Engineer II", "mid"),
    ("Machine Learning Engineer I", "junior"),
    ("Junior Data Scientist", "junior"),
    ("Data Sciences Intern - January 2027 - Paris", "junior"),
    ("Stage Data Scientist H/F", "junior"),
    ("Graduate AI Engineer", "junior"),
    ("Partner - Data Science & Marketing Effectiveness, London", "senior"),   # found in error analysis
    ("frog -Managing Consultant - Data Science (Customer Data)", "senior"),    # found in error analysis
    ("Data Scientist (m/w/d)", None),                 # unmarked
    ("Senior AI Engineer", "senior"),
    ("(Senior) Data Scientist Customer Analytics (m/w/d)", None),   # mid OR senior
    ("Junior / Senior Data Scientist", None),         # conflicting levels
    ("AI Engineer", None),                            # "AI" must not be read as roman "I"
    (None, None),
])
def test_seniority_from_title(title, expected):
    assert seniority_from_title(title) == expected


@pytest.mark.parametrize("title, expected", [
    ("Senior Machine Learning Engineer", "Machine Learning Engineer"),
    ("Machine Learning Engineer II", "Machine Learning Engineer"),
    ("(Senior) Data Scientist", "Data Scientist"),
    ("Lead AI Engineer - London", "AI Engineer - London"),
    ("AI Engineer", "AI Engineer"),
])
def test_remove_seniority_terms(title, expected):
    assert remove_seniority_terms(title) == expected