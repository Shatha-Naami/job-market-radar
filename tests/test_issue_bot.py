from job_market_radar.issue_bot import answer, band_meaning, parse_issue_body
from job_market_radar.train import TASKS, make_model, task_data
from test_experiments import fake_dataset

THRESHOLDS = {"GB": [75667, 110000], "EU": [50000, 79500], "US": [167900, 215167]}

BODY = """### Job title

Machine Learning Engineer

### Country

gb (United Kingdom)

### City

_No response_

### Job description

We are looking for an engineer to lead our ML strategy and mentor a team of data scientists.
"""


def test_parse_issue_form_body():
    posting = parse_issue_body(BODY)
    assert posting["title"] == "Machine Learning Engineer"
    assert posting["country"] == "gb"
    assert posting["location"] == ""                      # "_No response_" becomes empty
    assert posting["description"].startswith("We are looking")


def test_band_meaning_uses_the_market_currency():
    assert band_meaning("high", "GB", THRESHOLDS) == "above £110,000"
    assert band_meaning("mid", "US", THRESHOLDS) == "$167,900 to $215,167"


def test_answer_refuses_unknown_country_and_short_text():
    assert "I can only read" in answer(BODY.replace("gb (United Kingdom)", "jo"), {}, THRESHOLDS)
    short = BODY.split("### Job description")[0] + "### Job description\n\nML job"
    assert "a bit short" in answer(short, {}, THRESHOLDS)


def test_answer_gives_both_predictions():
    raw = fake_dataset(240)
    models = {t: make_model().fit(task_data(raw, t), task_data(raw, t)[s["target"]]) for t, s in TASKS.items()}
    reply = answer(BODY, models, THRESHOLDS)
    assert "**Seniority:" in reply and "**Salary band:" in reply and "in GB means" in reply