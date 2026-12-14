"""Answer a GitHub issue that contains a job posting with the model's prediction.

Run by .github/workflows/ask-the-model.yml when someone opens an issue from the "Ask my model" form.
The issue text comes from strangers, so it is only ever read as data: never passed to a shell.
"""
import json
import os
import re
from pathlib import Path

from .config import COUNTRIES
from .dataset import MARKET_BY_COUNTRY, THRESHOLDS_PATH
from .predict import load_models, predict_posting, to_frame

# The headings of the issue form fields (.github/ISSUE_TEMPLATE/ask-the-model.yml)
FIELDS = {"Job title": "title", "Country": "country", "City": "location", "Job description": "description"}
CURRENCY = {"US": "$", "GB": "£", "EU": "€"}
NO_RESPONSE = "_No response_"


def parse_issue_body(body: str) -> dict:
    """Issue forms arrive as markdown: '### Field name' followed by the answer."""
    parts = re.split(r"^###\s+(.+?)\s*$", body or "", flags=re.MULTILINE)
    answers = {name.strip(): value.strip() for name, value in zip(parts[1::2], parts[2::2])}
    posting = {}
    for heading, key in FIELDS.items():
        value = answers.get(heading, "")
        posting[key] = "" if value == NO_RESPONSE else value
    posting["country"] = posting["country"].split()[0].lower() if posting["country"] else ""
    return posting


def band_meaning(band: str, market: str, thresholds: dict) -> str:
    q1, q2 = thresholds[market]
    c = CURRENCY[market]
    return {"low": f"up to {c}{q1:,.0f}", "mid": f"{c}{q1:,.0f} to {c}{q2:,.0f}",
            "high": f"above {c}{q2:,.0f}"}[band]


def format_reply(result: dict, country: str, thresholds: dict) -> str:
    market = MARKET_BY_COUNTRY[country]
    sen, sal = result["seniority"], result["salary"]
    odds = lambda probs: " · ".join(f"{k} {v:.2f}" for k, v in sorted(probs.items(), key=lambda kv: -kv[1]))
    lines = [
        "Here is what my model thinks 🤖",
        "",
        f"**Seniority: {sen['prediction']}** ({odds(sen['probabilities'])})",
        f"**Salary band: {sal['prediction']}**, which in {market} means "
        f"{band_meaning(sal['prediction'], market, thresholds)} a year ({odds(sal['probabilities'])})",
        "",
        "How sure is it? Above ~0.6 it is fairly confident; when two numbers are close, both are plausible.",
    ]
    if market == "US":
        lines.append("Heads up: salary predictions for the US are close to guessing (too few real US salaries to learn from).")
    lines += [
        "",
        "Honest numbers: on companies it had never seen, it scored 0.57 macro-F1 on seniority and 0.52 on salary band. "
        "[How it was built](https://github.com/Shatha-Naami/job-market-radar)",
    ]
    return "\n".join(lines)


def answer(body: str, models: dict, thresholds: dict) -> str:
    posting = parse_issue_body(body)
    if posting["country"] not in COUNTRIES:
        return (f"I can only read job ads from {', '.join(c.upper() for c in COUNTRIES)}. "
                "Open a new issue with one of those countries and I'll take a look.")
    if len(posting["description"]) < 50:
        return "That description is a bit short for me. Paste the full job description and try again."
    frame = to_frame(posting["title"], posting["description"], posting["country"], posting["location"])
    return format_reply(predict_posting(frame, models), posting["country"], thresholds)


def main() -> None:
    thresholds = json.loads(THRESHOLDS_PATH.read_text())
    reply = answer(os.environ["ISSUE_BODY"], load_models(), thresholds)
    Path(os.environ.get("REPLY_PATH", "reply.md")).write_text(reply, encoding="utf-8")
    print(reply)


if __name__ == "__main__":
    main()