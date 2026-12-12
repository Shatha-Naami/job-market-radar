"""All collection settings in one place."""
import os
from pathlib import Path

COUNTRIES = ["at", "gb", "fr", "nl", "de", "us"]   # salary-rich markets first

QUERIES = [
    "machine learning engineer",
    "data scientist",
    "AI engineer",
    "MLOps engineer",
    "deep learning",
    "NLP engineer",
    "computer vision engineer",
    "applied scientist",
]

RESULTS_PER_PAGE = 50          # Adzuna maximum
MAX_PAGES = 30     
MAX_PAGES_BY_COUNTRY = {"us": 10}    # US: few real salaries, so spend less budget there            # per (country, query), caps huge markets like the US
DAILY_BUDGET = int(os.getenv("ADZUNA_DAILY_BUDGET", "200"))   # max API calls per run
SLEEP_SECONDS = 1.5            # pause between calls (rate-limit politeness)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "jobs.db"