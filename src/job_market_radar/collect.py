"""Collect ML/AI job postings from the Adzuna API into SQLite (resumable)."""
import os
import time

import requests
from dotenv import load_dotenv

from . import config
from .db import connect, insert_jobs, log_page, next_page

API_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"


class BudgetExhausted(Exception):
    """Raised when we hit our own daily budget or the API's rate limit."""


def fetch_page(session, country: str, query: str, page: int, creds: dict) -> list[dict]:
    params = {
        **creds,
        "results_per_page": config.RESULTS_PER_PAGE,
        "what": query,
        "content-type": "application/json",
    }
    for attempt in range(3):
        r = session.get(API_URL.format(country=country, page=page), params=params, timeout=30)
        if r.status_code == 200:
            return r.json()["results"]
        if r.status_code == 429:
            raise BudgetExhausted("API rate limit reached (HTTP 429)")
        if r.status_code >= 500:                       # server hiccup → retry
            wait = 2 ** (attempt + 1)                  # 2s, 4s, 8s (exponential backoff)
            print(f"   server error {r.status_code}, retrying in {wait}s…")
            time.sleep(wait)
            continue
        r.raise_for_status()                           # 401/403 etc. → stop with a clear error
    raise RuntimeError(f"Failed after 3 attempts: {country} / {query} / page {page}")


def main() -> None:
    load_dotenv()
    creds = {"app_id": os.environ["ADZUNA_APP_ID"], "app_key": os.environ["ADZUNA_APP_KEY"]}
    conn = connect()
    session = requests.Session()
    calls = 0
    try:
        for country in config.COUNTRIES:
            for query in config.QUERIES:
                page = next_page(conn, country, query, config.RESULTS_PER_PAGE)
                max_pages = config.MAX_PAGES_BY_COUNTRY.get(country, config.DEFAULT_MAX_PAGES)
                while page is not None and page <= max_pages:
                    if calls >= config.DAILY_BUDGET:
                        raise BudgetExhausted(f"daily budget of {config.DAILY_BUDGET} calls used")
                    jobs = fetch_page(session, country, query, page, creds)
                    calls += 1
                    new = insert_jobs(conn, jobs, country, query)
                    log_page(conn, country, query, page, len(jobs))
                    print(f"{country} | {query:26} | page {page:>2} | "
                          f"{len(jobs):>2} results | {new:>2} new")
                    if len(jobs) < config.RESULTS_PER_PAGE:
                        break
                    page += 1
                    time.sleep(config.SLEEP_SECONDS)
    except BudgetExhausted as e:
        print(f"\n⏸  Stopped: {e}. Run again later, it resumes where it left off.")
    finally:
        total = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
        real = conn.execute(
            "SELECT COUNT(*) FROM jobs WHERE salary_min IS NOT NULL AND salary_is_predicted = 0"
        ).fetchone()[0]
        print(f"\nAPI calls this run: {calls} | jobs in DB: {total} | with real salary: {real}")
        conn.close()


if __name__ == "__main__":
    main()