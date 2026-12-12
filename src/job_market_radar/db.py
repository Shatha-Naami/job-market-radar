"""SQLite storage: raw postings + a log of fetched pages (for resuming)."""
import json
import sqlite3
from datetime import datetime, timezone

from .config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id                  TEXT PRIMARY KEY,     -- Adzuna id → no duplicates
    country             TEXT NOT NULL,
    query               TEXT NOT NULL,        -- first search that found it
    title               TEXT,
    description         TEXT,
    company             TEXT,
    location            TEXT,
    salary_min          REAL,
    salary_max          REAL,
    salary_is_predicted INTEGER,
    contract_type       TEXT,
    contract_time       TEXT,
    category            TEXT,
    created             TEXT,
    redirect_url        TEXT,
    raw_json            TEXT NOT NULL,        -- the full original record
    fetched_at          TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS fetch_log (
    country    TEXT,
    query      TEXT,
    page       INTEGER,
    n_results  INTEGER,
    fetched_at TEXT,
    PRIMARY KEY (country, query, page)
);
"""

COLUMNS = ("id, country, query, title, description, company, location, salary_min, "
           "salary_max, salary_is_predicted, contract_type, contract_time, category, "
           "created, redirect_url, raw_json, fetched_at")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(SCHEMA)
    return conn


def insert_jobs(conn, jobs: list[dict], country: str, query: str) -> int:
    """Insert postings, silently skipping ids we already have. Returns # of new rows."""
    rows = []
    for j in jobs:
        predicted = j.get("salary_is_predicted")
        rows.append((
            str(j["id"]), country, query,
            j.get("title"), j.get("description"),
            (j.get("company") or {}).get("display_name"),
            (j.get("location") or {}).get("display_name"),
            j.get("salary_min"), j.get("salary_max"),
            int(predicted) if predicted is not None else None,
            j.get("contract_type"), j.get("contract_time"),
            (j.get("category") or {}).get("label"),
            j.get("created"), j.get("redirect_url"),
            json.dumps(j), now(),
        ))
    before = conn.total_changes
    conn.executemany(
        f"INSERT OR IGNORE INTO jobs ({COLUMNS}) VALUES ({', '.join('?' * 17)})", rows
    )
    conn.commit()
    return conn.total_changes - before


def log_page(conn, country: str, query: str, page: int, n_results: int) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO fetch_log VALUES (?, ?, ?, ?, ?)",
        (country, query, page, n_results, now()),
    )
    conn.commit()


def next_page(conn, country: str, query: str, results_per_page: int):
    """Which page to fetch next for this (country, query)? None = already finished."""
    row = conn.execute(
        "SELECT page, n_results FROM fetch_log WHERE country = ? AND query = ? "
        "ORDER BY page DESC LIMIT 1",
        (country, query),
    ).fetchone()
    if row is None:
        return 1
    last_page, n_results = row
    if n_results < results_per_page:      # a short page means we reached the end
        return None
    return last_page + 1