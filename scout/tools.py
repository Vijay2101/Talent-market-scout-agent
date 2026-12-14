"""Adzuna jobs API exposed as a LangChain tool."""
import logging
import os
import time

import requests
from langchain_core.tools import tool

log = logging.getLogger("scout.tools")

BASE_URL = "https://api.adzuna.com/v1/api/jobs"
TIMEOUT_S = 15
MAX_ATTEMPTS = 4


def _normalise(raw: dict) -> dict:
    return {
        "id": str(raw.get("id", "")),
        "title": raw.get("title") or "",
        "company": (raw.get("company") or {}).get("display_name") or "Unknown",
        "location": (raw.get("location") or {}).get("display_name") or "",
        "created": raw.get("created"),
        "salary_min": raw.get("salary_min"),
        "salary_max": raw.get("salary_max"),
        "salary_is_predicted": str(raw.get("salary_is_predicted", "0")) == "1",
        "description": raw.get("description") or "",
        "url": raw.get("redirect_url"),
    }


@tool
def search_jobs(
    what: str,
    where: str,
    country: str,
    max_days_old: int = 30,
    page: int = 1,
    results_per_page: int = 50,
) -> dict:
    """Search real job postings on Adzuna.

    Args:
        what: job title or keywords, e.g. "data analyst".
        where: location text, e.g. "Bangalore" or "Texas".
        country: two-letter Adzuna country code, e.g. "in", "us", "gb".
        max_days_old: only return postings newer than this many days.
        page: 1-based result page.
        results_per_page: page size (max 50).

    Returns a dict with keys ok, total_count, postings (list) and error.
    Never raises: failures are reported in `error`.
    """
    app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        return {"ok": False, "total_count": 0, "postings": [], "error": "Missing Adzuna credentials"}

    params = {
        "app_id": app_id,
        "app_key": app_key,
        "what": what,
        "where": where,
        "max_days_old": max_days_old,
        "results_per_page": min(results_per_page, 50),
        "content-type": "application/json",
    }
    url = f"{BASE_URL}/{country.lower()}/search/{page}"

    log.info("search_jobs what=%r where=%r country=%s page=%s days=%s", what, where, country, page, max_days_old)
    last_error = "unknown error"
    for attempt in range(MAX_ATTEMPTS):
        try:
            resp = requests.get(url, params=params, timeout=TIMEOUT_S)
            if resp.status_code == 429 or resp.status_code >= 500:
                last_error = f"HTTP {resp.status_code}"
                log.warning("Adzuna %s (attempt %d/%d), backing off", last_error, attempt + 1, MAX_ATTEMPTS)
                time.sleep(2**attempt)  # exponential backoff: 1, 2, 4, 8s
                continue
            if resp.status_code != 200:
                # 4xx other than 429 will not succeed on retry
                log.error("Adzuna HTTP %s: %s", resp.status_code, resp.text[:200])
                return {"ok": False, "total_count": 0, "postings": [], "error": f"HTTP {resp.status_code}"}
            data = resp.json()
            log.info("Adzuna returned %d postings (total matching: %s)", len(data.get("results", [])), data.get("count"))
            return {
                "ok": True,
                "total_count": data.get("count", 0),
                "postings": [_normalise(r) for r in data.get("results", [])],
                "error": None,
            }
        except (requests.Timeout, requests.ConnectionError) as exc:
            last_error = type(exc).__name__
            log.warning("Adzuna %s (attempt %d/%d)", last_error, attempt + 1, MAX_ATTEMPTS)
            time.sleep(2**attempt)
        except ValueError:  # invalid JSON
            return {"ok": False, "total_count": 0, "postings": [], "error": "Invalid JSON response"}

    return {"ok": False, "total_count": 0, "postings": [], "error": f"Gave up after retries: {last_error}"}
