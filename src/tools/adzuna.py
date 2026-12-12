"""Adzuna jobs API, wrapped as a LangChain tool.

The tool is the only place that talks to the network. It returns plain
dicts, never raises on a bad response, and reports the failure in its return
value so the model and the graph can both react to it.
"""
from __future__ import annotations

import time
from typing import Any

import requests
from langchain_core.tools import tool

from ..config import Settings

BASE_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
RESULTS_PER_PAGE = 50
MAX_PAGES = 6


class AdzunaError(RuntimeError):
    pass


def _request(country: str, page: int, params: dict[str, Any], settings: Settings, attempts: int = 3) -> dict:
    """One API call with bounded retries on the failures that are worth retrying."""
    url = BASE_URL.format(country=country, page=page)
    payload = {
        "app_id": settings.adzuna_app_id,
        "app_key": settings.adzuna_app_key,
        "content-type": "application/json",
        "results_per_page": RESULTS_PER_PAGE,
        **params,
    }
    last_error = "unknown error"
    for attempt in range(1, attempts + 1):
        try:
            response = requests.get(url, params=payload, timeout=20)
        except requests.RequestException as exc:  # network, DNS, timeout
            last_error = f"network error: {exc.__class__.__name__}"
        else:
            if response.status_code == 200:
                try:
                    return response.json()
                except ValueError:
                    last_error = "response was not valid JSON"
            elif response.status_code in (429, 500, 502, 503, 504):
                last_error = f"HTTP {response.status_code}"
            else:
                # 400/401/403 will not fix themselves; stop early.
                raise AdzunaError(f"Adzuna rejected the request: HTTP {response.status_code}")
        if attempt < attempts:
            time.sleep(0.8 * attempt)
    raise AdzunaError(f"Adzuna failed after {attempts} attempts: {last_error}")


def normalise(raw: dict) -> dict:
    """Flatten one Adzuna result into the shape the rest of the pipeline uses."""
    salary_min = raw.get("salary_min")
    salary_max = raw.get("salary_max")
    return {
        "id": str(raw.get("id", "")),
        "title": (raw.get("title") or "").strip(),
        "company": ((raw.get("company") or {}).get("display_name") or "").strip(),
        "location": ((raw.get("location") or {}).get("display_name") or "").strip(),
        "created": (raw.get("created") or "")[:10],
        "salary_min": float(salary_min) if isinstance(salary_min, (int, float)) else None,
        "salary_max": float(salary_max) if isinstance(salary_max, (int, float)) else None,
        "salary_predicted": bool(raw.get("salary_is_predicted", 0)),
        "salary_period": None,  # Adzuna does not say; the analyser infers it from the amount
        "description": (raw.get("description") or "").strip(),
        "url": raw.get("redirect_url") or "",
    }


def search_postings(
    what: str,
    where: str,
    country: str = "in",
    days_back: int = 30,
    max_results: int = 60,
    settings: Settings | None = None,
) -> list[dict]:
    """Fetch and de-duplicate postings. Raises AdzunaError on failure."""
    settings = settings or Settings.load()
    collected: dict[str, dict] = {}
    page = 1
    while len(collected) < max_results and page <= MAX_PAGES:
        data = _request(
            country=country,
            page=page,
            params={"what": what, "where": where, "max_days_old": days_back, "sort_by": "date"},
            settings=settings,
        )
        results = data.get("results") or []
        if not results:
            break
        for raw in results:
            posting = normalise(raw)
            if posting["id"] and posting["id"] not in collected:
                collected[posting["id"]] = posting
        page += 1
    return list(collected.values())[:max_results]


@tool
def search_jobs(what: str, where: str, country: str = "in", days_back: int = 30, max_results: int = 60) -> dict:
    """Search live job postings.

    Args:
        what: keywords for the role, e.g. "data analyst".
        where: location keywords, e.g. "Bangalore".
        country: Adzuna country code, two letters, e.g. "in", "gb", "us".
        days_back: only postings at most this many days old.
        max_results: how many postings to return, at most 300.

    Returns:
        {"ok": True, "count": n, "postings": [...]} or {"ok": False, "error": "..."}.
    """
    try:
        postings = search_postings(what, where, country, days_back, min(int(max_results), 300))
    except AdzunaError as exc:
        return {"ok": False, "error": str(exc), "postings": [], "count": 0}
    return {"ok": True, "count": len(postings), "postings": postings}
