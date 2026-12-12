"""Graph nodes. Each one does one job and returns only the keys it changes,
which is what LangGraph merges into the running state."""
from __future__ import annotations

import json
import statistics

from langgraph.types import interrupt

from .config import get_llm
from .prompts import (
    BRIEF_WRITER,
    CLARITY_JUDGE,
    REQUEST_READER,
    SEARCH_PLANNER,
    SKILL_EXTRACTOR,
)
from .state import (
    BatchSkills,
    BriefNarrative,
    ClarityCheck,
    RequestRead,
    SearchPlanModel,
)
from .tools.adzuna import AdzunaError, search_postings

BATCH_SIZE = 25          # postings per analysis call, keeps us inside the context window
THIN_EVIDENCE = 10       # below this many postings, every insight is Low confidence
CURRENCY_BY_COUNTRY = {
    "in": "INR", "gb": "GBP", "us": "USD", "au": "AUD", "ca": "CAD", "de": "EUR",
    "fr": "EUR", "nl": "EUR", "ie": "EUR", "it": "EUR", "es": "EUR", "at": "EUR",
    "be": "EUR", "ch": "CHF", "nz": "NZD", "sg": "SGD", "br": "BRL", "mx": "MXN",
    "pl": "PLN", "za": "ZAR",
}

KEYWORDS = [
    "python", "sql", "excel", "tableau", "power bi", "looker", "pandas", "spark",
    "aws", "azure", "gcp", "docker", "kubernetes", "airflow", "dbt", "snowflake",
    "bigquery", "machine learning", "statistics", "java", "scala", "javascript",
    "typescript", "react", "nodejs", "postgresql", "mongodb", "r",
]


def _chunks(items: list, size: int) -> list[list]:
    return [items[i:i + size] for i in range(0, len(items), size)]


def _money_to_annual(amount: float) -> float:
    """Adzuna gives no salary period, so infer it from the size of the number.

    Documented heuristic: under 1,000 is hourly, under 100,000 is monthly,
    anything larger is already annual.
    """
    if amount < 1_000:
        return amount * 2080
    if amount < 100_000:
        return amount * 12
    return amount


def _normalise_skill(name: str) -> str:
    key = name.strip().lower().replace(" ", "")
    aliases = {
        "postgres": "postgresql", "postgre": "postgresql", "psql": "postgresql",
        "js": "javascript", "node": "nodejs", "node.js": "nodejs", "py": "python",
        "golang": "go", "k8s": "kubernetes", "powerbi": "power bi",
        "ml": "machine learning", "ai": "artificial intelligence",
    }
    return aliases.get(key, name.strip().lower())


def _keyword_skills(text: str) -> list[str]:
    lowered = text.lower()
    return [_normalise_skill(k) for k in KEYWORDS if k in lowered]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    position = (len(values) - 1) * pct / 100
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    weight = position - lower
    return values[lower] * (1 - weight) + values[upper] * weight


# ----------------------------------------------------------------------- nodes
def read_request(state: dict) -> dict:
    """Turn the raw request into typed fields."""
    raw = state.get("request", {}).get("raw", "")
    structured = get_llm().with_structured_output(RequestRead)
    try:
        parsed: RequestRead = structured.invoke(
            [("system", REQUEST_READER), ("human", raw or json.dumps(state.get("request", {})))]
        )
        request = {
            "role": parsed.role.strip(),
            "location": parsed.location.strip(),
            "country_code": (parsed.country_code or "in").strip().lower()[:2],
            "seniority": parsed.seniority,
            "work_mode": parsed.work_mode,
            "currency": parsed.currency,
            "raw": raw,
        }
    except Exception as exc:
        given = state.get("request", {})
        return {
            "request": {
                "role": given.get("role", ""),
                "location": given.get("location", ""),
                "country_code": given.get("country_code", "in"),
                "raw": raw,
            },
            "errors": [f"request parsing fell back to the raw fields: {exc}"],
        }
    return {"request": request}


def assess_clarity(state: dict) -> dict:
    """Decide whether to pause. Its output drives the routing edge after it."""
    request = state["request"]
    judge = get_llm().with_structured_output(ClarityCheck)
    try:
        verdict: ClarityCheck = judge.invoke(
            [
                ("system", CLARITY_JUDGE),
                ("human", json.dumps({k: v for k, v in request.items() if k != "raw"})),
            ]
        )
    except Exception as exc:
        return {
            "questions": ["Which specific role and location should I search?"],
            "clarity_reason": "clarity check failed, asking instead of guessing",
            "errors": [f"clarity check failed: {exc}"],
        }
    questions = [q.strip() for q in verdict.questions if q.strip()][:3]
    if verdict.is_clear and not questions:
        return {"questions": [], "clarity_reason": verdict.reason}
    return {"questions": questions, "clarity_reason": verdict.reason}


def refine_request(state: dict) -> dict:
    """Re-read the request after the answers, so the brief names the clarified role."""
    return read_request(state)


def clarify(state: dict) -> dict:
    """Pause the graph and ask the user. Whatever Command(resume=...) passes in
    becomes the return value of interrupt()."""
    answers = interrupt({"questions": state.get("questions", []), "request": state.get("request", {})})
    if isinstance(answers, dict):
        answers = answers.get("answers", [])
    answers = [str(a).strip() for a in answers if str(a).strip()]
    request = dict(state["request"])
    merged = " ".join(answers)
    if merged:
        request["raw"] = (request.get("raw", "") + " " + merged).strip()
    return {"answers": answers, "request": request}


def plan_search(state: dict) -> dict:
    """Ask the model for one search plan, then clamp the numbers to sane bounds."""
    request = state["request"]
    planner = get_llm().with_structured_output(SearchPlanModel)
    try:
        plan: SearchPlanModel = planner.invoke(
            [
                ("system", SEARCH_PLANNER),
                (
                    "human",
                    json.dumps(
                        {
                            "request": request,
                            "answers": state.get("answers", []),
                            "attempt": state.get("fetch_attempts", 0) + 1,
                        }
                    ),
                ),
            ]
        )
        result = {
            "what_query": plan.what_query.strip(),
            "where_query": plan.where_query.strip(),
            "title_variants": [t.strip() for t in plan.title_variants if t.strip()][:5],
            "days_back": max(7, min(plan.days_back, 90)),
            "target_postings": max(20, min(plan.target_postings, 300)),
            "country": request.get("country_code", "in"),
        }
    except Exception as exc:
        return {
            "plan": {
                "what_query": request.get("role", ""),
                "where_query": request.get("location", ""),
                "title_variants": [],
                "days_back": 30,
                "target_postings": 60,
                "country": request.get("country_code", "in"),
            },
            "errors": [f"planning fell back to the raw request: {exc}"],
        }
    return {"plan": result}


def fetch_postings(state: dict) -> dict:
    """Call the jobs API. On failure the graph keeps going with what it has."""
    plan = state["plan"]
    attempt = state.get("fetch_attempts", 0) + 1
    try:
        postings = search_postings(
            what=plan["what_query"],
            where=plan["where_query"],
            country=plan.get("country", "in"),
            days_back=plan.get("days_back", 30),
            max_results=plan.get("target_postings", 60),
        )
    except AdzunaError as exc:
        return {
            "postings": [],
            "fetch_attempts": attempt,
            "errors": [f"jobs API failed on attempt {attempt}: {exc}"],
            "notes": [f"Search attempt {attempt} failed at the jobs API."],
        }
    # Keep what earlier attempts found: a broadened search can return fewer
    # postings than the narrow one, and losing them would be wrong.
    merged: dict[str, dict] = {p["id"]: p for p in state.get("postings", [])}
    for posting in postings:
        merged.setdefault(posting["id"], posting)
    notes = []
    if not postings:
        notes.append(
            f"Search attempt {attempt} returned no postings for {plan['what_query']!r} in {plan['where_query']!r}."
        )
    return {"postings": list(merged.values()), "fetch_attempts": attempt, "notes": notes}


def broaden_search(state: dict) -> dict:
    """Widen the net: alternate titles, then the whole country and a longer window."""
    plan = dict(state["plan"])
    rounds = state.get("broaden_rounds", 0) + 1
    variants = plan.get("title_variants") or []
    if variants and rounds <= len(variants):
        plan["what_query"] = variants[rounds - 1]
    if rounds >= 2:
        plan["where_query"] = ""
        plan["days_back"] = min(plan.get("days_back", 30) * 2, 90)
    plan["target_postings"] = min(plan.get("target_postings", 60) + 40, 300)
    return {
        "plan": plan,
        "broaden_rounds": rounds,
        "notes": [
            f"Broadened the search (round {rounds}): what={plan['what_query']!r}, "
            f"where={plan['where_query']!r}, days={plan['days_back']}."
        ],
    }


def batch_sends(state: dict) -> list:
    """Build one Send per batch, so the analysis runs in parallel.

    Used by the routing function, not as a node: LangGraph only accepts Send
    objects from a conditional edge.
    """
    from langgraph.types import Send

    postings = state.get("postings", [])
    if not postings:
        return [Send("summarise", dict(state))]
    return [
        Send(
            "analyse_batch",
            {
                "batch": batch,
                "batch_index": index,
                "role": state["request"].get("role", ""),
                "location": state["request"].get("location", ""),
            },
        )
        for index, batch in enumerate(_chunks(postings, BATCH_SIZE))
    ]


def analyse_batch(payload: dict) -> dict:
    """Extract skills for one batch with a structured-output call."""
    batch = payload["batch"]
    slim = [{"id": p["id"], "title": p["title"], "description": p["description"][:1200]} for p in batch]
    extractor = get_llm().with_structured_output(BatchSkills)
    try:
        parsed: BatchSkills = extractor.invoke(
            [("system", SKILL_EXTRACTOR), ("human", json.dumps({"role": payload.get("role"), "postings": slim}))]
        )
        skills = {entry.id: [_normalise_skill(s) for s in entry.skills if s.strip()] for entry in parsed.postings}
        notes = parsed.notes
    except Exception as exc:
        skills = {p["id"]: _keyword_skills(p["description"]) for p in batch}
        notes = [f"batch {payload.get('batch_index')} fell back to keyword extraction: {exc}"]
    return {
        "batch_summaries": [{"batch_index": payload.get("batch_index"), "skills": skills, "notes": notes}],
        "notes": notes,
    }


def summarise(state: dict) -> dict:
    """Compute every number in Python, then let the model write the prose around them."""
    postings = state.get("postings", [])
    skills_by_posting: dict[str, list[str]] = {}
    for summary in state.get("batch_summaries", []):
        skills_by_posting.update(summary.get("skills", {}))

    employers: dict[str, int] = {}
    for posting in postings:
        company = posting.get("company") or "unknown"
        employers[company] = employers.get(company, 0) + 1
    top_employers = sorted(employers.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    dates = sorted(p["created"] for p in postings if p.get("created"))

    # Pay has two sources. Employer-disclosed salaries are the real evidence.
    # Adzuna also estimates some salaries; those are kept apart and only used,
    # clearly labelled, when nothing was disclosed at all.
    disclosed_values: list[float] = []
    predicted_values: list[float] = []
    disclosed = 0
    predicted = 0
    for posting in postings:
        low, high = posting.get("salary_min"), posting.get("salary_max")
        if not (low or high):
            continue
        amount = (low + high) / 2 if (low and high) else (low or high)
        annual = _money_to_annual(amount)
        if posting.get("salary_predicted"):
            predicted += 1
            predicted_values.append(annual)
        else:
            disclosed += 1
            disclosed_values.append(annual)

    currency = CURRENCY_BY_COUNTRY.get(state["request"].get("country_code", ""), "")
    salary = {}
    values, basis = (disclosed_values, "disclosed") if disclosed_values else (predicted_values, "provider_estimated")
    if values:
        values.sort()
        salary = {
            "median": round(statistics.median(values)),
            "p25": round(_percentile(values, 25)),
            "p75": round(_percentile(values, 75)),
            "disclosed_share": round(100 * disclosed / max(len(postings), 1)),
            "n": len(values),
            "currency": currency,
            "basis": basis,
        }

    counts: dict[str, int] = {}
    for posting in postings:
        for skill in set(skills_by_posting.get(posting["id"], [])):
            counts[skill] = counts.get(skill, 0) + 1
    top_skills = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]

    stats = {
        "role": state["request"].get("role", ""),
        "location": state["request"].get("location", ""),
        "postings_analysed": len(postings),
        "date_range": {"earliest": dates[0], "latest": dates[-1]} if dates else None,
        "top_employers": [{"company": c, "postings": n} for c, n in top_employers],
        "salary": salary,
        "top_skills": [{"skill": s, "postings": n} for s, n in top_skills],
        "currency": currency,
        "salaries_disclosed": disclosed,
        "salaries_estimated_by_provider": predicted,
        "thin_evidence": len(postings) < THIN_EVIDENCE,
        "fetch_attempts": state.get("fetch_attempts", 0),
        "broaden_rounds": state.get("broaden_rounds", 0),
    }

    narrative = _write_narrative(stats, state)
    narrative["insights"] = _clamp_confidence(narrative.get("insights", []), len(postings))
    brief = {
        "request": {
            "role": state["request"].get("role", ""),
            "location": state["request"].get("location", ""),
            "country": state["request"].get("country_code", ""),
        },
        "summary": narrative.get("summary", ""),
        "insights": narrative.get("insights", []),
        "recommendations": {
            "title": narrative.get("recommended_title", ""),
            "salary_band": narrative.get("recommended_salary_band", ""),
            "skills": narrative.get("recommended_skills", []),
        },
        "hiring_outlook": narrative.get("hiring_outlook", ""),
        "outlook_reason": narrative.get("outlook_reason", ""),
        "run_notes": {
            "questions_asked": state.get("questions", []),
            "answers_given": state.get("answers", []),
            "postings_analysed": len(postings),
            "search": state.get("plan", {}),
            "fetch_attempts": state.get("fetch_attempts", 0),
            "broaden_rounds": state.get("broaden_rounds", 0),
            "assumptions": [
                "Salary period is inferred from the amount: under 1,000 treated as hourly, under 100,000 as monthly, otherwise annual.",
                "Skills are counted once per posting, from the posting text only.",
                "Pay statistics prefer salaries the employer disclosed; if none are disclosed, the brief says so and falls back to Adzuna estimates, labelled as estimates.",
                "Confidence is capped by evidence: Low under 20 percent of postings, at most Medium under 50 percent.",
            ],
            "errors": state.get("errors", []),
            "notes": state.get("notes", []),
        },
        "stats": stats,
    }
    return {"stats": stats, "brief": brief}


def _clamp_confidence(insights: list[dict], total: int) -> list[dict]:
    """Never let the model claim high confidence on thin evidence.

    High needs the finding to hold across at least half the postings; below a
    fifth it is Low no matter what the model said. This is deliberately in code,
    not only in the prompt.
    """
    if not total:
        return insights
    for insight in insights:
        share = (insight.get("postings") or 0) / total
        if total < THIN_EVIDENCE or share < 0.2:
            insight["confidence"] = "Low"
        elif share < 0.5 and insight.get("confidence") == "High":
            insight["confidence"] = "Medium"
    return insights


def _write_narrative(stats: dict, state: dict) -> dict:
    """The only place the model writes prose. It sees the numbers, never the raw postings."""
    writer = get_llm().with_structured_output(BriefNarrative)
    payload = {"statistics": stats, "notes": state.get("notes", []), "errors": state.get("errors", [])}
    try:
        parsed: BriefNarrative = writer.invoke([("system", BRIEF_WRITER), ("human", json.dumps(payload))])
        return parsed.model_dump()
    except Exception as exc:
        return {
            "summary": _fallback_summary(stats),
            "insights": _fallback_insights(stats),
            "recommended_title": stats.get("role", ""),
            "recommended_salary_band": _fallback_band(stats),
            "recommended_skills": [s["skill"] for s in stats.get("top_skills", [])[:5]],
            "hiring_outlook": "Competitive",
            "outlook_reason": "Outlook could not be written because the model call failed; see run notes.",
            "notes": [f"narrative fell back to computed text: {exc}"],
        }


def _fallback_summary(stats: dict) -> str:
    n = stats.get("postings_analysed", 0)
    return (
        f"{n} live postings for {stats.get('role')} in {stats.get('location') or 'the country'} were analysed. "
        f"The brief below is generated from the computed statistics because the language model call did not complete."
    )


def _fallback_insights(stats: dict) -> list[dict]:
    n = stats.get("postings_analysed", 0)
    confidence = "Low" if stats.get("thin_evidence") else "Medium"
    insights = []
    if stats.get("top_skills"):
        top = ", ".join(s["skill"] for s in stats["top_skills"][:5])
        insights.append({"text": f"Most requested skills: {top}.", "confidence": confidence, "postings": n})
    if stats.get("salary"):
        salary = stats["salary"]
        insights.append({
            "text": f"Median advertised pay is {salary['median']} annual across {salary['n']} postings that disclose pay.",
            "confidence": confidence,
            "postings": salary["n"],
        })
    return insights


def _fallback_band(stats: dict) -> str:
    salary = stats.get("salary") or {}
    if not salary:
        return "Pay not disclosed in enough postings to set a band."
    return f"{salary.get('currency', '')} {salary['p25']} to {salary['p75']} per year".strip()
