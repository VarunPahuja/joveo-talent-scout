"""Turn the brief dict into the Markdown a CSM would actually read."""
from __future__ import annotations


def render_markdown(brief: dict) -> str:
    stats = brief.get("stats", {})
    notes = brief.get("run_notes", {})
    lines: list[str] = []
    role = brief.get("request", {}).get("role", "")
    location = brief.get("request", {}).get("location", "") or "the country"

    lines.append(f"# Talent market brief: {role} in {location}")
    lines.append("")
    lines.append(brief.get("summary", "").strip())
    lines.append("")
    lines.append(f"**Hiring outlook:** {brief.get('hiring_outlook', 'n/a')} - {brief.get('outlook_reason', '')}")
    lines.append("")
    lines.append("## Insights")
    for insight in brief.get("insights", []):
        lines.append(
            f"- {insight.get('text', '').strip()} "
            f"_(confidence: {insight.get('confidence', 'n/a')}, {insight.get('postings', 0)} postings)_"
        )
    lines.append("")
    recommendations = brief.get("recommendations", {})
    lines.append("## Recommendations")
    lines.append(f"- **Title to advertise:** {recommendations.get('title', 'n/a')}")
    lines.append(f"- **Salary band:** {recommendations.get('salary_band', 'n/a')}")
    skills = ", ".join(recommendations.get("skills", [])) or "n/a"
    lines.append(f"- **Lead the job description with:** {skills}")
    lines.append("")
    lines.append("## Market numbers")
    lines.append(f"- Postings analysed: {stats.get('postings_analysed', 0)}")
    date_range = stats.get("date_range") or {}
    if date_range:
        lines.append(f"- Posted between {date_range.get('earliest')} and {date_range.get('latest')}")
    salary = stats.get("salary") or {}
    if salary:
        basis = salary.get("basis", "disclosed")
        label = (
            "Advertised pay, annualised"
            if basis == "disclosed"
            else "Pay, annualised, estimated by the jobs provider (no employer disclosed a salary)"
        )
        cur = salary.get("currency", "")
        lines.append(
            f"- {label}: {cur} {salary.get('median')} median, "
            f"middle 50 percent {cur} {salary.get('p25')} to {cur} {salary.get('p75')} "
            f"({salary.get('n')} postings, {salary.get('disclosed_share')} percent of the sample disclosed pay)"
        )
    else:
        lines.append("- Advertised pay: too few postings disclose a salary to report a range")
    if stats.get("top_employers"):
        employers = ", ".join(f"{e['company']} ({e['postings']})" for e in stats["top_employers"])
        lines.append(f"- Hiring most often: {employers}")
    if stats.get("top_skills"):
        skills = ", ".join(f"{s['skill']} ({s['postings']})" for s in stats["top_skills"])
        lines.append(f"- Skills by number of postings: {skills}")
    lines.append("")
    lines.append("## Run notes")
    questions = notes.get("questions_asked") or []
    answers = notes.get("answers_given") or []
    if questions:
        lines.append("**Questions asked**")
        for question, answer in zip(questions, answers + [""] * len(questions)):
            lines.append(f"- {question} -> {answer or '(no answer)'}")
    else:
        lines.append("- No clarifying questions were needed.")
    search = notes.get("search") or {}
    if search:
        lines.append(
            f"- Search: what={search.get('what_query')!r}, where={search.get('where_query')!r}, "
            f"country={search.get('country')}, days={search.get('days_back')}"
        )
    lines.append(f"- Fetch attempts: {notes.get('fetch_attempts', 0)}, broaden rounds: {notes.get('broaden_rounds', 0)}")
    for assumption in notes.get("assumptions", []):
        lines.append(f"- Assumption: {assumption}")
    for note in notes.get("notes", []):
        lines.append(f"- {note}")
    for error in notes.get("errors", []):
        lines.append(f"- Error handled: {error}")
    return "\n".join(lines).strip() + "\n"
