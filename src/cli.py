"""Command line entry point.

    python -m src.cli --role "Data Analyst" --location "Bangalore" --outdir out/run1

If the agent decides the request is ambiguous it pauses, prints the questions,
and waits for answers. Answers can be piped in, or passed as JSON with
--answers, which is what the sample runner does.
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

from langgraph.types import Command

from .graph import build_graph
from .render import render_markdown


def run(request_text: str, role: str, location: str, country: str, answers: list[str] | None,
        outdir: Path, interactive: bool = True) -> dict:
    app = build_graph()
    thread_id = f"tms-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}
    state = {
        "request": {"raw": request_text, "role": role, "location": location, "country_code": country},
        "fetch_attempts": 0,
        "broaden_rounds": 0,
        "batch_summaries": [],
        "notes": [],
        "errors": [],
    }

    result = app.invoke(state, config)
    asked: list[str] = []
    given: list[str] = []

    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        questions = payload.get("questions", [])
        asked.extend(questions)
        print("\nThe agent needs a little more to search well:")
        for index, question in enumerate(questions, start=1):
            print(f"  {index}. {question}")

        if answers:
            current = answers[: len(questions)]
            answers = answers[len(questions):]
        elif interactive and sys.stdin.isatty():
            current = [input(f"  answer {index}: ").strip() for index in range(1, len(questions) + 1)]
        else:
            current = ["" for _ in questions]
        given.extend(current)
        print(f"  resuming with: {current}")
        result = app.invoke(Command(resume=current), config)

    brief = result.get("brief", {})
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "brief.json").write_text(json.dumps(brief, indent=2), encoding="utf-8")
    (outdir / "brief.md").write_text(render_markdown(brief), encoding="utf-8")
    (outdir / "questions.json").write_text(
        json.dumps({"questions": asked, "answers": given}, indent=2), encoding="utf-8"
    )
    print(f"\nWrote {outdir/'brief.json'} and {outdir/'brief.md'}")
    return brief


def main() -> None:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent")
    parser.add_argument("--request", default="", help="The hiring request in plain words.")
    parser.add_argument("--role", default="", help="Role, if you would rather pass it directly.")
    parser.add_argument("--location", default="", help="Location, if you would rather pass it directly.")
    parser.add_argument("--country", default="in", help="Adzuna country code, default in.")
    parser.add_argument("--answers", default="", help="JSON list of answers, for non-interactive runs.")
    parser.add_argument("--outdir", default="out", help="Where to write the brief.")
    args = parser.parse_args()

    request_text = args.request or f"{args.role} in {args.location}".strip()
    answers = json.loads(args.answers) if args.answers else None
    run(request_text, args.role, args.location, args.country, answers, Path(args.outdir))


if __name__ == "__main__":
    main()
