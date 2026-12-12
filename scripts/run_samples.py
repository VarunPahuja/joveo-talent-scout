"""Run the two sample scenarios the assessment asks for and save their output.

    python scripts/run_samples.py

Sample 1 is a clear request: the graph should go straight through, no pause.
Sample 2 is deliberately vague: the graph should pause, ask, and resume.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cli import run  # noqa: E402

SAMPLES = [
    {
        "name": "01_clear_data_analyst_bangalore",
        "request": "Data Analyst in Bangalore, India",
        "role": "Data Analyst",
        "location": "Bangalore",
        "country": "in",
        "answers": None,
    },
    {
        "name": "02_ambiguous_engineer_texas",
        "request": "Engineer in Texas",
        "role": "Engineer",
        "location": "Texas",
        "country": "us",
        "answers": [
            "Software engineer, backend or full stack, not civil or mechanical",
            "Austin and Dallas are fine, remote across Texas is better",
        ],
    },
]


def main() -> None:
    root = Path(__file__).resolve().parents[1] / "samples"
    for sample in SAMPLES:
        print(f"\n=== {sample['name']} ===")
        print(f"request: {sample['request']}")
        run(
            request_text=sample["request"],
            role=sample["role"],
            location=sample["location"],
            country=sample["country"],
            answers=sample["answers"],
            outdir=root / sample["name"],
            interactive=False,
        )


if __name__ == "__main__":
    main()
