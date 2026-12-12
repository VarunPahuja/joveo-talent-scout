"""Offline test of the graph mechanics with no API keys and no network.

It proves the parts that are easy to get wrong: the routing decision that
causes the pause, the interrupt and resume, batching, and the brief render.
The model and the jobs API are replaced with fakes that follow the same
contracts.
"""
from __future__ import annotations

import json
import sys
import unittest
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.nodes as nodes  # noqa: E402
from langgraph.types import Command  # noqa: E402
from src.graph import build_graph  # noqa: E402
from src.render import render_markdown  # noqa: E402
from src.state import BatchSkills, BriefNarrative, ClarityCheck, PostingSkills, RequestRead, SearchPlanModel  # noqa: E402


class FakeStructured:
    def __init__(self, schema):
        self.schema = schema

    def invoke(self, messages):
        human = messages[-1][1] if isinstance(messages[-1], tuple) else str(messages[-1])
        payload = json.loads(human) if human.strip().startswith("{") else {"text": human}
        if self.schema is RequestRead:
            text = payload.get("text", "")
            role, _, location = text.partition(" in ")
            return RequestRead(role=role.strip(), location=location.strip(), country_code="us" if "Texas" in text else "in")
        if self.schema is ClarityCheck:
            role = (payload.get("role") or "").lower()
            if role in {"engineer", ""}:
                return ClarityCheck(is_clear=False, questions=["Which kind of engineer?", "Which city in Texas?"], reason="too broad")
            return ClarityCheck(is_clear=True, questions=[], reason="specific enough")
        if self.schema is SearchPlanModel:
            return SearchPlanModel(what_query=payload.get("request", {}).get("role", "data analyst"),
                                   where_query=payload.get("request", {}).get("location", ""),
                                   title_variants=["data analyst"], days_back=30, target_postings=40)
        if self.schema is BatchSkills:
            postings = payload.get("postings", [])
            return BatchSkills(postings=[PostingSkills(id=p["id"], skills=["python", "sql", "Postgres"]) for p in postings], notes=[])
        if self.schema is BriefNarrative:
            stats = payload.get("statistics", {})
            n = stats.get("postings_analysed", 0)
            return BriefNarrative(
                summary=f"{n} postings analysed.",
                insights=[{"text": "Python dominates.", "confidence": "High" if n >= 10 else "Low", "postings": n}],
                recommended_title=stats.get("role", "Data Analyst"),
                recommended_salary_band="1000000 to 1500000 annual",
                recommended_skills=["python", "sql"],
                hiring_outlook="Competitive",
                outlook_reason="Many employers, similar pay.",
            )
        raise AssertionError(f"unexpected schema {self.schema}")


class FakeLLM:
    def with_structured_output(self, schema):
        return FakeStructured(schema)


def fake_search(what, where, country="in", days_back=30, max_results=60, settings=None):
    total = 60 if what and "engineer" in what.lower() else 30
    return [
        {
            "id": f"p{i}",
            "title": f"{what} role {i}",
            "company": f"Company {i % 7}",
            "location": where or "India",
            "created": "2026-12-01",
            "salary_min": 800000 + i * 1000,
            "salary_max": 1200000 + i * 1000,
            "salary_predicted": False,
            "salary_period": None,
            "description": "Python SQL Postgres",
            "url": f"https://example.test/{i}",
        }
        for i in range(total)
    ]


class GraphOfflineTest(unittest.TestCase):
    def setUp(self):
        self._get_llm = nodes.get_llm
        self._search = nodes.search_postings
        nodes.get_llm = lambda temperature=0.0: FakeLLM()
        nodes.search_postings = fake_search

    def tearDown(self):
        nodes.get_llm = self._get_llm
        nodes.search_postings = self._search

    def _state(self, text, role, location, country="in"):
        return {
            "request": {"raw": text, "role": role, "location": location, "country_code": country},
            "fetch_attempts": 0, "broaden_rounds": 0, "batch_summaries": [], "notes": [], "errors": [],
        }

    def test_clear_request_goes_straight_through(self):
        app = build_graph()
        config = {"configurable": {"thread_id": f"t-{uuid.uuid4().hex[:6]}"}}
        result = app.invoke(self._state("Data Analyst in Bangalore", "Data Analyst", "Bangalore"), config)
        self.assertNotIn("__interrupt__", result)
        brief = result["brief"]
        self.assertEqual(brief["stats"]["postings_analysed"], 30)
        self.assertTrue(brief["summary"])
        self.assertIn("# Talent market brief", render_markdown(brief))

    def test_ambiguous_request_pauses_and_resumes(self):
        app = build_graph()
        config = {"configurable": {"thread_id": f"t-{uuid.uuid4().hex[:6]}"}}
        result = app.invoke(self._state("Engineer in Texas", "Engineer", "Texas", "us"), config)
        self.assertIn("__interrupt__", result)
        questions = result["__interrupt__"][0].value["questions"]
        self.assertEqual(len(questions), 2)
        resumed = app.invoke(Command(resume=["software engineer", "Austin"]), config)
        while "__interrupt__" in resumed:
            resumed = app.invoke(Command(resume=["software engineer", "Austin"]), config)
        brief = resumed["brief"]
        self.assertEqual(brief["run_notes"]["questions_asked"], questions)
        self.assertEqual(brief["run_notes"]["answers_given"], ["software engineer", "Austin"])
        self.assertGreater(brief["stats"]["postings_analysed"], 0)

    def test_more_than_two_hundred_postings_are_batched(self):
        """The assessment calls out 200+ postings. Prove the fan-out and merge handle it."""
        big = 240
        nodes.search_postings = lambda *a, **k: fake_search("x", "y")[:0] + [
            {
                "id": f"b{i}", "title": f"role {i}", "company": f"Co {i % 11}", "location": "y",
                "created": "2026-12-01", "salary_min": None, "salary_max": None,
                "salary_predicted": False, "salary_period": None, "description": "Python SQL", "url": "",
            }
            for i in range(big)
        ]
        app = build_graph()
        config = {"configurable": {"thread_id": f"t-{uuid.uuid4().hex[:6]}"}}
        result = app.invoke(self._state("Data Analyst in Anywhere", "Data Analyst", "Anywhere"), config)
        brief = result["brief"]
        self.assertEqual(brief["stats"]["postings_analysed"], big)
        # 240 postings at 25 per batch is 10 batches, each contributing its own summary.
        self.assertEqual(len(result["batch_summaries"]), 10)
        self.assertEqual(brief["stats"]["salary"], {})
        self.assertIn("too few postings disclose a salary", render_markdown(brief))

    def test_thin_evidence_is_marked_low(self):
        nodes.search_postings = lambda *a, **k: fake_search("x", "y")[:3]
        app = build_graph()
        config = {"configurable": {"thread_id": f"t-{uuid.uuid4().hex[:6]}"}}
        result = app.invoke(self._state("Data Analyst in Nowhere", "Data Analyst", "Nowhere"), config)
        self.assertTrue(result["brief"]["stats"]["thin_evidence"])


if __name__ == "__main__":
    unittest.main()
