"""Graph state and the Pydantic models that constrain model output.

Two layers on purpose:
- TypedDict state for what flows between nodes (LangGraph merges dict updates).
- Pydantic models for anything an LLM produces, so a malformed reply fails
  loudly at the node instead of leaking into the brief.
"""
from __future__ import annotations

import operator
from typing import Annotated, Literal, Optional, TypedDict

from pydantic import BaseModel, Field

Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]


# ---------------------------------------------------------------- LLM outputs
class RequestRead(BaseModel):
    """What the model extracts from a raw hiring request."""

    role: str = Field(description="The job title as a person would say it, e.g. 'Data Analyst'.")
    location: str = Field(description="City, region or country as given. Empty string if missing.")
    country_code: str = Field(
        default="in",
        description="Two-letter Adzuna country code: in, gb, us, au, ca, de, fr, nl, nz, sg, at, be, br, ch, es, it, mx, pl, za.",
    )
    seniority: Optional[str] = Field(default=None, description="junior, mid, senior or None.")
    work_mode: Optional[str] = Field(default=None, description="remote, hybrid, on-site or None.")
    currency: Optional[str] = Field(default=None, description="ISO currency such as INR, GBP, USD if stated.")


class ClarityCheck(BaseModel):
    """The routing decision behind the human-in-the-loop pause."""

    is_clear: bool = Field(description="True only if role and location are specific enough to search.")
    questions: list[str] = Field(
        default_factory=list,
        description="1 to 3 short questions, only when is_clear is false.",
    )
    reason: str = Field(description="One sentence on why the request is or is not clear.")


class SearchPlanModel(BaseModel):
    """The search the agent will run against the jobs API."""

    what_query: str = Field(description="Keywords for the jobs API 'what' parameter.")
    where_query: str = Field(description="Location keywords for the 'where' parameter.")
    title_variants: list[str] = Field(default_factory=list, description="Up to 5 alternate titles to widen the search.")
    days_back: int = Field(default=30, description="How many days of postings to ask for.")
    target_postings: int = Field(default=60, description="How many postings would be enough to analyse.")


class PostingSkills(BaseModel):
    """Skills named in one posting."""

    id: str = Field(description="The posting id exactly as given in the input.")
    skills: list[str] = Field(
        default_factory=list,
        description="Skills the posting actually names, lower case, one spelling each (postgres and PostgreSQL both become postgresql).",
    )


class BatchSkills(BaseModel):
    """Skills for every posting in one batch."""

    postings: list[PostingSkills] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list, description="Anything odd about this batch worth recording.")


class InsightModel(BaseModel):
    text: str = Field(description="One finding a customer success manager could repeat to a client.")
    confidence: Confidence = Field(description="High, Medium or Low.")
    postings: int = Field(description="How many analysed postings support this finding.")


class BriefNarrative(BaseModel):
    """The written half of the brief. Every number here must come from the stats block."""

    summary: str = Field(description="Two or three sentences on the market for this role and location.")
    insights: list[InsightModel] = Field(default_factory=list, description="Three to six findings.")
    recommended_title: str = Field(description="A job title to advertise.")
    recommended_salary_band: str = Field(description="A salary band in one currency and period, e.g. 'INR 6-9 lakh per year'.")
    recommended_skills: list[str] = Field(default_factory=list, description="Top skills to lead the job description with.")
    hiring_outlook: Outlook = Field(description="Favourable, Competitive or Hard to fill.")
    outlook_reason: str = Field(description="One line on why that outlook.")


# ------------------------------------------------------------------- pipeline
class HiringRequest(TypedDict, total=False):
    role: str
    location: str
    country_code: str
    seniority: Optional[str]
    work_mode: Optional[str]
    currency: Optional[str]
    raw: str


class Posting(TypedDict, total=False):
    id: str
    title: str
    company: str
    location: str
    created: str
    salary_min: Optional[float]
    salary_max: Optional[float]
    salary_predicted: bool
    salary_period: Optional[str]
    description: str
    url: str


class GraphState(TypedDict, total=False):
    """Everything the graph carries. Reducers append; plain keys overwrite."""

    request: HiringRequest
    questions: list[str]
    answers: list[str]
    clarity_reason: str
    plan: dict
    postings: list[Posting]
    fetch_attempts: int
    broaden_rounds: int
    batch_summaries: Annotated[list[dict], operator.add]
    stats: dict
    brief: dict
    notes: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]
