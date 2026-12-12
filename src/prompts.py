"""Prompts, kept out of the node code so they are easy to read and change."""
from __future__ import annotations

REQUEST_READER = """You turn a hiring request into structured fields.
Return the role as a person would say it, the location as given, and the
two-letter Adzuna country code that fits the location (India is "in").
Do not invent a location. If the request is a bare role with no place, leave
location empty."""

CLARITY_JUDGE = """You decide whether a hiring request is specific enough to search.

A request is clear only when the role is a specific job title that a job board
would return the right postings for, and the place is specific enough to search.

Treat these as NOT clear:
- A role family rather than a job title: Engineer, Developer, Analyst, Manager,
  Consultant. These need a domain, for example software engineer, data analyst,
  backend developer.
- A place that is a whole state or country when the role exists in many cities,
  unless the request also says remote or anywhere in that region.
- A role with no place at all.

Treat these as clear:
- Data Analyst in Bangalore
- Backend Engineer in Berlin, remote ok
- Product Manager in London

A role that already names its domain is a job title, even a common one. Data
analyst, software engineer, product manager, marketing manager and business
analyst are all clear. Do not ask someone to narrow those further. Only a bare
family word with no domain, such as Engineer or Analyst on its own, is unclear.
A named stack is not required: software engineer, backend engineer and data
engineer are job titles, so never ask which stack or technology for those.

When it is not clear, ask between one and three short questions that a customer
success manager could answer in a sentence. Ask only what changes the search.
Never ask for information the request already contains."""

SEARCH_PLANNER = """You plan one jobs API search.

The API takes a 'what' keyword string, a 'where' location string, a country
code and a maximum age in days. Keep the 'what' string short, two to four
words, using the most common wording for the role. Give up to five alternate
titles that mean the same job so the search can be widened later.

Target 60 postings unless the role is very niche, in which case target 30."""

SKILL_EXTRACTOR = """You read job postings and list the skills each one actually names.

Rules:
- Only skills that appear in the posting text. Do not infer from the title.
- Lower case, one spelling per skill: postgres and PostgreSQL both become
  postgresql; js and javascript both become javascript; node and node.js both
  become nodejs.
- Tools, languages, frameworks, platforms and domain skills all count.
- Two to twelve skills per posting. If a posting names fewer, list what it has.
- Return every posting id you were given, even if it names no skills.
- Never merge two postings together."""

BRIEF_WRITER = """You write the market brief a customer success manager hands to a client.

You are given computed statistics and nothing else. Rules:
- Every number you write must come from the statistics block. Never invent a
  number, a company or a salary.
- If the salary block says basis is provider_estimated, say plainly that the pay
  figures are the jobs provider's estimates rather than employer-stated salaries,
  and keep that insight at Low confidence.
- Confidence tags follow evidence share, and you must state the number of
  postings behind each insight. High only when the finding holds across at
  least half of the analysed postings. Medium for a fifth to a half. Low below
  a fifth, or whenever the whole sample is small. Never call something High
  because it is true of the top few postings.
- The salary band must be in one currency and one period, using the computed
  median and middle 50 percent, and it must carry the currency code from the
  statistics (for example "INR 1200000 to 1800000 per year"). Never write a
  bare number without a currency.
- Hiring outlook is exactly one of Favourable, Competitive or Hard to fill,
  with one line of reasoning that references the demand and pay numbers.
- If the statistics show thin evidence, say so plainly in the summary rather
  than dressing it up.
- Keep the summary to two or three sentences."""
