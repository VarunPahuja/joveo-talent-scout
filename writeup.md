# Talent Market Scout Agent: one-page write-up

## Architecture

The agent is a LangGraph `StateGraph` with a single `TypedDict` state. The state carries the
request, the clarifying questions and answers, the search plan, the fetched postings, the
per-batch skill summaries, the computed statistics and the final brief. List fields use
reducers so parallel branches can append without clobbering each other.

Nodes do one job each: read the request, judge clarity, ask, plan, fetch, broaden, analyse a
batch, summarise. Two routing decisions are made in the graph rather than inside prompts.
`route_after_clarity` decides whether to pause. `route_after_fetch` decides whether to broaden
the search or fan out the analysis, and it returns LangGraph `Send` objects so the batches run
in parallel.

The split I care most about is between numbers and prose. Salaries, medians, the middle 50
percent, skill counts and employer counts are computed in Python from the postings that were
actually fetched. The model writes the summary, the insights and the recommendations around
those numbers. That is what makes the brief traceable: any figure in it can be recomputed from
`stats` in `brief.json`.

## Human in the loop

`clarify` calls `interrupt()` with the questions. The graph stops there and returns control to
the caller. A `MemorySaver` checkpointer keyed by `thread_id` keeps the run alive, so
`Command(resume=[answers])` continues from the same node with the answers added to state.
After the resume the request is re-read, so a vague "Engineer in Texas" becomes a search for
software engineer roles and the brief is titled with the clarified role. If the request is
already specific, the node is skipped entirely by the routing edge, and the sample with
"Data Analyst in Bangalore" never pauses.

## Failure modes

- **Adzuna relevance is loose.** A "data analyst" search returns some adjacent roles. The agent
  narrows with keywords but does not re-rank, so a brief can include postings a human would
  throw out. With 60 postings from one city, that is a real source of noise.
- **Salary inference is a heuristic.** Adzuna does not say whether a number is hourly, monthly
  or annual, so I infer it from magnitude. That is right for the markets I tested and wrong for
  currencies with different scales. It is written into every brief's assumptions.
- **Most pay data is estimated, not disclosed.** In the Bangalore sample only 6 of 60 postings
  disclosed a salary. The brief says so, and when nothing is disclosed it labels the fallback
  figures as the provider's estimates. A client reading the median without that label would be
  misled, which is why the label is in the summary as well as the numbers block.
- **Skill extraction is model judgement.** It is consistent and normalises obvious variants, but
  it will miss skills that a posting only implies. A dictionary-based pass would be more
  predictable and less complete.
- **Confidence is a policy, not a measurement.** The thresholds (High at half the postings,
  Low under a fifth) are defensible but arbitrary. They are enforced in code because models
  overstate confidence on thin evidence.
- **One batch failing degrades quietly.** It falls back to keyword extraction and records the
  error in run notes, so the brief still ships. A stricter design would fail the run instead.

## What is next

- Long-term memory with a LangGraph `Store` so currency, location and seniority preferences
  carry across runs (the listed stretch goal).
- A second pause where the user approves or edits the search plan before the fetch, which
  would cut wasted API calls on a bad plan.
- Re-ranking the fetched postings against the role before analysis, so irrelevant titles stop
  reaching the skill counts.
- A small web UI that renders the pause, since a terminal is a poor place to answer questions
  about a hiring brief.
- Caching postings by (query, location, day) so repeated runs against the free API tier stay
  inside the call limit.
