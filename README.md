# Talent Market Scout Agent

A human-in-the-loop LangGraph agent that turns a hiring request into an evidence-backed
talent market brief: how many jobs are open, what they pay, which skills employers ask for,
and how hard the role will be to fill.

Built for the Joveo AI Enablement Intern technical assessment.

## What it does

Given a request such as "Data Analyst in Bangalore", the agent:

1. Reads the request into typed fields (role, location, country, seniority).
2. Decides whether the request is specific enough. If it is vague ("Engineer in Texas"),
   it **pauses**, asks one to three questions, and resumes with the answers.
3. Plans a search and fetches live postings from the Adzuna jobs API.
4. If it found too few postings, it broadens the search (alternate titles, then the whole
   country and a longer window) up to twice, then continues with what it has and says so.
5. Analyses the postings in parallel batches: skills per posting, employers, pay.
6. Writes a structured brief: summary, insights with confidence tags, recommended title,
   salary band and skills, hiring outlook, and run notes.

Every number in the brief is computed in Python from the postings that were actually
fetched. The language model writes prose around those numbers; it never invents one.

## Architecture

```
START
  |
read_request            typed fields from the raw request (structured output)
  |
assess_clarity          is the request specific enough?
  |            \
  |             clarify  <-- interrupt(): the graph pauses here
  |                |         resumes with Command(resume=answers)
  |          refine_request
  |                |
  +-----------> plan_search          what/where/days/target, clamped to sane bounds
                   |
             fetch_postings          Adzuna tool, retries, dedupe, merge across attempts
                   |
        (enough postings? no) --> broaden_search --+
                   |                               |
                 (yes) <---------------------------+
                   |
             fan_out_batches --Send--> analyse_batch (one per 25 postings, in parallel)
                   |
               summarise             Python computes every number, model writes the prose
                   |
                  END
```

Key pieces:

| File | What lives there |
| --- | --- |
| `src/state.py` | The `TypedDict` graph state and the Pydantic models that constrain model output |
| `src/nodes.py` | One function per node, plus the deterministic statistics and confidence clamping |
| `src/graph.py` | The `StateGraph`, the two routing decisions, the `MemorySaver` checkpointer |
| `src/tools/adzuna.py` | The Adzuna API wrapped as a LangChain `@tool`, with retries and error reporting |
| `src/render.py` | Brief dict to the Markdown a customer success manager reads |
| `src/cli.py` | Command line runner that handles the pause and the resume |
| `scripts/run_samples.py` | Produces the two sample runs in `samples/` |
| `tests/test_graph_offline.py` | Graph tests with a fake model and a fake jobs API, no keys or network needed |

### The two routing decisions

Both are made in the graph, not in prompt prose:

- `route_after_clarity` sends the run to `clarify` when the model says the request is vague,
  and straight to `plan_search` when it is clear.
- `route_after_fetch` sends the run to `broaden_search` when fewer than 15 postings came back
  (and fewer than two broaden rounds have run), otherwise it fans out the analysis with
  LangGraph's `Send` API.

### Human in the loop

`clarify` calls `interrupt()`, which stops the graph mid-run and hands the questions to the
caller. The run is checkpointed by `MemorySaver` under a `thread_id`, so resuming with
`Command(resume=[answers])` continues from the same point with the answers in state. The
answers are merged into the request and the request is re-read, which is why the second
sample's brief is headed "Software engineer in Texas" rather than "Engineer in Texas".

## Setup

Requires Python 3.10+.

```bash
git clone <this repo>
cd joveo-talent-scout
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # then fill in the keys
```

You need two keys:

- **Adzuna** (free): register at https://developer.adzuna.com/, activate the account from the
  email, then copy the Application ID and Application Key from
  https://developer.adzuna.com/admin/access_details. The free plan allows 25 test calls; the
  paid "API Access" plan raises that to 500 a day. Two sample runs use about eight calls.
- **An LLM**: Gemini by default (`GOOGLE_API_KEY` from https://aistudio.google.com/apikey,
  free tier, no card). OpenAI also works: set `LLM_PROVIDER=openai` and `OPENAI_API_KEY`.

No key is ever committed; `.env` is gitignored and `.env.example` lists the names only.

## Run it

Interactive, and it will ask you the clarifying questions in the terminal:

```bash
python -m src.cli --request "Data Analyst in Bangalore" --outdir out/run1
```

Non-interactive, with answers supplied up front:

```bash
python -m src.cli --request "Engineer in Texas" --country us \
  --answers '["software engineer","Austin and Dallas, remote is fine"]' --outdir out/run2
```

Each run writes `brief.json`, `brief.md` and `questions.json` into the output directory.

Regenerate both samples:

```bash
python scripts/run_samples.py
```

Run the tests (no keys or network needed):

```bash
python -m unittest discover -s tests -v
```

## Samples

`samples/01_clear_data_analyst_bangalore/` is a clear request. No pause, 60 postings,
brief written.

`samples/02_ambiguous_engineer_texas/` is deliberately vague. The graph pauses, asks two
questions, resumes with the answers, then searches for software engineer roles in Texas.
`questions.json` records exactly what was asked and answered, and the same text appears in
the brief's run notes.

Both samples were produced against the live Adzuna API and Gemini.

## Design decisions worth knowing

- **Numbers in Python, prose in the model.** Salaries, medians, skill counts and employer
  counts are computed from the fetched postings. The model only writes around them, which is
  why every figure in a brief can be traced back to a posting.
- **Confidence is capped in code.** A finding supported by under 20 percent of postings is
  Low, under 50 percent at most Medium, whatever the model claims.
- **Salary period is inferred.** Adzuna does not say whether a figure is hourly, monthly or
  annual, so the analyser infers it from the size of the number and says so in the run notes.
- **Disclosed pay beats estimated pay.** Employer-stated salaries are used first. If none were
  disclosed, the brief falls back to Adzuna's estimates and labels them as estimates.
- **One bad batch does not sink the run.** If a batch's structured-output call fails, that
  batch falls back to keyword extraction and the failure is recorded in the run notes.

## Known limitations

- Adzuna's relevance is approximate. A search for "data analyst" also returns adjacent roles,
  and the agent does not filter them out beyond what the API returns.
- Skill extraction trusts the model's reading of each posting's text. It is consistent but not
  exhaustive, and it can miss skills implied by the title only.
- The salary heuristic (hourly under 1,000, monthly under 100,000) is wrong for currencies with
  very different magnitudes. It is stated in the brief's assumptions for that reason.
- The clarifying questions come from the model, so their quality varies with the model.
- No long-term memory across runs: each run starts clean (this is the listed stretch goal).
- The free Adzuna tier allows only 25 calls, so a reviewer running many searches will need a
  paid plan or their own key.
