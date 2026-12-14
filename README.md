# Talent Market Scout Agent

A human-in-the-loop AI agent built with **LangGraph** and **LangChain**. It turns a hiring request such as "Data Analyst, Bangalore" into an evidence-backed talent market brief: how many jobs are open, what they pay, which skills employers want, and how hard the role is to hire.

It asks the user for anything it is missing, fetches real postings from the **Adzuna** jobs API through tool calling, analyses them in parallel batches with **Google Gemini**, and outputs the brief as JSON and Markdown. Every number is computed in code from the postings, not written by the LLM.

## Contents

- [Features](#features)
- [How it works](#how-it-works)
- [Models and LLM usage](#models-and-llm-usage)
- [Human-in-the-loop](#human-in-the-loop)
- [Long-term memory](#long-term-memory)
- [The brief](#the-brief)
- [Setup](#setup)
- [Run](#run)
- [Deploy on Streamlit Community Cloud](#deploy-on-streamlit-community-cloud)
- [Configuration](#configuration)
- [Project layout](#project-layout)
- [Reliability and edge cases](#reliability-and-edge-cases)
- [Known limitations](#known-limitations)

## Features

| Area | What is implemented |
| --- | --- |
| Graph | One `StateGraph` over a typed `AgentState`, 11 nodes, 3 conditional routing decisions |
| Pause 1 | Clarifying questions via `interrupt()`, resumed with `Command(resume=...)` |
| Pause 2 | The user approves or edits the search plan before any API call, and the revised plan is shown again |
| Checkpointing | `MemorySaver`, so a paused run resumes on the same thread |
| Tool calling | Adzuna search is a LangChain `@tool` bound to the model, which chooses the queries |
| Parallelism | Batch analysis fans out with LangGraph's `Send` API |
| Structured output | Pydantic models for intake, plan, batch analysis, skill merging, narrative and the final brief |
| Fallback | Retries, then a second Gemini model when the first fails or returns malformed output |
| Long-term memory | LangGraph `Store` remembering preferences and past searches per session, with a UI button to inspect it |
| UI | Streamlit chat app that handles both pauses, plus a CLI |
| Observability | Every node is logged with timing, pauses, notes and failures |

## How it works

```mermaid
flowchart TD
    A[intake] --> B{request clear?}
    B -- no --> C[clarify: pause 1]
    C --> B
    B -- yes --> D[plan_search]
    D --> E[approve_plan: pause 2]
    E -- edited --> E
    E -- approved --> F[fetch: tool calls and dedupe]
    F --> G{enough postings?}
    G -- too few, max 2 retries --> H[broaden]
    H --> F
    G -- yes or retries used --> I[prepare_analysis]
    I --> J[analyse_batch x N, parallel Send]
    J --> K[aggregate]
    K --> L[write_brief]
    L --> M[remember]
```

1. **Intake.** The LLM parses the request into role, location, seniority, remote or on-site and currency. If the session already has remembered preferences, they are included as context.
2. **Clarify (pause 1).** If the role or location is too vague ("Engineer", "Texas"), the graph pauses with 1-3 questions. The reply is parsed back into the request. A vague reply triggers another round, capped at 3, after which the agent proceeds and records its assumptions. Clear requests skip the pause.
3. **Plan and approve (pause 2).** The LLM drafts a search plan: title variants, fallback titles, location, broader location, Adzuna country code, date range, target postings and currency (only if the user asked for one). The user can approve it or type changes in plain language, and the revised plan is shown again before fetching.
4. **Fetch.** The model is bound to the `search_jobs` tool and decides which queries to run. Calls are capped (6 per round, up to 5 pages each), postings are normalised and deduplicated by id and by (title, company, location). If fewer than 30 postings match the requested titles, the node `broaden` runs. The first retry adds the fallback titles and extends the date range to 90 days. The second widens the location to the broader region and extends the range to 180 days. Each retry fetches again, at most twice. After that the run continues with what it has and the brief says so.
5. **Analyse.** Postings are split into batches of 50 (at most 400 analysed). One worker per batch runs in parallel through `Send`. For each posting the LLM returns whether it is relevant, the skills it lists, and the period of its salary (hourly, daily, weekly, monthly, annual or unknown). A second LLM call merges spelling variants of skills ("Postgres" and "PostgreSQL"). Then code computes everything numeric.
6. **Brief.** The LLM writes only the summary, the suggested job title and the one-line outlook reason, through Pydantic structured output. Insights, pay band, top skills, confidence tags and the outlook rating come from code.
7. **Remember.** Preferences and the finished search are written to the session store.

### State

`AgentState` in [scout/state.py](scout/state.py) is a `TypedDict`. Each field has one owner node.

| Group | Fields |
| --- | --- |
| Input | `raw_request`, `auto_approve`, `ask_optional` |
| Parsed request | `role`, `location`, `seniority`, `remote`, `currency` |
| Clarification | `needs_clarification`, `questions`, `clarify_message`, `clarify_rounds`, `qa_log` |
| Search | `search_plan`, `postings`, `fetched_total`, `retry_count`, `fetch_error`, `plan_changed`, `requested_currency` |
| Analysis | `batch_results`, `metrics` |
| Output | `brief`, `run_notes` |

`qa_log`, `batch_results` and `run_notes` use an `operator.add` reducer, so several rounds or parallel workers append instead of overwriting each other.

## Models and LLM usage

**Provider:** Google Gemini through `langchain-google-genai` (`ChatGoogleGenerativeAI`). Defaults are in [scout/config.py](scout/config.py) and can be overridden with environment variables.

| Role | Default model | Override |
| --- | --- | --- |
| Primary | `gemini-3.5-flash-lite` | `PRIMARY_MODEL` |
| Fallback | `gemini-3.1-flash-lite` | `FALLBACK_MODEL` |

**Reliability around every call** ([scout/llm.py](scout/llm.py)): a 60-second timeout, client-side retries, structured output validated by Pydantic, then a retry wrapper, and finally automatic fallback to the second model if the first still fails.

**Where the LLM is used, and where it is not**

| Step | LLM call | Output schema |
| --- | --- | --- |
| Intake and clarification | parse the request, write natural questions, read answers | `ParsedRequest` |
| Plan | draft the search plan | `SearchPlan` |
| Plan edit | apply the user's changes | `SearchPlan` |
| Fetch | choose the Adzuna queries (tool calling) | `search_jobs` tool calls |
| Batch analysis | relevance, skills, pay period per posting | `BatchAnalysis` |
| Skill merge | group spelling variants under one name | `SkillCanonicalisation` |
| Narrative | summary, job title, outlook reason | `BriefNarrative` |

A clear request costs about 7 LLM calls and about 3 Adzuna calls.

**Done in code, never by the LLM:** deduplication, annualising pay, median and middle 50%, outlier removal, disclosure rate, employer counts, posting age, skill counts (once per posting), confidence tags, the hiring outlook rating, and the pay band text.

## Human-in-the-loop

- **Where.** `clarify` (pause 1) and `approve_plan` (pause 2), both in [scout/nodes.py](scout/nodes.py).
- **How it pauses.** The node calls `interrupt(payload)`. LangGraph saves the state to the checkpointer and returns the payload to the caller under `__interrupt__`.
- **How it resumes.** The caller invokes the graph again with `Command(resume=answer)` and the same `thread_id`. `interrupt()` returns the answer inside the same node, so nothing before the pause runs twice.
- **Plan editing.** If the user edits the plan instead of approving, a conditional edge loops back to `approve_plan` and shows the revised plan again for confirmation.
- **Detail.** LangGraph ignores falsy resume values, so the CLI sends "ok" or "no preference" instead of an empty string.

## Long-term memory

Short-term state is per conversation (thread) and lives in the checkpointer. **Long-term memory** is a LangGraph `Store` ([scout/memory.py](scout/memory.py)) that outlives a single conversation, so the agent remembers things across conversations in the same browser session.

**What is stored**

| Namespace | Content |
| --- | --- |
| `("session", <session_id>, "preferences")` | One profile: location, country, seniority, remote, and currency (only if the user explicitly asked for one) |
| `("session", <session_id>, "searches")` | One record per search: role, location, country, postings analysed, outlook, timestamp |

**How it is used**
- The `remember` node writes both after each finished search. Unknown values never overwrite known ones.
- At intake, `recall_text()` adds a short description of what is remembered to the prompt, so the agent can use it as context (for example reusing a currency).
- The UI sidebar has a **Session memory** button that shows the remembered preferences and searches, with a **Clear memory** button. Opening it does not interrupt a running conversation.
- Memory is scoped by a per-browser session id, so one visitor never sees another's data.

**Scope and limits.** The store is `InMemoryStore`: it lasts for the browser session and is lost when the server restarts. It is not shared between users. A persistent backend (SQLite or Postgres store) would be a drop-in replacement.

## The brief

Output is a validated `MarketBrief` rendered to JSON and Markdown.

| Section | Content |
| --- | --- |
| Summary | 2-3 sentences on the market for the role and location |
| Insights | Findings, each with a confidence tag and the number of postings behind it |
| Recommendations | Suggested job title (chosen from observed titles), salary band, top skills to lead the job description with |
| Hiring outlook | Exactly one of Favourable, Competitive, Hard to fill, with a one-line reason |
| Run notes | Questions asked and answers given, postings fetched and analysed, broadening retries, assumptions and warnings |

**Confidence tags** (by number of supporting postings): High at 30 or more, Medium at 10 or more, otherwise Low. Pay confidence is capped at Medium when fewer than 25% of postings disclose pay.

**Hiring outlook** is a rule-based score. One point each for 100 or more relevant postings, 25 or more distinct employers, 50% or more posted in the last 14 days, and 6 or more skills per posting. Score 0-1 is Favourable, 2-3 is Competitive, 4 is Hard to fill. It is a proxy built from posting-side signals only.

**Compensation.** Salaries Adzuna marks as predicted are ignored. The LLM reads the pay period of each posting, code converts to annual (hourly x 2080, daily x 260, weekly x 52, monthly x 12), and postings with an unclear period are excluded rather than guessed. Median and middle 50% are reported after IQR outlier removal, in one currency, with the share of postings that disclose pay.

**Skills.** Counted once per posting after the merge step. Because Adzuna truncates descriptions, the share is measured against postings that list at least one skill and labelled a lower bound.

## Setup

Requires Python 3.12 or later (developed on 3.14).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt     # or: uv pip install -r requirements.txt
cp .env.example .env                # then fill in the keys
```

| Variable | Required | Where to get it |
| --- | --- | --- |
| `GEMINI_API_KEY` | yes | https://aistudio.google.com/apikey |
| `ADZUNA_APP_ID` | yes | https://developer.adzuna.com |
| `ADZUNA_APP_KEY` | yes | https://developer.adzuna.com |
| `PRIMARY_MODEL`, `FALLBACK_MODEL` | no | override the Gemini models |

Never commit `.env`.

## Run

**Web UI**

```bash
streamlit run app.py
```

The chat handles both pauses. The sidebar has **New conversation**, **Session memory** (what the agent remembers, with a clear button) and a read-only history of earlier briefs in this session. The UI does not write files.

**Command line**

```bash
python main.py "Data Analyst, Bangalore"
python main.py "Engineer, Texas"
```

| Flag | Effect |
| --- | --- |
| `--auto-approve` | skip the plan-approval pause |
| `--ask-details` | also ask about missing seniority, remote or on-site, and currency |
| `--no-save` | do not write the run to `samples/` |

The CLI saves runs that analysed at least one posting to `samples/<role>_<location>/` as `brief.json`, `brief.md` and `questions.json`. Failed or empty runs are never saved. Logs go to `logs/scout.log`.

## Deploy on Streamlit Community Cloud

1. Push the repo to GitHub (without `.env`).
2. On https://share.streamlit.io create an app with `app.py` as the main file. Under Advanced settings choose Python 3.12 or 3.13.
3. In the app's Secrets, add:

```toml
GEMINI_API_KEY = "..."
ADZUNA_APP_ID = "..."
ADZUNA_APP_KEY = "..."
```

Top-level secrets are exposed as environment variables, so no code change is needed. The UI does not write to disk, and logging falls back to the console if `logs/` cannot be created.

## Configuration

All thresholds are in [scout/config.py](scout/config.py).

| Setting | Value | Meaning |
| --- | --- | --- |
| `MIN_RELEVANT_POSTINGS` | 30 | below this the search is broadened |
| `MAX_BROADEN_RETRIES` | 2 | broadening rounds |
| `MAX_CLARIFY_ROUNDS` | 3 | clarifying rounds before proceeding with assumptions |
| `MAX_TOOL_CALLS_PER_FETCH` | 6 | Adzuna queries per fetch round |
| `MAX_PAGES_PER_QUERY` | 5 | pages per query (50 results each) |
| `BATCH_SIZE` | 50 | postings per LLM analysis call |
| `MAX_POSTINGS_ANALYSED` | 400 | cost guard |
| `MAX_POSTINGS_PER_EMPLOYER` | 8 | keeps one recruiter from dominating |
| `MAX_SKILLS_TO_MERGE` | 400 | distinct skill strings sent to the merge call |
| `CONFIDENCE_HIGH` / `CONFIDENCE_MEDIUM` | 30 / 10 | confidence thresholds |

Adzuna countries supported: gb, us, au, ca, in, sg, nz, za, br, mx, pl, ch, de, fr, es, it, nl, at, be.

## Project layout

```
app.py                 Streamlit UI (chat, both pauses, memory button, history)
main.py                CLI
requirements.txt       pinned dependencies
.env.example           template for the API keys
samples/               two example runs (clear and ambiguous requests)
scout/
  graph.py             StateGraph: nodes, edges, routing, tracing wrapper
  state.py             typed graph state
  nodes.py             node functions, routing functions and prompts
  schemas.py           Pydantic models (intake, plan, batch analysis, brief)
  analysis.py          dedupe, salary, skill and demand maths, confidence and outlook rules
  tools.py             Adzuna @tool with retry and backoff
  llm.py               Gemini factory with timeout, retry and fallback model
  memory.py            session-scoped long-term memory (LangGraph Store)
  render.py            brief to Markdown, saving samples
  config.py            models, thresholds, lookup tables
  logging_setup.py     console and file logging
  network.py           optional IPv4-only workaround (see Troubleshooting)
```

## Reliability and edge cases

| Situation | Behaviour |
| --- | --- |
| More than 200 postings | Split into batches of 50 and analysed in parallel, then merged. Capped at 400 |
| Niche role or small location | Broadens twice (fallback titles and 90 days, then wider location and 180 days), then continues and states the limited evidence in the brief |
| Vague request or vague answer | Asks again, up to 3 rounds, then proceeds with recorded assumptions |
| Hourly, monthly or annual pay mixed | The LLM reads each period, code annualises, unclear periods are excluded |
| No salary data | The brief says there is no usable pay data and the salary band is "Not available" |
| Adzuna 429, 5xx, timeout | Exponential backoff (1, 2, 4, 8 s) and retry |
| Adzuna 401 or 403, missing key | Stops after the first fetch and the brief reports the data source failure |
| Malformed LLM output | Pydantic validation, retry, then the fallback model |
| One analysis batch fails | That batch is skipped and noted, the run continues |
| One employer dominating | At most 8 postings per employer are analysed |

## Troubleshooting

- **Gemini calls hang on some networks.** If your network routes IPv6 badly, enable the IPv4-only workaround by adding `from scout import network` as the first line of [scout/__init__.py](scout/__init__.py).
- **HTTP 429 from Gemini.** The free tier allows about 15 requests per minute. Wait a minute between searches, or set another model in `PRIMARY_MODEL`.
- **Brief says the data source failed.** Check `ADZUNA_APP_ID` and `ADZUNA_APP_KEY`.

## Known limitations

- **Truncated descriptions.** Adzuna's search API returns only about 500 characters per description, so many postings show no skills. Skill shares are measured against postings that list skills and are labelled a lower bound.
- **Counts come from a sample.** Figures describe the postings fetched (up to 400 analysed), not the whole market.
- **Outlook is a proxy.** It uses posting-side signals only, with no data on applicants or time to hire, and its thresholds are not calibrated.
- **Relevance is LLM-judged.** Some off-target postings can slip in and some on-target ones can be dropped. Precision has not been measured.
- **Pay is thin.** Typically around 10% of postings disclose pay, so the band rests on few postings and is skewed toward employers that disclose.
- **Memory can be wrong.** A remembered preference may be reused without being confirmed.
- **Free-tier limits.** Several searches back to back can hit Gemini rate limits. Retries and the fallback absorb them but nothing throttles calls in advance.
- **State is in memory.** Checkpoints and the store are lost on restart.
- **Coverage.** Adzuna coverage varies by country and small location.
