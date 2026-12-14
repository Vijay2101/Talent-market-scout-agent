"""Graph nodes and routers. Each node takes the AgentState and returns a partial update."""
import json
import math
import re
from collections import Counter

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Send, interrupt
from pydantic import ValidationError

from scout import analysis
from scout.memory import recall_text, remember_search

FATAL_FETCH_ERRORS = ("HTTP 401", "HTTP 403", "Missing Adzuna credentials")
from scout.config import (
    BATCH_SIZE,
    COUNTRY_CURRENCY,
    MAX_BROADEN_RETRIES,
    MAX_CLARIFY_ROUNDS,
    MAX_PAGES_PER_QUERY,
    MAX_POSTINGS_ANALYSED,
    MAX_POSTINGS_PER_EMPLOYER,
    MAX_SKILLS_TO_MERGE,
    MAX_TOOL_CALLS_PER_FETCH,
    MIN_RELEVANT_POSTINGS,
    RESULTS_PER_PAGE,
)
from scout.llm import structured, with_tools
from scout.schemas import (
    BatchAnalysis,
    BriefNarrative,
    HiringOutlook,
    Insight,
    MarketBrief,
    ParsedRequest,
    Recommendations,
    RunNotes,
    SearchPlan,
    SkillCanonicalisation,
)
from scout.state import AgentState
from scout.tools import search_jobs

# --------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------
INTAKE_SYSTEM = """You parse hiring requests for a talent-market research agent.
Extract role, location, seniority, remote/on-site preference and currency.
Set is_ambiguous=true ONLY if the search would be meaningless or misleading, e.g.:
- the role is a generic word that spans different occupations ("Engineer", "Manager", "Analyst" with no domain);
- the location is missing, or can mean very different scopes ("Texas" could be the whole state or one city; "Springfield" exists in many states).
A reasonably specific request such as "Data Analyst, Bangalore" is NOT ambiguous.
When ambiguous, put 1-3 short, targeted questions in `questions` (never more than 3) and write `message`: a short,
warm, natural reply (2-4 sentences) that acknowledges what the user said and weaves those questions in.
Otherwise return no questions and an empty message."""

REFINE_SYSTEM = """You update a parsed hiring request using the user's reply to clarifying questions.
Merge the reply into role/location/seniority/remote/currency.
Rules:
- A state, region or country is a VALID location. Do not insist on a city. "Whole state", "anywhere" or "any" is a final answer.
- If the user asks YOU something instead of answering (e.g. "suggest some regions", "what do you recommend?"), do NOT
  treat it as vague. Set is_ambiguous=true, answer them helpfully in `message` (e.g. name 3-4 well-known cities or
  regions for that area, and mention they can pick one or say "whole state"), and put the one question to re-ask in `questions`.
- Otherwise, if the request is now searchable (even broadly), set is_ambiguous=false and leave questions empty.
- If it is still unsearchable, ask 1-2 more specific questions and write `message` as a short, friendly, natural reply.
- Never re-ask optional details (seniority, remote/on-site, tech stack); if skipped, leave them null.
- answers_to_questions: for EACH question in "Questions just asked", in order, the user's answer in a few words,
  or "not answered"."""

OPTIONAL_ASK = """

EXTRA RULE: the user is chatting with you, so act like a helpful market analyst, not a form.
If something is missing that would materially change which postings we search, ask about it. Pick the 1-3 most
useful questions FOR THIS SPECIFIC ROLE, most important first. Examples: for a software/IT role, the tech stack or
specialisation (e.g. Python, Java or Node.js for a backend role); the location if missing; seniority if it matters;
remote/on-site only when relevant. Never ask for something the user already said. Do not ask about currency (it
follows the country) unless the location is missing. Do not add 'you can skip' boilerplate.
If you ask anything, set is_ambiguous=true and write `message` as a warm, natural 2-4 sentence reply that weaves the
questions in. If nothing important is missing, set is_ambiguous=false."""

PLAN_SYSTEM = """You design a job-postings search plan for the Adzuna API.
- title_variants: 2-4 realistic job-title variants for the role (include the exact role).
- fallback_titles: 2-3 broader or adjacent titles, used only if results are thin.
- location: EXACTLY the place the user chose, as a name Adzuna understands (no country suffix). Never narrow it to a
  city the user did not pick: if they said Texas, location is "Texas", not "Austin".
- broader_location: a wider region than `location`, used only when broadening. If `location` is already a state or
  larger, set broader_location equal to `location`.
- country: Adzuna two-letter country code for the location.
- max_days_old: 30. target_postings: 100."""

PLAN_EDIT_SYSTEM = """You modify a job-search plan according to the user's request.
Return the full updated plan. Change ONLY what the user asked for and keep every other field exactly as is.
If the user rejects the current location without naming a new one, use the plan's broader_location.
If they mention posting age in months, convert to days (1 month = 30 days)."""

_APPROVAL = re.compile(r"^(ok|okay|yes|y|yep|approve|approved|go|go ahead|proceed|looks good|lgtm|sure|fine|continue|run it)\W*$", re.I)

FETCH_SYSTEM = """You are a job-search executor. Given a search plan, call the search_jobs tool once per
title variant (at most 6 calls), using the plan's location, country and max_days_old. Do not answer in prose."""

BATCH_SYSTEM = """You label job postings for a labour-market analysis.
For each posting return its id, whether it is genuinely the requested role (same occupation; seniority
differences are fine), and the concrete skills, tools, technologies or certifications it explicitly requires.
Use short canonical names ("PostgreSQL", "Power BI"). Exclude soft skills and generic traits.
Only use information in the text. Return every id you were given.

Pay: some postings include `salary_min` / `salary_max` (raw numbers, currency given in the request). For those, set
`pay_period` to the period the numbers are expressed in: hourly, daily, weekly, monthly or annual. Decide from cues in
the text ("per hour", "LPA", "/month", "p.a.") and from plausibility for that currency and country (a figure of
90,000 INR is a monthly pay, 1,200,000 INR is annual). If there is no salary, or you are not confident, use "unknown"
rather than guessing."""

SKILL_MERGE_SYSTEM = """You normalise skill names extracted from job postings.
You get a JSON list of raw skill strings. Return a mapping for EVERY input string (copy `raw` exactly) to a canonical name.
Give the same canonical name to spelling variants, abbreviations, casing differences and synonyms of the SAME skill
(Postgres / PostgreSQL / psql -> PostgreSQL; ML / Machine Learning -> Machine Learning; Power BI / PowerBI -> Power BI).
Do NOT merge different skills (Java vs JavaScript, SQL vs MySQL vs SQL Server, React vs React Native).
Do NOT invent skills or drop any input. Prefer the most widely used official name."""

NARRATIVE_SYSTEM = """You write the narrative parts of a talent market brief for a customer success manager.
Use ONLY the numbers in the supplied metrics; never invent figures. Be specific and concise.
- summary: 2-3 sentences about the market for this role and location. The counts come from a sample of fetched
  postings, not the whole market: say "in a sample of N postings" and never call them the total number of open jobs.
- job_title: pick the best-fit suggested title from the observed top_titles (or the role itself).
- outlook_reason: ONE line explaining the given hiring outlook rating using the supplied factors."""


# --------------------------------------------------------------------------
# Intake and clarification (pause 1)
# --------------------------------------------------------------------------
def _parsed_update(parsed: ParsedRequest) -> dict:
    questions = [q for q in parsed.questions if q.strip()][:3]
    return {
        "role": parsed.role,
        "location": parsed.location,
        "seniority": parsed.seniority,
        "remote": parsed.remote,
        "currency": parsed.currency,
        "needs_clarification": parsed.is_ambiguous and bool(questions),
        "questions": questions,
        "clarify_message": parsed.message.strip(),
    }


MEMORY_RULE = """

SESSION MEMORY (from this user's earlier searches in this session):
{memory}
Use it only to help. If the request omits something that memory covers (e.g. location or seniority), do not silently
assume it: ask in `message` whether to reuse it ("same as before, X?"). Never override anything the user stated now.
An earlier search does not make a new vague request clear."""


def intake(state: AgentState) -> dict:
    system = INTAKE_SYSTEM + (OPTIONAL_ASK if state.get("ask_optional") else "")
    memory = recall_text()
    if memory:
        system += MEMORY_RULE.format(memory=memory)
    parsed = structured(ParsedRequest).invoke(
        [SystemMessage(system), HumanMessage(state["raw_request"])]
    )
    return {**_parsed_update(parsed), "clarify_rounds": 0, "retry_count": 0, "postings": []}


def route_clarify(state: AgentState) -> str:
    return "clarify" if state.get("needs_clarification") else "plan_search"


def _format_round(x: dict) -> str:
    return "\n".join(f"Q: {q}\nA: {a}" for q, a in zip(x["questions"], x["answers"]))


def clarify(state: AgentState) -> dict:
    questions = state["questions"]
    # Pause. On resume, interrupt() returns the value passed to Command(resume=...).
    # Nothing with side effects may run before this line: LangGraph re-runs the node on resume.
    answers = interrupt(
        {"type": "clarify", "questions": questions, "message": state.get("clarify_message", "")}
    )
    if isinstance(answers, str):
        reply = answers
    else:  # tolerate a list of per-question answers
        reply = "; ".join(str(a) for a in answers)

    numbered = "\n".join(f"{i}. {q}" for i, q in enumerate(questions, 1))
    earlier = "\n".join(_format_round(x) for x in state.get("qa_log", []))
    parsed = structured(ParsedRequest).invoke(
        [
            SystemMessage(REFINE_SYSTEM),
            HumanMessage(
                f"Original request: {state['raw_request']}\n\n"
                f"Earlier rounds:\n{earlier or 'none'}\n\n"
                f"Questions just asked:\n{numbered}\n\nUser's reply: {reply}"
            ),
        ]
    )
    given = [str(a) for a in parsed.answers_to_questions][: len(questions)]
    given += ["not answered"] * (len(questions) - len(given))
    qa = [{"questions": questions, "answers": given, "raw_reply": reply}]

    update = _parsed_update(parsed)
    rounds = state.get("clarify_rounds", 0) + 1
    notes = []
    if update["needs_clarification"] and rounds >= MAX_CLARIFY_ROUNDS:
        update["needs_clarification"] = False
        notes.append(
            f"Request still vague after {rounds} clarification rounds; proceeding with "
            f"assumed role '{update['role']}' in '{update['location']}'."
        )
    return {**update, "qa_log": qa, "clarify_rounds": rounds, "run_notes": notes}


# --------------------------------------------------------------------------
# Planning and plan approval (pause 2)
# --------------------------------------------------------------------------
def plan_search(state: AgentState) -> dict:
    qa = "\n".join(_format_round(x) for x in state.get("qa_log", []))
    context = (
        f"Role: {state['role']}\nLocation: {state['location']}\n"
        f"Seniority: {state.get('seniority')}\nRemote: {state.get('remote')}\n"
        f"Clarifications:\n{qa or 'none'}"
    )
    plan = structured(SearchPlan).invoke([SystemMessage(PLAN_SYSTEM), HumanMessage(context)])
    notes = []
    local_currency = COUNTRY_CURRENCY.get(plan.country, "USD")
    requested = (state.get("currency") or "").upper()
    if requested and requested != local_currency:
        notes.append(
            f"Requested currency {requested} is not supported (no FX conversion); "
            f"pay is reported in {local_currency}."
        )
    return {
        "search_plan": plan.model_dump(),
        "currency": local_currency,
        "requested_currency": requested or None,
        "run_notes": notes,
    }


def _currency_update(plan: SearchPlan) -> dict:
    """If the user asked for a currency while editing the plan, record it (no FX conversion is done)."""
    if not plan.currency:
        return {}
    asked = plan.currency.upper()
    local = COUNTRY_CURRENCY.get(plan.country, "USD")
    update = {"requested_currency": asked, "currency": local}
    if asked != local:
        update["run_notes"] = [
            f"Requested currency {asked} is not supported (no FX conversion); pay is reported in {local}."
        ]
    return update


def route_approval(state: AgentState) -> str:
    return "approve_plan" if state.get("plan_changed") else "fetch"


def approve_plan(state: AgentState) -> dict:
    if state.get("auto_approve"):
        return {"plan_changed": False}
    plan = state["search_plan"]
    decision = interrupt({"type": "approve_plan", "plan": plan, "revised": bool(state.get("plan_changed"))})
    if isinstance(decision, str):
        text = decision.strip()
        if not text or _APPROVAL.match(text):
            return {"plan_changed": False}
        # free-text change request, e.g. "last 60 days and add ML Engineer"
        try:
            edited = structured(SearchPlan).invoke(
                [SystemMessage(PLAN_EDIT_SYSTEM), HumanMessage(f"Current plan: {json.dumps(plan)}\n\nUser request: {text}")]
            )
        except Exception as exc:
            return {"plan_changed": False, "run_notes": [f"Could not apply plan edit ({type(exc).__name__}); using original plan."]}
        update = _currency_update(edited)
        notes = [f"User changed the search plan: '{text}'."] + update.pop("run_notes", [])
        return {"search_plan": edited.model_dump(), "plan_changed": True, **update, "run_notes": notes}
    if isinstance(decision, dict) and decision:
        try:
            edited = SearchPlan(**{**plan, **decision})
        except ValidationError as exc:
            return {"plan_changed": False, "run_notes": [f"Plan edit rejected (invalid): {exc.errors()[0]['msg']}; using original plan."]}
        return {"search_plan": edited.model_dump(), "plan_changed": False, "run_notes": ["User edited the search plan before fetching."]}
    return {"plan_changed": False}


# --------------------------------------------------------------------------
# Fetch, routing, broaden
# --------------------------------------------------------------------------
def fetch(state: AgentState) -> dict:
    plan = state["search_plan"]
    ai = with_tools([search_jobs]).invoke(
        [SystemMessage(FETCH_SYSTEM), HumanMessage(json.dumps(plan))]
    )
    calls = list(ai.tool_calls)
    if not calls:  # model answered without calling the tool: fall back to the plan
        calls = [{"args": {"what": t}} for t in plan["title_variants"]]
    # Safety net: the model sometimes queries only one title; cover every planned variant.
    queried = {str(c["args"].get("what", "")).lower() for c in calls}
    calls += [{"args": {"what": t}} for t in plan["title_variants"] if t.lower() not in queried]
    calls = calls[:MAX_TOOL_CALLS_PER_FETCH]

    quota = math.ceil(plan["target_postings"] / len(calls))
    pages = min(MAX_PAGES_PER_QUERY, max(1, math.ceil(quota / RESULTS_PER_PAGE)))
    fetched, errors = [], []
    for call in calls:
        what = call["args"].get("what") or plan["title_variants"][0]
        for page in range(1, pages + 1):
            # location, country and recency always come from the (approved) plan
            result = search_jobs.invoke(
                {
                    "what": what,
                    "where": plan["location"],
                    "country": plan["country"],
                    "max_days_old": plan["max_days_old"],
                    "page": page,
                    "results_per_page": RESULTS_PER_PAGE,
                }
            )
            if not result["ok"]:
                errors.append(f"'{what}' page {page}: {result['error']}")
                break
            fetched.extend(result["postings"])
            if len(result["postings"]) < RESULTS_PER_PAGE:
                break

    merged = analysis.dedupe(state.get("postings", []), fetched)
    notes = [
        f"Fetch attempt {state.get('retry_count', 0) + 1}: {len(calls)} queries, "
        f"{len(fetched)} postings returned, {len(merged) - len(state.get('postings', []))} new after dedupe."
    ]
    notes += [f"API error, query skipped: {e}" for e in errors]
    update = {"postings": merged, "run_notes": notes}
    # Bad credentials or a missing key cannot be fixed by searching wider: stop and say why.
    fatal = next((e for e in errors if any(code in e for code in FATAL_FETCH_ERRORS)), None)
    if fatal and not merged:
        update["fetch_error"] = fatal.split(": ", 1)[-1]
    return update


def route_enough(state: AgentState) -> str:
    if state.get("fetch_error"):
        return "prepare_analysis"
    relevant = analysis.count_relevant(state["postings"], state["search_plan"]["title_variants"])
    if relevant < MIN_RELEVANT_POSTINGS and state.get("retry_count", 0) < MAX_BROADEN_RETRIES:
        return "broaden"
    return "prepare_analysis"


def broaden(state: AgentState) -> dict:
    plan = dict(state["search_plan"])
    step = state.get("retry_count", 0) + 1
    if step == 1:
        plan["title_variants"] = list(dict.fromkeys(plan["title_variants"] + plan["fallback_titles"]))
        plan["max_days_old"] = min(plan["max_days_old"] * 3, 90)
        note = "Too few postings: added broader titles and extended the date range to 90 days."
    else:
        plan["location"] = plan["broader_location"]
        plan["max_days_old"] = 180
        note = f"Still too few postings: widened location to '{plan['broader_location']}' and date range to 180 days."
    return {"search_plan": plan, "retry_count": step, "run_notes": [note]}


# --------------------------------------------------------------------------
# Analysis (parallel batches via Send)
# --------------------------------------------------------------------------
def prepare_analysis(state: AgentState) -> dict:
    postings = state["postings"]
    variants = state["search_plan"]["title_variants"]
    relevant = analysis.count_relevant(postings, variants)
    notes = [f"{len(postings)} unique postings fetched; {relevant} title-matched."]
    if relevant < MIN_RELEVANT_POSTINGS:
        notes.append(
            f"Evidence is limited: only {relevant} title-matched postings after "
            f"{state.get('retry_count', 0)} broadening retries."
        )
    postings, dropped = analysis.cap_per_employer(postings, MAX_POSTINGS_PER_EMPLOYER)
    if dropped:
        top = ", ".join(f"{c} ({n})" for c, n in sorted(dropped.items(), key=lambda kv: -kv[1])[:3])
        notes.append(
            f"Capped at {MAX_POSTINGS_PER_EMPLOYER} postings per employer so one recruiter cannot dominate; "
            f"dropped {sum(dropped.values())} extra postings, mostly from {top}."
        )
    if len(postings) > MAX_POSTINGS_ANALYSED:
        # title-matched postings first, so the cap drops the least relevant ones
        postings = sorted(postings, key=lambda p: not analysis.is_title_relevant(p["title"], variants))
        postings = postings[:MAX_POSTINGS_ANALYSED]
        notes.append(f"Capped analysis at {MAX_POSTINGS_ANALYSED} postings (cost guard).")
    return {"postings": postings, "fetched_total": len(state["postings"]), "run_notes": notes}


def fan_out(state: AgentState):
    postings = state["postings"]
    if not postings:
        return "aggregate"
    return [
        Send("analyse_batch", {"batch": postings[i : i + BATCH_SIZE], "role": state["role"], "currency": state["currency"]})
        for i in range(0, len(postings), BATCH_SIZE)
    ]


def analyse_batch(payload: dict) -> dict:
    batch = payload["batch"]
    items = []
    for p in batch:
        item = {"id": p["id"], "title": p["title"], "company": p["company"], "description": p["description"]}
        if analysis.has_salary(p):  # predicted salaries are never used, so they are not sent
            item["salary_min"], item["salary_max"] = p.get("salary_min"), p.get("salary_max")
        items.append(item)
    try:
        result = structured(BatchAnalysis).invoke(
            [
                SystemMessage(BATCH_SYSTEM),
                HumanMessage(
                    f"Requested role: {payload['role']}\nSalary currency: {payload['currency']}\n\n{json.dumps(items)}"
                ),
            ]
        )
    except Exception as exc:  # one bad batch must not kill the run
        return {"run_notes": [f"Analysis failed for a batch of {len(batch)} postings, skipped: {type(exc).__name__}"]}
    valid_ids = {p["id"] for p in batch}
    return {"batch_results": [i.model_dump() for i in result.items if i.id in valid_ids]}


def canonicalise_skills(batch_results: list[dict]) -> tuple[dict[str, str], list[str]]:
    """Ask the LLM to group spelling variants/synonyms of the same skill under one canonical name.

    Returns ({casefolded raw skill: canonical}, run notes). Counting stays in code; the LLM only
    decides which strings are the same skill. On failure we fall back to the small alias list.
    """
    raw = Counter(s.strip() for r in batch_results for s in set(r["skills"]) if s.strip())
    if not raw:
        return {}, []
    names = [s for s, _ in raw.most_common(MAX_SKILLS_TO_MERGE)]
    try:
        result = structured(SkillCanonicalisation).invoke(
            [SystemMessage(SKILL_MERGE_SYSTEM), HumanMessage(json.dumps(names))]
        )
    except Exception as exc:
        return {}, [f"Skill merging by LLM failed ({type(exc).__name__}); used the built-in alias list instead."]
    mapping = {analysis.skill_key(m.raw): m.canonical.strip() for m in result.mappings if m.canonical.strip()}
    return mapping, [f"Merged {len(names)} distinct skill strings into {len(set(mapping.values()))} canonical skills."]


def remember(state: AgentState) -> dict:
    """Save this search and the user's stated preferences to the session store."""
    remember_search(state, state["brief"])
    return {}


def aggregate(state: AgentState) -> dict:
    batch_results = state.get("batch_results", [])
    skill_map, notes = canonicalise_skills(batch_results)
    metrics = analysis.compute_metrics(state["postings"], batch_results, state["currency"], skill_map)
    unlabelled = len(state["postings"]) - metrics["n_labelled"]
    if unlabelled > 0:
        notes.append(f"{unlabelled} postings could not be analysed and were excluded.")
    return {"metrics": metrics, "run_notes": notes}


# --------------------------------------------------------------------------
# Brief
# --------------------------------------------------------------------------
def _build_insights(m: dict) -> list[Insight]:
    n, cur = m["n_relevant"], m["currency"]
    employers = ", ".join(f"{name} ({c})" for name, c in m["top_employers"][:3]) or "n/a"
    age = f"median posting age {m['median_age_days']} days" if m["median_age_days"] is not None else "posting age unknown"
    insights = [
        Insight(
            text=(
                f"{n} relevant postings in a sample of {m['n_labelled']} fetched, from "
                f"{m['distinct_employers']} employers; {age}. Top hirers: {employers}."
            ),
            confidence=analysis.confidence(n),
            posting_count=n,
        )
    ]
    pay = m["pay"]
    if pay.get("n"):
        insights.append(
            Insight(
                text=(
                    f"Median annual pay is {cur} {pay['median']:,} (middle 50%: {pay['p25']:,}-{pay['p75']:,}). "
                    f"Only {pay['disclosure_pct']}% of postings disclose pay."
                    + (f" {pay['unit_unknown_n']} more were excluded because the pay period was unclear." if pay.get("unit_unknown_n") else "")
                ),
                confidence=analysis.confidence(pay["n"], coverage_pct=pay["disclosure_pct"]),
                posting_count=pay["n"],
            )
        )
    else:
        insights.append(
            Insight(text="No usable pay data: no postings disclose a salary with a clear pay period.", confidence="Low", posting_count=0)
        )
    for s in m["top_skills"][:3]:
        insights.append(
            Insight(
                text=(
                    f"{s['skill']} is requested in {s['postings']} of the {m['n_with_skills']} postings that list "
                    f"skills ({s['share_pct']}%). Descriptions are truncated, so this is a lower bound."
                ),
                confidence=analysis.confidence(s["postings"]),
                posting_count=s["postings"],
            )
        )
    return insights


def write_brief(state: AgentState) -> dict:
    m = state["metrics"]
    role, location = state["role"], state["location"]
    assumptions = list(state.get("run_notes", [])) + [
        "Salaries Adzuna marks as predicted are treated as undisclosed; the pay period (hourly, monthly, "
        "annual...) is read by the LLM from each posting and converted to annual in code. Postings whose "
        "period is unclear are left out of the pay figures.",
        "Hiring outlook is a rule-based proxy from posting volume, employer count, recency and skills load.",
    ]
    notes = RunNotes(
        questions_and_answers=state.get("qa_log", []),
        postings_fetched=state.get("fetched_total", len(state.get("postings", []))),
        postings_analysed=m.get("n_labelled", 0),
        search_retries=state.get("retry_count", 0),
        assumptions=assumptions,
    )

    if not m.get("n_relevant"):
        if state.get("fetch_error"):
            reason = state["fetch_error"]
            summary = (
                f"The job data source (Adzuna) failed ({reason}), so no postings could be retrieved for {role} in "
                f"{location}. No market conclusions can be drawn. Check the Adzuna credentials and try again."
            )
            insight, outlook_reason = f"Data retrieval failed: {reason}.", "No data could be retrieved, so no rating is possible."
        else:
            summary = f"No relevant postings were found for {role} in {location}, so no market conclusions can be drawn."
            insight, outlook_reason = "No relevant postings available for analysis.", "No evidence either way; default rating."
        brief = MarketBrief(
            role=role,
            location=location,
            summary=summary,
            insights=[Insight(text=insight, confidence="Low", posting_count=0)],
            recommendations=Recommendations(job_title=role, salary_band="Not available", top_skills=[]),
            hiring_outlook=HiringOutlook(rating="Competitive", reason=outlook_reason),
            run_notes=notes,
        )
        return {"brief": brief.model_dump()}

    rating, factors = analysis.hiring_outlook(m)
    narrative = structured(BriefNarrative).invoke(
        [
            SystemMessage(NARRATIVE_SYSTEM),
            HumanMessage(
                json.dumps(
                    {"role": role, "location": location, "metrics": m, "outlook_rating": rating, "factors": factors}
                )
            ),
        ]
    )
    pay = m["pay"]
    band = (
        f"{m['currency']} {pay['p25']:,}-{pay['p75']:,} per year (median {pay['median']:,})"
        if pay.get("n")
        else "Insufficient pay disclosure to recommend a band"
    )
    brief = MarketBrief(
        role=role,
        location=location,
        summary=narrative.summary,
        insights=_build_insights(m),
        recommendations=Recommendations(
            job_title=narrative.job_title,
            salary_band=band,
            top_skills=[s["skill"] for s in m["top_skills"][:6]],
        ),
        hiring_outlook=HiringOutlook(rating=rating, reason=narrative.outlook_reason),
        run_notes=notes,
    )
    return {"brief": brief.model_dump()}
