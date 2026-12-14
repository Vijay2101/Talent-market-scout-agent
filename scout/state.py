"""Typed graph state. Every field is documented because each node reads/writes it."""
import operator
from typing import Annotated, Optional, TypedDict


class AgentState(TypedDict, total=False):
    # --- input ---
    raw_request: str  # the user's original text
    auto_approve: bool  # skip the plan-approval pause
    ask_optional: bool  # also ask about missing seniority / remote / currency

    # --- parsed request ---
    role: str
    location: str
    seniority: Optional[str]
    remote: Optional[str]
    currency: Optional[str]

    # --- clarification (pause 1) ---
    needs_clarification: bool  # drives the clarify/skip routing
    questions: list[str]  # questions currently shown to the user
    clarify_message: str  # conversational wording of those questions (chat UI)
    clarify_rounds: int  # how many times we have asked
    qa_log: Annotated[list[dict], operator.add]  # one entry per round: {questions, answers, raw_reply}

    # --- search ---
    search_plan: dict  # SearchPlan as dict (edited by user in pause 2)
    postings: list[dict]  # deduplicated, normalised postings
    fetched_total: int  # unique postings fetched before the analysis cap
    retry_count: int  # broaden attempts used (max 2)
    fetch_error: Optional[str]  # set when Adzuna fails in a way broadening cannot fix (e.g. bad credentials)
    plan_changed: bool  # the user just edited the plan, so show it again for confirmation
    requested_currency: Optional[str]  # currency the user explicitly asked for (kept for memory)

    # --- analysis ---
    batch_results: Annotated[list[dict], operator.add]  # merged from parallel Send workers
    metrics: dict  # computed demand / pay / skills metrics

    # --- output ---
    brief: dict  # MarketBrief as dict
    run_notes: Annotated[list[str], operator.add]  # assumptions, warnings, errors
