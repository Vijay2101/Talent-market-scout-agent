"""Session-scoped long-term memory on top of the LangGraph Store.

State and checkpoints are per conversation (thread). The Store outlives a thread, so the agent
can remember things across the conversations of one browser session. It is namespaced by a
session id and held in memory: when the server restarts, or a new visitor arrives, it is empty.
"""
from datetime import datetime, timezone

from langgraph.config import get_config, get_store

PROFILE_KEY = "profile"


def _ns(session_id: str, kind: str) -> tuple:
    return ("session", session_id, kind)


def _session_id() -> str | None:
    cfg = get_config().get("configurable", {})
    return cfg.get("session_id") or cfg.get("thread_id")


# ---- used inside graph nodes -------------------------------------------------
def recall_text() -> str:
    """Short text describing what we remember in this session; empty if nothing."""
    store, sid = get_store(), _session_id()
    if store is None or not sid:
        return ""
    return describe(snapshot(store, sid))


def remember_search(state: dict, brief: dict) -> None:
    store, sid = get_store(), _session_id()
    if store is None or not sid:
        return
    plan = state.get("search_plan", {})
    thread = get_config()["configurable"]["thread_id"]
    store.put(
        _ns(sid, "searches"),
        thread,
        {
            "role": state.get("role"),
            "location": state.get("location"),
            "country": plan.get("country"),
            "postings_analysed": brief["run_notes"]["postings_analysed"],
            "outlook": brief["hiring_outlook"]["rating"],
            "at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        },
    )
    previous = store.get(_ns(sid, "preferences"), PROFILE_KEY)
    profile = dict(previous.value) if previous else {}
    for field, value in (
        ("location", state.get("location")),
        ("country", plan.get("country")),
        ("seniority", state.get("seniority")),
        ("remote", state.get("remote")),
        ("currency", state.get("requested_currency")),
    ):
        if value:  # never overwrite what we know with "unknown"
            profile[field] = value
    store.put(_ns(sid, "preferences"), PROFILE_KEY, profile)


# ---- used by the UI ----------------------------------------------------------
def snapshot(store, session_id: str) -> dict:
    prefs = store.get(_ns(session_id, "preferences"), PROFILE_KEY)
    searches = sorted(store.search(_ns(session_id, "searches"), limit=50), key=lambda i: i.value["at"])
    return {"preferences": prefs.value if prefs else {}, "searches": [s.value for s in searches]}


def clear(store, session_id: str) -> None:
    for kind in ("preferences", "searches"):
        for item in store.search(_ns(session_id, kind), limit=100):
            store.delete(_ns(session_id, kind), item.key)


def describe(snap: dict) -> str:
    prefs, searches = snap["preferences"], snap["searches"]
    if not prefs and not searches:
        return ""
    lines = []
    if prefs:
        lines.append("Preferences: " + ", ".join(f"{k}={v}" for k, v in prefs.items()))
    for s in searches[-5:]:
        lines.append(f"Earlier search: {s['role']} in {s['location']} ({s['outlook']}, {s['postings_analysed']} postings)")
    return "\n".join(lines)
