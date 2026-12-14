"""Streamlit chat UI: streamlit run app.py"""
import json
import uuid

import streamlit as st
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from scout import memory
from scout.graph import build_graph
from scout.render import brief_to_markdown

st.set_page_config(page_title="Talent Market Scout")
st.title("Talent Market Scout")

GREETING = (
    "Hi! Tell me the role you are hiring for and where, for example "
    "*Data Analyst, Bangalore*. I will ask if I need anything else."
)


@st.cache_resource
def get_store():
    # Server-wide, in memory; each browser session reads and writes only its own namespace.
    return InMemoryStore()


@st.cache_resource
def get_graph():
    # One MemorySaver for the whole server so paused runs survive Streamlit reruns.
    return build_graph(MemorySaver(), get_store())


graph = get_graph()
store = get_store()
ss = st.session_state
if "session_id" not in ss:
    ss.session_id = str(uuid.uuid4())


def reset():
    """Start a fresh chat; archive the current one if the user said anything."""
    if "messages" in ss and any(m["role"] == "user" for m in ss.messages):
        ss.history.append({"messages": ss.messages, "brief": ss.brief})
    ss.thread_id = None
    ss.interrupt = None
    ss.brief = None
    ss.messages = [{"role": "assistant", "content": GREETING}]


# st.session_state lives only for this browser session, so history disappears when the
# app restarts or the session expires, and a new visitor starts with an empty list.
if "history" not in ss:
    ss.history = []
if "messages" not in ss:
    reset()


def chat_title(messages: list) -> str:
    first = next((m["content"] for m in messages if m["role"] == "user"), "New conversation")
    return first if len(first) <= 40 else first[:37] + "..."


with st.sidebar:
    st.button("New conversation", on_click=reset, use_container_width=True)
    # A popover opens in the browser without rerunning the script, so viewing memory can never
    # interrupt a run that is in progress.
    with st.popover("Session memory", use_container_width=True):
        snap = memory.snapshot(store, ss.session_id)
        if not snap["preferences"] and not snap["searches"]:
            st.info("Nothing remembered yet. Memory is saved after a search completes.")
        else:
            st.markdown("**Preferences**")
            st.json(snap["preferences"] or {})
            st.markdown("**Searches this session**")
            st.json(snap["searches"])
            if st.button("Clear memory", use_container_width=True):
                memory.clear(store, ss.session_id)
                st.rerun()
    st.subheader("Conversations")
    if any(m["role"] == "user" for m in ss.messages):
        with st.expander(f"Current: {chat_title(ss.messages)}", expanded=True):
            for m in ss.messages:
                st.markdown(f"**{'You' if m['role'] == 'user' else 'Agent'}:** {m['content']}")
    for i, past in enumerate(reversed(ss.history), 1):
        with st.expander(chat_title(past["messages"])):
            for m in past["messages"]:
                st.markdown(f"**{'You' if m['role'] == 'user' else 'Agent'}:** {m['content']}")
    if not ss.history and not any(m["role"] == "user" for m in ss.messages):
        st.caption("Your conversations in this session will appear here.")


def format_plan(plan: dict, revised: bool = False) -> str:
    titles = "\n".join(f"  - {t}" for t in plan["title_variants"])
    currency = f"- **Pay currency:** {plan['currency'].upper()}\n" if plan.get("currency") else ""
    return (
        ("Updated the plan. Here is the revised version:" if revised else "Here is the search plan:") + "\n\n"
        f"- **Job titles:**\n{titles}\n"
        f"- **Location:** {plan['location']} ({plan['country'].upper()})\n"
        f"- **Posted within:** last {plan['max_days_old']} days\n"
        f"- **Target:** about {plan['target_postings']} postings\n"
        f"{currency}\n"
        "Happy with that? Say **ok**, or tell me what to tweak (for example *last 60 days* or *add ML Engineer*)."
    )


def advance(payload):
    """Run or resume the graph on this session's thread; append the assistant's reply."""
    config = {"configurable": {"thread_id": ss.thread_id, "session_id": ss.session_id}}
    try:
        result = graph.invoke(payload, config)
    except Exception as exc:
        ss.messages.append({"role": "assistant", "content": f"Sorry, the run failed: `{type(exc).__name__}: {exc}`"})
        return
    pending = result.get("__interrupt__")
    if not pending:
        ss.interrupt, ss.brief = None, result["brief"]
        text = brief_to_markdown(ss.brief)
        ss.messages.append({"role": "assistant", "content": text})
        return
    ss.interrupt, ss.brief = pending[0].value, None
    if ss.interrupt["type"] == "clarify":
        questions = "\n".join(f"{i}. {q}" for i, q in enumerate(ss.interrupt["questions"], 1))
        text = ss.interrupt.get("message") or f"Before I search, a quick check:\n\n{questions}"
    else:
        text = format_plan(ss.interrupt["plan"], ss.interrupt.get("revised", False))
    ss.messages.append({"role": "assistant", "content": text})


for m in ss.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if ss.brief:
    st.download_button("Download JSON", json.dumps(ss.brief, indent=2), "brief.json", "application/json")
    st.download_button("Download Markdown", brief_to_markdown(ss.brief), "brief.md", "text/markdown")

if prompt := st.chat_input("Describe the role and location, or reply to the agent"):
    ss.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"), st.spinner("Working..."):
        if ss.interrupt:
            advance(Command(resume=prompt))
        else:  # no pending question: start a new run
            ss.thread_id, ss.brief = str(uuid.uuid4()), None
            advance({"raw_request": prompt, "auto_approve": False, "ask_optional": False})
    st.rerun()
