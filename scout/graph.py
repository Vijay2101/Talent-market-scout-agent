"""Graph assembly."""
import functools
import logging
import time

from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphInterrupt
from langgraph.graph import END, START, StateGraph

from scout import nodes
from scout.state import AgentState

log = logging.getLogger("scout.graph")


def _traced(name, fn):
    """Log node start, duration, pauses and failures."""

    @functools.wraps(fn)
    def wrapper(state):
        log.info("-> %s", name)
        start = time.time()
        try:
            update = fn(state)
        except GraphInterrupt:
            log.info("|| %s paused for user input", name)
            raise
        except Exception:
            log.exception("!! %s failed after %.1fs", name, time.time() - start)
            raise
        keys = list(update) if isinstance(update, dict) else []
        log.info("<- %s done in %.1fs, updated %s", name, time.time() - start, keys)
        for note in (update or {}).get("run_notes", []) if isinstance(update, dict) else []:
            log.info("   note: %s", note)
        return update

    return wrapper


def build_graph(checkpointer=None, store=None):
    g = StateGraph(AgentState)
    for name in (
        "intake", "clarify", "plan_search", "approve_plan", "fetch", "broaden",
        "prepare_analysis", "analyse_batch", "aggregate", "write_brief", "remember",
    ):
        g.add_node(name, _traced(name, getattr(nodes, name)))

    g.add_edge(START, "intake")
    # Decision 1: is the request clear?
    g.add_conditional_edges("intake", nodes.route_clarify, {"clarify": "clarify", "plan_search": "plan_search"})
    # clarify loops until clear (bounded by MAX_CLARIFY_ROUNDS inside the node)
    g.add_conditional_edges("clarify", nodes.route_clarify, {"clarify": "clarify", "plan_search": "plan_search"})
    g.add_edge("plan_search", "approve_plan")
    g.add_conditional_edges("approve_plan", nodes.route_approval, {"approve_plan": "approve_plan", "fetch": "fetch"})
    # Decision 2: enough postings, or broaden and fetch again (max 2 retries)?
    g.add_conditional_edges("fetch", nodes.route_enough, {"broaden": "broaden", "prepare_analysis": "prepare_analysis"})
    g.add_edge("broaden", "fetch")
    # Fan out one worker per batch of postings (Send API); empty result skips straight to aggregate
    g.add_conditional_edges("prepare_analysis", nodes.fan_out, ["analyse_batch", "aggregate"])
    g.add_edge("analyse_batch", "aggregate")
    g.add_edge("aggregate", "write_brief")
    g.add_edge("write_brief", "remember")
    g.add_edge("remember", END)

    return g.compile(checkpointer=checkpointer or MemorySaver(), store=store)
