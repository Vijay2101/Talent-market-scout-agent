"""Command-line interface: python main.py "Data Analyst, Bangalore" """
import argparse
import json
import uuid

from langgraph.types import Command

from scout.graph import build_graph
from scout.render import brief_to_markdown, save_run


def _ask_user(payload: dict):
    """Show an interrupt payload and return the value to resume with."""
    if payload["type"] == "clarify":
        print("\n" + (payload.get("message") or "I need a few clarifications:\n" + "\n".join(f"- {q}" for q in payload["questions"])))
        return input("> ").strip() or "no preference"  # one free-text reply; never resume with an empty value
    if payload["type"] == "approve_plan":
        plan = payload["plan"]
        print("\nProposed search plan:\n" + json.dumps(plan, indent=2))
        raw = input("Press Enter to approve, or describe what to change (e.g. 'last 60 days'):\n> ").strip()
        return raw or "ok"  # LangGraph ignores empty resume values, so send an explicit approval
    raise ValueError(f"Unknown interrupt type: {payload['type']}")


def run(request: str, auto_approve: bool, ask_optional: bool, save: bool) -> dict:
    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    result = graph.invoke(
        {"raw_request": request, "auto_approve": auto_approve, "ask_optional": ask_optional}, config
    )
    while result.get("__interrupt__"):
        answer = _ask_user(result["__interrupt__"][0].value)
        result = graph.invoke(Command(resume=answer), config)  # same thread_id => resumes

    brief = result["brief"]
    print("\n" + brief_to_markdown(brief))
    if save and brief["run_notes"]["postings_analysed"]:  # never overwrite samples with failed or empty runs
        print(f"Saved to {save_run(brief)}/")
    return brief


def main():
    parser = argparse.ArgumentParser(description="Talent Market Scout agent")
    parser.add_argument("request", help='e.g. "Data Analyst, Bangalore"')
    parser.add_argument("--auto-approve", action="store_true", help="skip the plan-approval pause")
    parser.add_argument("--ask-details", action="store_true", help="also ask about missing seniority/remote/currency")
    parser.add_argument("--no-save", action="store_true", help="do not write the run to samples/")
    args = parser.parse_args()
    run(args.request, args.auto_approve, args.ask_details, not args.no_save)


if __name__ == "__main__":
    main()
