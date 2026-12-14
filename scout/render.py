"""Render a MarketBrief dict as Markdown and save runs to disk."""
import json
import re
from pathlib import Path

_BADGE = {"High": "[High]", "Medium": "[Medium]", "Low": "[Low]"}


def save_run(brief: dict, root: str = "samples") -> Path:
    """Write brief.json, brief.md and questions.json to <root>/<role>_<location>/."""
    slug = re.sub(r"[^a-z0-9]+", "_", f"{brief['role']} {brief['location']}".lower()).strip("_")
    out = Path(root) / slug
    out.mkdir(parents=True, exist_ok=True)
    (out / "brief.json").write_text(json.dumps(brief, indent=2))
    (out / "brief.md").write_text(brief_to_markdown(brief))
    (out / "questions.json").write_text(json.dumps(brief["run_notes"]["questions_and_answers"], indent=2))
    return out


def brief_to_markdown(brief: dict) -> str:
    rec, outlook, notes = brief["recommendations"], brief["hiring_outlook"], brief["run_notes"]
    lines = [
        f"# Talent Market Brief: {brief['role']}, {brief['location']}",
        "",
        "## Summary",
        brief["summary"],
        "",
        "## Insights",
    ]
    for i in brief["insights"]:
        lines.append(f"- {_BADGE[i['confidence']]} {i['text']} _(based on {i['posting_count']} postings)_")
    lines += [
        "",
        "## Recommendations",
        f"- **Suggested job title:** {rec['job_title']}",
        f"- **Salary band:** {rec['salary_band']}",
        f"- **Lead the job description with:** {', '.join(rec['top_skills']) or 'n/a'}",
        "",
        "## Hiring outlook",
        f"**{outlook['rating']}**: {outlook['reason']}",
        "",
        "## Run notes",
        f"- Postings fetched: {notes['postings_fetched']}; analysed: {notes['postings_analysed']}; "
        f"broadening retries: {notes['search_retries']}",
    ]
    if notes["questions_and_answers"]:
        lines.append("- Clarifying questions and answers:")
        for rnd in notes["questions_and_answers"]:
            for q, a in zip(rnd["questions"], rnd["answers"]):
                lines.append(f"  - Q: {q}  \n    A: {a}")
    else:
        lines.append("- No clarifying questions were needed.")
    lines.append("- Assumptions and warnings:")
    lines += [f"  - {a}" for a in notes["assumptions"]]
    return "\n".join(lines) + "\n"
