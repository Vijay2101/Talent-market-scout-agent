"""Deterministic computations: dedupe, relevance, salary normalisation, metrics, rubrics.

The LLM never does arithmetic; every number in the brief comes from this module.
"""
import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from typing import Optional

from scout.config import CONFIDENCE_HIGH, CONFIDENCE_MEDIUM

HOURS_PER_YEAR = 2080
PERIODS_PER_YEAR = {"hourly": HOURS_PER_YEAR, "daily": 260, "weekly": 52, "monthly": 12, "annual": 1}

# Fallback only: the LLM builds the real mapping per run (see nodes.canonicalise_skills).
# Spelling variants merged into one canonical skill name (lower-case keys).
SKILL_ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "psql": "PostgreSQL",
    "mysql": "MySQL", "ms sql": "SQL Server", "mssql": "SQL Server", "sql server": "SQL Server",
    "powerbi": "Power BI", "power bi": "Power BI", "microsoft power bi": "Power BI",
    "ms excel": "Excel", "microsoft excel": "Excel", "excel": "Excel", "advanced excel": "Excel",
    "js": "JavaScript", "javascript": "JavaScript", "node": "Node.js", "nodejs": "Node.js",
    "node.js": "Node.js", "reactjs": "React", "react.js": "React", "react": "React",
    "ts": "TypeScript", "typescript": "TypeScript", "py": "Python", "python3": "Python",
    "python": "Python", "sql": "SQL", "tableau": "Tableau", "aws": "AWS",
    "amazon web services": "AWS", "gcp": "GCP", "google cloud": "GCP",
    "google cloud platform": "GCP", "azure": "Azure", "microsoft azure": "Azure",
    "ml": "Machine Learning", "machine learning": "Machine Learning",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes", "docker": "Docker",
    "scikit-learn": "scikit-learn", "sklearn": "scikit-learn", "pyspark": "PySpark",
    "spark": "Spark", "apache spark": "Spark", "looker": "Looker", "dbt": "dbt",
    "r": "R", "r programming": "R", "git": "Git", "github": "Git",
}


def skill_key(skill: str) -> str:
    return re.sub(r"\s+", " ", skill.strip().lower())


def normalise_skill(skill: str, skill_map: Optional[dict[str, str]] = None) -> str:
    """Canonical name: LLM-produced map first, then the small alias list, else the skill itself."""
    key = skill_key(skill)
    if skill_map and key in skill_map:
        return skill_map[key]
    return SKILL_ALIASES.get(key, skill.strip())


# ---- postings ----------------------------------------------------------------
def dedupe(existing: list[dict], new: list[dict]) -> list[dict]:
    """Merge `new` into `existing`, dropping repeats by id and by (title, company, location)."""
    seen_ids = {p["id"] for p in existing if p.get("id")}
    seen_keys = {_key(p) for p in existing}
    merged = list(existing)
    for p in new:
        if (p.get("id") and p["id"] in seen_ids) or _key(p) in seen_keys:
            continue
        seen_ids.add(p.get("id"))
        seen_keys.add(_key(p))
        merged.append(p)
    return merged


def _key(p: dict) -> tuple:
    return tuple(re.sub(r"\W+", " ", (p.get(f) or "").lower()).strip() for f in ("title", "company", "location"))


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9+#.]+", text.lower()) if len(t) > 1}


def is_title_relevant(title: str, variants: list[str]) -> bool:
    """Cheap relevance check: >= half of a variant's tokens appear in the title."""
    title_tokens = _tokens(title)
    for v in variants:
        vt = _tokens(v)
        if vt and len(vt & title_tokens) / len(vt) >= 0.5:
            return True
    return False


def count_relevant(postings: list[dict], variants: list[str]) -> int:
    return sum(is_title_relevant(p["title"], variants) for p in postings)


# ---- salary ------------------------------------------------------------------
def annualise(value: Optional[float], period: Optional[str]) -> Optional[float]:
    """Convert a salary figure to annual using the pay period the LLM read from the posting.

    An unknown or missing period returns None: we drop the figure instead of guessing its unit.
    """
    if not value or value <= 0:
        return None
    factor = PERIODS_PER_YEAR.get(period or "")
    return float(value) * factor if factor else None


def has_salary(p: dict) -> bool:
    """True if the posting carries a real (not Adzuna-predicted) salary figure."""
    return not p.get("salary_is_predicted") and bool(p.get("salary_min") or p.get("salary_max"))


def posting_salary(p: dict, period: Optional[str]) -> Optional[float]:
    """Annual midpoint for a posting; None if pay is missing, predicted, or its period is unknown."""
    if not has_salary(p):
        return None
    vals = [v for v in (p.get("salary_min"), p.get("salary_max")) if v]
    return annualise(sum(vals) / len(vals), period)


def _quantile(sorted_vals: list[float], q: float) -> float:
    return statistics.quantiles(sorted_vals, n=100, method="inclusive")[int(q * 100) - 1] if len(sorted_vals) > 1 else sorted_vals[0]


def salary_stats(salaries: list[float]) -> dict:
    """Median and middle 50% (P25-P75) after removing IQR outliers."""
    vals = sorted(salaries)
    excluded = 0
    if len(vals) >= 8:
        q1, q3 = _quantile(vals, 0.25), _quantile(vals, 0.75)
        iqr = q3 - q1
        kept = [v for v in vals if q1 - 1.5 * iqr <= v <= q3 + 1.5 * iqr]
        excluded, vals = len(vals) - len(kept), kept
    if not vals:
        return {}
    return {
        "n": len(vals),
        "median": round(statistics.median(vals)),
        "p25": round(_quantile(vals, 0.25)),
        "p75": round(_quantile(vals, 0.75)),
        "outliers_excluded": excluded,
    }


# ---- metrics -----------------------------------------------------------------
def _age_days(created: Optional[str]) -> Optional[float]:
    if not created:
        return None
    try:
        dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max((datetime.now(timezone.utc) - dt).total_seconds() / 86400, 0)
    except ValueError:
        return None


def _company_key(name: str) -> str:
    """'Nike Inc.' and 'Nike' count as one employer."""
    key = re.sub(r"[^a-z0-9 ]+", " ", name.lower())
    key = re.sub(r"\b(inc|ltd|llc|llp|pvt|private|limited|corp|corporation|co|company)\b", " ", key)
    return re.sub(r"\s+", " ", key).strip() or name.lower()


def compute_metrics(
    postings: list[dict],
    batch_results: list[dict],
    currency: str,
    skill_map: Optional[dict[str, str]] = None,
) -> dict:
    """Merge per-batch LLM labels with postings and compute demand / pay / skills."""
    labels = {r["id"]: r for r in batch_results}
    # Postings the LLM never labelled (failed batch / over cap) are excluded, not guessed.
    relevant = [p for p in postings if p["id"] in labels and labels[p["id"]]["relevant"]]
    n = len(relevant)
    if n == 0:
        return {"n_relevant": 0, "n_labelled": len(labels), "currency": currency}

    ages = [a for a in (_age_days(p["created"]) for p in relevant) if a is not None]
    display = {}
    for p in relevant:
        display.setdefault(_company_key(p["company"]), p["company"])
    employers = Counter(
        display[_company_key(p["company"])] for p in relevant if p["company"] != "Unknown"
    )
    titles = Counter(p["title"].strip() for p in relevant)

    salaries = [s for s in (posting_salary(p, labels[p["id"]].get("pay_period")) for p in relevant) if s]
    with_salary = sum(has_salary(p) for p in relevant)
    skill_counts: Counter = Counter()
    display_skill: dict[str, str] = {}
    skills_per_posting = []
    for p in relevant:
        names = {}  # casefolded -> display; a dict so each skill counts once per posting
        for raw in labels[p["id"]]["skills"]:
            if raw.strip():
                canonical = normalise_skill(raw, skill_map)
                names[canonical.casefold()] = canonical
        for key, display in names.items():
            display_skill.setdefault(key, display)
            skill_counts[key] += 1
        skills_per_posting.append(len(names))
    n_with_skills = sum(1 for s in skills_per_posting if s)
    if n_with_skills == 0:
        n_with_skills = 1  # avoid division by zero; no skill rows are produced anyway

    return {
        "n_relevant": n,
        "n_labelled": len(labels),
        "currency": currency,
        "median_age_days": round(statistics.median(ages), 1) if ages else None,
        "pct_last_14_days": round(100 * sum(a <= 14 for a in ages) / len(ages)) if ages else None,
        "distinct_employers": len(employers),
        "top_employers": employers.most_common(5),
        "top_titles": titles.most_common(5),
        "pay": {
            "disclosed_n": len(salaries),
            "disclosure_pct": round(100 * with_salary / n),
            "unit_unknown_n": with_salary - len(salaries),
            **salary_stats(salaries),
        },
        # Adzuna descriptions are truncated, so many postings show no skills at all. Share is measured
        # against postings where at least one skill was visible, not against every posting.
        "n_with_skills": n_with_skills,
        "top_skills": [
            {"skill": display_skill[k], "postings": c, "share_pct": round(100 * c / n_with_skills)}
            for k, c in skill_counts.most_common(12)
        ],
        "avg_skills_per_posting": round(statistics.mean(s for s in skills_per_posting if s), 1) if n_with_skills else 0,
    }


def cap_per_employer(postings: list[dict], limit: int) -> tuple[list[dict], dict[str, int]]:
    """Keep at most `limit` postings per employer; returns (kept, {employer: dropped count})."""
    seen: Counter = Counter()
    kept, dropped = [], Counter()
    for p in postings:
        company = p.get("company") or "Unknown"
        if company == "Unknown":
            kept.append(p)
            continue
        key = _company_key(company)
        if seen[key] >= limit:
            dropped[company] += 1
            continue
        seen[key] += 1
        kept.append(p)
    return kept, dict(dropped)


# ---- rubrics -----------------------------------------------------------------
def confidence(count: int, *, coverage_pct: Optional[int] = None) -> str:
    """High >= 30 postings, Medium >= 10, else Low. Pay coverage < 25% caps at Medium."""
    level = "High" if count >= CONFIDENCE_HIGH else "Medium" if count >= CONFIDENCE_MEDIUM else "Low"
    if coverage_pct is not None and coverage_pct < 25 and level == "High":
        level = "Medium"
    return level


def hiring_outlook(m: dict) -> tuple[str, list[str]]:
    """Rule-based outlook from posting-side proxies. Returns (rating, factors)."""
    if not m.get("n_relevant"):
        return "Competitive", ["no relevant postings found, so no evidence either way"]
    score, factors = 0, []
    if m["n_relevant"] >= 100:
        score += 1
        factors.append(f"{m['n_relevant']} open postings (high volume)")
    if m["distinct_employers"] >= 25:
        score += 1
        factors.append(f"{m['distinct_employers']} different employers competing")
    if m.get("pct_last_14_days") is not None and m["pct_last_14_days"] >= 50:
        score += 1
        factors.append(f"{m['pct_last_14_days']}% of postings are under 14 days old (active hiring)")
    if m["avg_skills_per_posting"] >= 6:
        score += 1
        factors.append(f"demanding profile (~{m['avg_skills_per_posting']} skills per posting)")
    if m["n_relevant"] < CONFIDENCE_MEDIUM:
        factors.append(f"only {m['n_relevant']} postings, so the outlook is directional")
    rating = "Favourable" if score <= 1 else "Competitive" if score <= 3 else "Hard to fill"
    return rating, factors or ["low volume and few competing employers"]
