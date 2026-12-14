"""Pydantic models used for structured LLM output and the final brief."""
from typing import Literal, Optional

from pydantic import BaseModel, Field

CountryCode = Literal[
    "gb", "us", "au", "ca", "in", "sg", "nz", "za", "br", "mx",
    "pl", "ch", "de", "fr", "es", "it", "nl", "at", "be",
]
Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]


# ---- Intake / planning (LLM output) -------------------------------------
class ParsedRequest(BaseModel):
    role: str = Field(description="Job role, as specific as the user made it")
    location: str = Field(description="City, state or country as stated by the user")
    seniority: Optional[str] = Field(default=None, description="e.g. junior, senior, or null")
    remote: Optional[str] = Field(default=None, description="remote, on-site, hybrid or null")
    currency: Optional[str] = Field(default=None, description="ISO currency code or null")
    is_ambiguous: bool = Field(description="True if role or location is too vague to search")
    questions: list[str] = Field(
        default_factory=list,
        description="1-3 targeted clarifying questions; empty if not ambiguous",
    )
    message: str = Field(
        default="",
        description="Warm, natural reply to the user that weaves the questions in; empty if no questions",
    )
    answers_to_questions: list[str] = Field(
        default_factory=list,
        description="Only when refining: one short answer per question just asked, in order, or 'not answered'",
    )


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(description="2-4 job title variants to search")
    fallback_titles: list[str] = Field(description="2-3 broader/related titles used if results are thin")
    location: str = Field(description="Search location in a form Adzuna understands")
    broader_location: str = Field(description="Wider region (state/country) used when broadening")
    country: CountryCode = Field(description="Adzuna country code for the location")
    max_days_old: int = Field(default=30, description="Only postings newer than this")
    target_postings: int = Field(default=100, description="Desired number of postings")
    currency: Optional[str] = Field(
        default=None, description="ISO currency code ONLY if the user asked for one, else null"
    )


# ---- Batch analysis (LLM output) ----------------------------------------
class PostingAnalysis(BaseModel):
    id: str
    relevant: bool = Field(description="True if the posting really matches the requested role")
    skills: list[str] = Field(default_factory=list, description="Skills/tools/technologies required")
    pay_period: Literal["hourly", "daily", "weekly", "monthly", "annual", "unknown"] = Field(
        default="unknown",
        description="Period the posting's salary figures are expressed in; 'unknown' if no salary or unsure",
    )


class BatchAnalysis(BaseModel):
    items: list[PostingAnalysis]


class SkillMapping(BaseModel):
    raw: str = Field(description="The skill string exactly as given in the input")
    canonical: str = Field(description="Canonical name shared by all variants of the same skill")


class SkillCanonicalisation(BaseModel):
    mappings: list[SkillMapping]


# ---- Brief narrative (LLM output) ---------------------------------------
class BriefNarrative(BaseModel):
    summary: str = Field(description="2-3 sentences on the market; only use numbers from the metrics")
    job_title: str = Field(description="Suggested job title, chosen from the observed titles")
    outlook_reason: str = Field(description="One line justifying the given hiring outlook")


# ---- Final brief --------------------------------------------------------
class Insight(BaseModel):
    text: str
    confidence: Confidence
    posting_count: int


class Recommendations(BaseModel):
    job_title: str
    salary_band: str
    top_skills: list[str]


class HiringOutlook(BaseModel):
    rating: Outlook
    reason: str


class RunNotes(BaseModel):
    questions_and_answers: list[dict]
    postings_fetched: int
    postings_analysed: int
    search_retries: int
    assumptions: list[str]


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
