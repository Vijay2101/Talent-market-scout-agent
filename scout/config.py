"""Central configuration: model names, thresholds and lookup tables."""
import os

from dotenv import load_dotenv

load_dotenv()

PRIMARY_MODEL = os.getenv("PRIMARY_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "gemini-3.1-flash-lite")

# Routing thresholds
MIN_RELEVANT_POSTINGS = 30  # below this we broaden the search
MAX_BROADEN_RETRIES = 2  # spec: at most two retries
MAX_CLARIFY_ROUNDS = 3  # stop asking after three rounds, proceed with assumptions

# Fetch / analysis sizing
RESULTS_PER_PAGE = 50  # Adzuna maximum
MAX_PAGES_PER_QUERY = 5
MAX_TOOL_CALLS_PER_FETCH = 6
MAX_POSTINGS_ANALYSED = 400  # cost guard
MAX_POSTINGS_PER_EMPLOYER = 8  # stops one recruiter's repeated listings from dominating the stats
MAX_SKILLS_TO_MERGE = 400  # distinct raw skills sent to the LLM for canonicalisation
BATCH_SIZE = 50  # postings per LLM analysis call

# Adzuna country code -> currency
COUNTRY_CURRENCY = {
    "gb": "GBP", "us": "USD", "au": "AUD", "ca": "CAD", "in": "INR",
    "sg": "SGD", "nz": "NZD", "za": "ZAR", "br": "BRL", "mx": "MXN",
    "pl": "PLN", "ch": "CHF", "de": "EUR", "fr": "EUR", "es": "EUR",
    "it": "EUR", "nl": "EUR", "at": "EUR", "be": "EUR",
}

# Confidence thresholds (number of supporting postings)
CONFIDENCE_HIGH = 30
CONFIDENCE_MEDIUM = 10
