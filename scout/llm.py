"""Gemini model factory with retry and fallback model for structured output."""
import os

from langchain_google_genai import ChatGoogleGenerativeAI

from scout.config import FALLBACK_MODEL, PRIMARY_MODEL


def _model(name: str) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=name,
        google_api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
        timeout=60,  # seconds; never hang silently
        max_retries=2,
    )


def structured(schema):
    """Runnable returning a validated `schema` instance.

    Retries once on failure, then falls back to the lighter model.
    """
    primary = _model(PRIMARY_MODEL).with_structured_output(schema).with_retry(stop_after_attempt=2)
    fallback = _model(FALLBACK_MODEL).with_structured_output(schema).with_retry(stop_after_attempt=2)
    return primary.with_fallbacks([fallback])


def with_tools(tools):
    return _model(PRIMARY_MODEL).bind_tools(tools)
