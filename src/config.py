"""
Configuration and environment loading for the Actor-Critic CV Chat application.

This module centralizes all paths, model names, API key resolution, and the
maximum attempt limit so no magic numbers or hardcoded paths are scattered
across the rest of the codebase.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Resolve paths relative to the repository root so scripts work regardless of
# which working directory the user runs them from.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
LINKEDIN_FILE: Path = DATA_DIR / "linkedin.txt"
SUMMARY_FILE: Path = DATA_DIR / "summary.txt"
LOGS_DIR: Path = PROJECT_ROOT / "logs"
SCENARIO_LOGS_DIR: Path = LOGS_DIR / "scenarios"

# Assignment requirement (Part C): allow at most 3 generation attempts per
# question, counting the initial draft as attempt #1.
MAX_ATTEMPTS: int = 3

# Default LLM models: gemini-3.8-flash (Lecture 2, Slide 4) replaces the
# deprecated gemini-2.5-flash endpoint. Both roles use separate API calls and
# separate system prompts, and can be overridden independently via ACTOR_MODEL
# and CRITIC_MODEL in .env (e.g., gemini-3.5-flash-lite or gemini-4-hydrogen).
DEFAULT_ACTOR_MODEL: str = "gemini-3.8-flash"
DEFAULT_CRITIC_MODEL: str = "gemini-3.8-flash"

# Actor gets slight creativity for natural Hebrew phrasing; Critic stays at 0.0
# so evaluations are as strict and repeatable as possible.
DEFAULT_ACTOR_TEMPERATURE: float = 0.3
DEFAULT_CRITIC_TEMPERATURE: float = 0.0

DEFAULT_APP_PORT: int = 7860
DEFAULT_SERVER_NAME: str = "127.0.0.1"


@dataclass(frozen=True)
class AppConfig:
    """Immutable runtime settings loaded from environment variables."""

    actor_model: str
    critic_model: str
    actor_temperature: float
    critic_temperature: float
    max_attempts: int
    app_port: int
    server_name: str
    linkedin_path: Path
    summary_path: Path
    logs_dir: Path


def _parse_int_env(var_name: str, default: int) -> int:
    """Safely parse an integer environment variable, falling back to a default."""
    raw = os.getenv(var_name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _parse_float_env(var_name: str, default: float) -> float:
    """Safely parse a float environment variable, falling back to a default."""
    raw = os.getenv(var_name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def load_config(dotenv_path: Path | None = None) -> AppConfig:
    """
    Load environment variables from .env (if present) and build an AppConfig.

    Note: We intentionally do NOT require the API key here so offline tests,
    config inspection, and UI startup can still run cleanly and report a
    helpful message only when an actual LLM call is attempted.
    """
    load_dotenv(dotenv_path=dotenv_path or (PROJECT_ROOT / ".env"))

    # Support both APP_PORT (from .env / docker-compose) and GRADIO_SERVER_PORT.
    port = _parse_int_env(
        "APP_PORT",
        _parse_int_env("GRADIO_SERVER_PORT", DEFAULT_APP_PORT),
    )
    server_name = os.getenv("GRADIO_SERVER_NAME", DEFAULT_SERVER_NAME).strip() or DEFAULT_SERVER_NAME

    return AppConfig(
        actor_model=os.getenv("ACTOR_MODEL", DEFAULT_ACTOR_MODEL).strip() or DEFAULT_ACTOR_MODEL,
        critic_model=os.getenv("CRITIC_MODEL", DEFAULT_CRITIC_MODEL).strip() or DEFAULT_CRITIC_MODEL,
        actor_temperature=_parse_float_env("ACTOR_TEMPERATURE", DEFAULT_ACTOR_TEMPERATURE),
        critic_temperature=_parse_float_env("CRITIC_TEMPERATURE", DEFAULT_CRITIC_TEMPERATURE),
        max_attempts=MAX_ATTEMPTS,
        app_port=port,
        server_name=server_name,
        linkedin_path=LINKEDIN_FILE,
        summary_path=SUMMARY_FILE,
        logs_dir=LOGS_DIR,
    )


def get_gemini_api_key() -> str:
    """
    Return the configured Gemini API key from the environment.

    Supports both GEMINI_API_KEY (used in .env.example) and GOOGLE_API_KEY
    (shown in Lecture 2, Slide 3). Never logs or prints the key itself.
    """
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env")
    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    if not api_key:
        raise ValueError(
            "Missing API key: please set GEMINI_API_KEY (or GOOGLE_API_KEY) "
            "in your .env file before running live LLM calls."
        )
    return api_key
