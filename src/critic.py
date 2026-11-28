"""
Critic component: evaluates candidate drafts and returns a validated `Evaluation`.

In this architecture (Lecture 2, Slide 20 & Assignment Part B), the Critic runs
as a completely separate LLM call with its own `SYSTEM_EVALUATOR_PROMPT`.
It receives the user's question, the candidate answer, the full background
sources, and the conversation history so it can verify factual grounding.

The model is asked for structured JSON matching `Evaluation(is_acceptable, feedback)`,
and the raw response is strictly parsed and validated with Pydantic before the
Orchestrator ever reads `evaluation.is_acceptable`.
"""

from __future__ import annotations

import json
from typing import Any, Sequence

from google import genai
from google.genai import types
from pydantic import ValidationError

from src.config import AppConfig, get_gemini_api_key, load_config
from src.context import (
    SYSTEM_EVALUATOR_PROMPT,
    ProfileContext,
    build_critic_user_prompt,
)
from src.schemas import ChatMessage, Evaluation


class CriticError(RuntimeError):
    """
    Raised when the Critic call fails OR returns output that cannot be parsed
    and validated against the Pydantic `Evaluation` schema.
    """


def parse_and_validate_evaluation(raw_text: str) -> Evaluation:
    """
    Parse raw JSON text from the Critic LLM and strictly validate it against
    the `Evaluation` Pydantic schema.

    Why strict mode matters:
    - If `is_acceptable` is missing, null, or a string instead of a real boolean,
      validation fails immediately and raises `CriticError`.
    - If `feedback` is missing or blank, validation fails immediately.
    - A validation failure is NEVER treated as approval.
    """
    if not raw_text or not raw_text.strip():
        raise CriticError("Critic returned empty output instead of Evaluation JSON.")

    cleaned = raw_text.strip()
    # Handle the rare case where a model wraps JSON in markdown code fences.
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            cleaned = "\n".join(lines[1:-1]).strip()

    try:
        parsed_json = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise CriticError(f"Critic output is not valid JSON: {exc}") from exc

    if not isinstance(parsed_json, dict):
        raise CriticError(
            f"Critic JSON must be an object with is_acceptable and feedback, got {type(parsed_json).__name__}."
        )

    try:
        # strict=True ensures `is_acceptable` is a genuine JSON boolean and
        # `feedback` is a genuine string (no silent coercion).
        return Evaluation.model_validate(parsed_json, strict=True)
    except ValidationError as exc:
        raise CriticError(f"Critic output failed Evaluation schema validation: {exc}") from exc


class CriticAgent:
    """Evaluates candidate answers against the background sources using Gemini."""

    def __init__(
        self,
        profile: ProfileContext,
        config: AppConfig | None = None,
        client: Any | None = None,
    ) -> None:
        self.profile = profile
        self.config = config or load_config()
        self._client = client

    def _get_client(self) -> Any:
        """Lazily initialize the Google Gemini client on first live evaluation."""
        if self._client is None:
            api_key = get_gemini_api_key()
            self._client = genai.Client(api_key=api_key)
        return self._client

    def evaluate(
        self,
        question: str,
        candidate_answer: str,
        history: Sequence[ChatMessage],
    ) -> Evaluation:
        """
        Evaluate a candidate answer and return a validated Pydantic `Evaluation`.

        Raises `CriticError` if the API call fails or if the model output cannot
        be parsed and validated against `Evaluation`.
        """
        user_prompt = build_critic_user_prompt(
            question=question,
            candidate_answer=candidate_answer,
            profile=self.profile,
            history=history,
        )

        try:
            client = self._get_client()
            response = client.models.generate_content(
                model=self.config.critic_model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_EVALUATOR_PROMPT,
                    temperature=self.config.critic_temperature,
                    response_mime_type="application/json",
                    response_schema=Evaluation,
                ),
            )
        except Exception as exc:
            raise CriticError(f"Critic LLM call failed: {exc}") from exc

        raw_text = getattr(response, "text", None) or ""
        return parse_and_validate_evaluation(raw_text)
