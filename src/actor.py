"""
Actor component: generates the initial candidate answer and revised drafts.

In this architecture (Lecture 2, Slides 19 and 21), the Actor is responsible
solely for writing answers in Hebrew as the representative of the profile owner.
It uses its own dedicated LLM call and System Prompt grounded in `data/linkedin.txt`
and `data/summary.txt`.

When the Critic rejects a draft, the Orchestrator calls `generate_revised_draft`,
passing back both the rejected answer and the Critic's feedback so the Actor
can specifically correct what went wrong.
"""

from __future__ import annotations

from typing import Any, Sequence

from google import genai
from google.genai import types

from src.config import AppConfig, get_gemini_api_key, load_config
from src.context import (
    ProfileContext,
    build_actor_initial_prompt,
    build_actor_revision_prompt,
    build_actor_system_prompt,
)
from src.schemas import ChatMessage


class ActorError(RuntimeError):
    """Raised when the Actor fails to produce a valid candidate answer."""


class ActorAgent:
    """Calls the configured LLM to create initial and revised Hebrew answers."""

    def __init__(
        self,
        profile: ProfileContext,
        config: AppConfig | None = None,
        client: Any | None = None,
    ) -> None:
        self.profile = profile
        self.config = config or load_config()
        # Keep the client optional so tests can inject a mock and the app can
        # boot cleanly even before the user fills in their .env API key.
        self._client = client
        self._system_prompt = build_actor_system_prompt(profile)

    def _get_client(self) -> Any:
        """Lazily initialize the Google Gemini client on first live request."""
        if self._client is None:
            api_key = get_gemini_api_key()
            self._client = genai.Client(api_key=api_key)
        return self._client

    def _call_model(self, user_prompt: str) -> str:
        """Send a single generation request to the Actor LLM and return plain text."""
        try:
            client = self._get_client()
            response = client.models.generate_content(
                model=self.config.actor_model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=self._system_prompt,
                    temperature=self.config.actor_temperature,
                ),
            )
        except Exception as exc:
            raise ActorError(f"Actor LLM call failed: {exc}") from exc

        text = (getattr(response, "text", None) or "").strip()
        if not text:
            raise ActorError("Actor LLM returned an empty response.")
        return text

    def generate_initial_draft(
        self,
        question: str,
        history: Sequence[ChatMessage],
    ) -> str:
        """
        Produce Attempt #1 for a new user question using the profile background
        and the current conversation history.
        """
        prompt = build_actor_initial_prompt(question=question, history=history)
        return self._call_model(prompt)

    def generate_revised_draft(
        self,
        question: str,
        history: Sequence[ChatMessage],
        rejected_answer: str,
        feedback: str,
        attempt_number: int,
    ) -> str:
        """
        Produce a revised draft (Attempt 2 or 3) using the rejected draft and
        the Critic's actionable feedback alongside the original question and history.
        """
        prompt = build_actor_revision_prompt(
            question=question,
            history=history,
            rejected_answer=rejected_answer,
            feedback=feedback,
            attempt_number=attempt_number,
        )
        return self._call_model(prompt)
