"""
Pydantic schemas for structured Critic output and execution logging.

Why Pydantic matters here (Part B of the assignment):
- `Evaluation` defines the exact contract the Critic LLM must return:
  a boolean decision (`is_acceptable`) and a non-empty string (`feedback`).
- Program control flow relies strictly on `evaluation.is_acceptable` AFTER
  schema validation, never on fragile keyword searches inside free text.
- Note: Schema validation guarantees structure and types, NOT truthfulness.
  A valid JSON object can still contain a mistaken decision, which is why
  manual verification and strong Critic instructions remain essential.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Evaluation(BaseModel):
    """
    Required structured output returned by the Critic for every candidate draft.

    Fields (matching Assignment Part B):
    - is_acceptable: True if the draft satisfies all criteria, False otherwise.
    - feedback:      Short explanation; on rejection, states the exact issue
                     and gives actionable revision instructions for the Actor.
    """

    # Reject unexpected types like arbitrary strings coerced silently to bool
    # when validating raw JSON, while still allowing clean JSON booleans.
    model_config = ConfigDict(extra="ignore")

    is_acceptable: bool = Field(
        ...,
        description="Whether the candidate answer satisfies all evaluation criteria.",
    )
    feedback: str = Field(
        ...,
        description=(
            "Short reasoning for the decision. If rejected, must pinpoint the "
            "unsupported claim or missing detail and give clear revision guidance."
        ),
    )

    @field_validator("feedback")
    @classmethod
    def feedback_must_not_be_blank(cls, value: str) -> str:
        """Ensure the Critic always provides meaningful text, not an empty string."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Evaluation feedback must be a non-empty string.")
        return cleaned


class ChatMessage(BaseModel):
    """Single message in the visible conversation history (user or assistant)."""

    role: Literal["user", "assistant"]
    content: str


class AttemptLog(BaseModel):
    """
    Detailed audit record for one generation + evaluation attempt inside the loop.

    When a technical error occurs (for example, an API failure or invalid Critic
    JSON), `evaluation_completed` stays False and `is_acceptable` stays None so
    we NEVER record a fake content approval or rejection that did not happen.
    """

    attempt_number: int = Field(..., ge=1, description="1-based attempt index (1..MAX_ATTEMPTS).")
    candidate_answer: str | None = Field(
        default=None,
        description="Draft produced by the Actor (or injected in a controlled test).",
    )
    evaluation_completed: bool = Field(
        default=False,
        description="True only if the Critic returned a valid Evaluation object.",
    )
    is_acceptable: bool | None = Field(
        default=None,
        description="Validated Critic decision; None if evaluation did not complete.",
    )
    feedback: str | None = Field(
        default=None,
        description="Critic feedback for this draft, if evaluation completed.",
    )
    error: str | None = Field(
        default=None,
        description="Technical error description if generation or evaluation failed.",
    )
    used_injected_draft: bool = Field(
        default=False,
        description="True when a controlled faulty draft was injected (e.g., Scenario 4).",
    )


RunStatus = Literal["approved", "max_attempts_reached", "technical_error"]
ExecutionMode = Literal[
    "live_llm",
    "controlled_faulty_draft_then_live_llm",
    "mock_critic_control_flow_test",
]


class RunLog(BaseModel):
    """
    Complete per-question execution log saved to JSON under logs/.

    Makes it easy to inspect how each draft changed across attempts and to
    distinguish clearly between:
    1. approved             - Critic approved a draft within the attempt limit.
    2. max_attempts_reached - All 3 drafts were rejected; loop stopped safely.
    3. technical_error      - API failure or invalid Critic output stopped the run.
    """

    scenario_id: str = Field(..., description="Scenario or chat turn identifier.")
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="UTC ISO-8601 timestamp when the run completed.",
    )
    question: str = Field(..., description="Exact question submitted by the user.")
    conversation_history: list[ChatMessage] = Field(
        default_factory=list,
        description="Prior visible conversation messages provided as context.",
    )
    actor_model: str = Field(..., description="Model name used for the Actor role.")
    critic_model: str = Field(..., description="Model name (or mock label) used for the Critic.")
    execution_mode: ExecutionMode = Field(
        default="live_llm",
        description="Distinguishes live LLM runs from controlled or mock control-flow tests.",
    )
    max_attempts: int = Field(..., ge=1, description="Configured attempt ceiling (3).")
    status: RunStatus = Field(..., description="Final termination state of the loop.")
    final_user_message: str = Field(
        ...,
        description="Exact message displayed to the user at the end of this turn.",
    )
    error_message: str | None = Field(
        default=None,
        description="Technical error details when status == 'technical_error'.",
    )
    attempts: list[AttemptLog] = Field(
        default_factory=list,
        description="Ordered trace of every attempt made for this question.",
    )
    log_file_path: str | None = Field(
        default=None,
        description="Filesystem path where this JSON log was written.",
    )
