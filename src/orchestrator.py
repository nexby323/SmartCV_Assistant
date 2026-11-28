"""
Orchestrator: connects the Actor and Critic into a bounded revision loop.

Implements the full workflow specified in Part C of the assignment (and
Lecture 2, Slide 21):
1. Attempt 1: Actor generates an initial draft using background + history.
2. Critic evaluates the draft and returns a Pydantic-validated `Evaluation`.
3. Approved (`is_acceptable == True`): stop and return the answer to the user.
4. Rejected (`is_acceptable == False`) with attempts remaining: send the
   rejected draft AND the Critic's feedback back to the Actor for revision,
   then re-evaluate the revised draft.
5. Max attempts reached (3 rejections): stop safely, log all rejected drafts,
   and return a clear Hebrew notice — NEVER show a rejected draft as approved.
6. Technical error (API error or invalid Critic schema): stop immediately,
   record `evaluation_completed=False` (no fake content decision), save the log,
   and return a clear Hebrew error notice.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

from src.actor import ActorAgent, ActorError
from src.config import AppConfig, load_config
from src.context import ProfileContext, load_profile_context, normalize_history
from src.critic import CriticAgent, CriticError
from src.logger import save_run_log
from src.schemas import (
    AttemptLog,
    ChatMessage,
    Evaluation,
    ExecutionMode,
    RunLog,
    RunStatus,
)

# Clear Hebrew user-facing messages for non-approved termination paths.
EXHAUSTED_ATTEMPTS_MESSAGE: str = (
    "מצטער, לא התקבלה תשובה שאושרה במערכת בקרת האיכות במסגרת מגבלת "
    "שלושת הניסיונות. הטיוטות והמשובים נשמרו ביומן הבדיקה; אפשר לנסות "
    "לנסח את השאלה מחדש או למקד אותה."
)

TECHNICAL_ERROR_MESSAGE: str = (
    "אירעה שגיאה טכנית במהלך יצירת התשובה או אימות פלט ההערכה, ולכן "
    "הטיפול בשאלה הופסק. פרטי השגיאה תועדו ביומן הבדיקה — אנא בדקו את "
    "הגדרת מפתח ה־API והחיבור ונסו שוב."
)

CriticCallable = Callable[[str, str, Sequence[ChatMessage]], Evaluation]


class ChatOrchestrator:
    """Runs the bounded Actor-Critic loop for each incoming user question."""

    def __init__(
        self,
        config: AppConfig | None = None,
        profile: ProfileContext | None = None,
        actor: ActorAgent | None = None,
        critic: CriticAgent | None = None,
    ) -> None:
        self.config = config or load_config()
        self.profile = profile or load_profile_context(
            linkedin_path=self.config.linkedin_path,
            summary_path=self.config.summary_path,
        )
        self.actor = actor or ActorAgent(profile=self.profile, config=self.config)
        self.critic = critic or CriticAgent(profile=self.profile, config=self.config)

    def handle_question(
        self,
        question: str,
        history: Sequence[Any] | None = None,
        *,
        scenario_id: str = "chat_turn",
        save_log: bool = True,
        log_output_dir: Path | None = None,
        initial_draft_override: str | None = None,
        critic_override: CriticCallable | None = None,
        critic_label_override: str | None = None,
        execution_mode: ExecutionMode | None = None,
    ) -> RunLog:
        """
        Process a single user question from start to finish with a fresh
        attempt counter (1..MAX_ATTEMPTS).

        Optional test hooks (explicitly documented in Part D of the assignment):
        - `initial_draft_override`: injects a controlled faulty draft as
          Attempt #1 (Scenario 4), while the real LLM Critic evaluates it and
          the real LLM Actor revises it on subsequent attempts.
        - `critic_override`: injects a mock Critic (e.g., always rejecting for
          Scenario 5 control-flow testing). Always marked explicitly in the log.
        """
        cleaned_question = (question or "").strip()
        clean_history = normalize_history(history)

        # Determine how to label this run in the JSON log so real LLM outputs
        # and controlled/mock tests are never confused.
        if execution_mode is not None:
            resolved_mode: ExecutionMode = execution_mode
        elif critic_override is not None:
            resolved_mode = "mock_critic_control_flow_test"
        elif initial_draft_override is not None:
            resolved_mode = "controlled_faulty_draft_then_live_llm"
        else:
            resolved_mode = "live_llm"

        critic_model_label = critic_label_override or (
            "mock_critic" if critic_override is not None else self.config.critic_model
        )

        # Reject empty user input politely without making unnecessary LLM calls.
        if not cleaned_question:
            run_log = RunLog(
                scenario_id=scenario_id,
                question=cleaned_question,
                conversation_history=clean_history,
                actor_model=self.config.actor_model,
                critic_model=critic_model_label,
                execution_mode=resolved_mode,
                max_attempts=self.config.max_attempts,
                status="technical_error",
                final_user_message="אנא הזינו שאלה לא ריקה.",
                error_message="Empty user question received.",
                attempts=[],
            )
            if save_log:
                save_run_log(run_log, output_dir=log_output_dir or self.config.logs_dir)
            return run_log

        attempts: list[AttemptLog] = []
        last_rejected_answer: str = ""
        last_feedback: str = ""

        final_status: RunStatus = "max_attempts_reached"
        final_user_message: str = EXHAUSTED_ATTEMPTS_MESSAGE
        technical_error_detail: str | None = None

        # Each new question always starts fresh at Attempt 1 and stops at MAX_ATTEMPTS (3).
        for attempt_num in range(1, self.config.max_attempts + 1):
            used_injected = False

            # --- Step 1: Generate candidate draft (Actor) ---
            try:
                if attempt_num == 1 and initial_draft_override is not None:
                    candidate_answer = initial_draft_override.strip()
                    used_injected = True
                elif attempt_num == 1:
                    candidate_answer = self.actor.generate_initial_draft(
                        question=cleaned_question,
                        history=clean_history,
                    )
                else:
                    # Pass BOTH the rejected answer and Critic feedback to Actor.
                    candidate_answer = self.actor.generate_revised_draft(
                        question=cleaned_question,
                        history=clean_history,
                        rejected_answer=last_rejected_answer,
                        feedback=last_feedback,
                        attempt_number=attempt_num,
                    )
            except (ActorError, Exception) as exc:
                technical_error_detail = f"Attempt {attempt_num} generation error: {exc}"
                attempts.append(
                    AttemptLog(
                        attempt_number=attempt_num,
                        candidate_answer=None,
                        evaluation_completed=False,
                        is_acceptable=None,
                        feedback=None,
                        error=technical_error_detail,
                        used_injected_draft=used_injected,
                    )
                )
                final_status = "technical_error"
                final_user_message = TECHNICAL_ERROR_MESSAGE
                break

            # --- Step 2: Evaluate candidate draft (Critic + Pydantic) ---
            try:
                if critic_override is not None:
                    evaluation = critic_override(
                        cleaned_question,
                        candidate_answer,
                        clean_history,
                    )
                else:
                    evaluation = self.critic.evaluate(
                        question=cleaned_question,
                        candidate_answer=candidate_answer,
                        history=clean_history,
                    )

                # Defense-in-depth: confirm we actually received a validated Evaluation.
                if not isinstance(evaluation, Evaluation):
                    raise CriticError(
                        f"Critic did not return a validated Evaluation object (got {type(evaluation).__name__})."
                    )
            except (CriticError, Exception) as exc:
                technical_error_detail = f"Attempt {attempt_num} evaluation error: {exc}"
                attempts.append(
                    AttemptLog(
                        attempt_number=attempt_num,
                        candidate_answer=candidate_answer,
                        evaluation_completed=False,
                        is_acceptable=None,
                        feedback=None,
                        error=technical_error_detail,
                        used_injected_draft=used_injected,
                    )
                )
                final_status = "technical_error"
                final_user_message = TECHNICAL_ERROR_MESSAGE
                break

            # --- Step 3: Record validated decision and branch on boolean field ---
            attempts.append(
                AttemptLog(
                    attempt_number=attempt_num,
                    candidate_answer=candidate_answer,
                    evaluation_completed=True,
                    is_acceptable=evaluation.is_acceptable,
                    feedback=evaluation.feedback,
                    error=None,
                    used_injected_draft=used_injected,
                )
            )

            if evaluation.is_acceptable is True:
                final_status = "approved"
                final_user_message = candidate_answer
                break

            # Draft was rejected -> save draft + feedback for the next Actor revision.
            last_rejected_answer = candidate_answer
            last_feedback = evaluation.feedback

        run_log = RunLog(
            scenario_id=scenario_id,
            question=cleaned_question,
            conversation_history=clean_history,
            actor_model=self.config.actor_model,
            critic_model=critic_model_label,
            execution_mode=resolved_mode,
            max_attempts=self.config.max_attempts,
            status=final_status,
            final_user_message=final_user_message,
            error_message=technical_error_detail,
            attempts=attempts,
        )

        if save_log:
            save_run_log(run_log, output_dir=log_output_dir or self.config.logs_dir)

        return run_log
