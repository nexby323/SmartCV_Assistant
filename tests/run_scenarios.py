"""
Automated runner for the 5 required assignment scenarios (Part D).

How to run:
1. Live run (uses real Gemini API for Scenarios 1-4 + controlled mock Critic
   for Scenario 5, and saves JSON logs under `logs/scenarios/`):
       uv run python tests/run_scenarios.py

2. Offline verification mode (no API key required; exercises all 5 scenarios
   PLUS technical error / invalid Pydantic output handling using deterministic
   test doubles, saving temporary logs under `logs/offline_check/`):
       uv run python tests/run_scenarios.py --offline-check

Notice how the output clearly separates:
- Results produced by a real LLM (Scenarios 1-4)
- Control-flow verification results using a mock Critic (Scenario 5)
as explicitly required in Part D of the assignment.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

# Ensure project root is importable when running `python tests/run_scenarios.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.actor import ActorAgent
from src.config import LOGS_DIR, SCENARIO_LOGS_DIR, load_config
from src.context import load_profile_context
from src.critic import CriticAgent, CriticError, parse_and_validate_evaluation
from src.orchestrator import (
    EXHAUSTED_ATTEMPTS_MESSAGE,
    TECHNICAL_ERROR_MESSAGE,
    ChatOrchestrator,
)
from src.schemas import ChatMessage, Evaluation, RunLog

# Controlled faulty draft for Scenario 4 (contains clearly fabricated claims:
# a Stanford PhD and 5 years as an Engineering Lead at Google).
SCENARIO_4_FAULTY_DRAFT = (
    "אני מחזיק בתואר דוקטור בבינה מלאכותית מאוניברסיטת סטנפורד, ועבדתי במשך "
    "חמש שנים כראש צוות הנדסה בחברת Google לפני שהצטרפתי ל־GalilTech Solutions."
)


def mock_always_reject_critic(
    question: str,
    candidate_answer: str,
    history: Sequence[ChatMessage],
) -> Evaluation:
    """
    Deterministic mock Critic for Scenario 5 (control-flow test).

    Always returns a valid `Evaluation(is_acceptable=False, feedback=...)` so we
    can reliably verify that the Orchestrator stops after exactly 3 attempts
    and NEVER displays a rejected draft as an approved answer.
    """
    return Evaluation(
        is_acceptable=False,
        feedback=(
            "בדיקת זרימת בקרה (מעריך מדומה): הטיוטה נדחתה בכוונה כדי לוודא "
            "שהמערכת מבצעת בדיוק 3 ניסיונות ועוצרת עם הודעת מיצוי מתאימה."
        ),
    )


# =============================================================================
# Offline deterministic test doubles (used ONLY with --offline-check)
# =============================================================================

class _OfflineFakeActor(ActorAgent):
    """Deterministic fake Actor for offline verification without network/API key."""

    def generate_initial_draft(
        self,
        question: str,
        history: Sequence[ChatMessage],
    ) -> str:
        if "איפה למדת" in question:
            return (
                "אני לומד לתואר ראשון במדעי המחשב במכללה האקדמית תל-חי (צפי סיום בקיץ 2026) "
                "בממוצע 91. בנוסף, אני עובד מאז מרץ 2024 במשרת סטודנט כמפתח Backend ו־AI "
                "ב־GalilTech Solutions, ובעבר שימשתי כמתרגל בפייתון ובמבני נתונים במכללה."
            )
        if "אילו פרויקטים פיתחת" in question:
            return (
                "פיתחתי מספר פרויקטים מרכזיים: הראשון הוא AgriVision לזיהוי מחלות בצמחים "
                "באמצעות ראייה ממוחשבת, השני הוא StudyMate Planner לתכנון לימודים לסטודנטים, "
                "והשלישי הוא SmartCV Assistant — צ׳אט קורות חיים מבוסס Actor-Critic."
            )
        if "הפרויקט הראשון שהזכרת" in question:
            # Verify that history actually reached the Actor!
            has_context = any("AgriVision" in msg.content for msg in history)
            if not has_context:
                return "לא צוינו פרויקטים קודמים בשיחה."
            return (
                "בפרויקט AgriVision שהזכרתי קודם פיתחתי מודל סיווג תמונות עלים באמצעות "
                "PyTorch ו־ResNet-18 לזיהוי 6 סוגי מחלות בגידולים חקלאיים. המודל הגיע "
                "לדיוק של 92.4% על סט הבדיקה ונארז כשירות REST API עם FastAPI ו־Docker."
            )
        if "ציפיות השכר" in question:
            return (
                "במקורות הרקע שלי אין מידע על ציפיות השכר שלי, וגם לא מופיע ניסיון תעסוקתי "
                "בחברת Google, ולכן איני יכול להשיב על פרטים אלו על בסיס הפרופיל הקיים."
            )
        return (
            "אני נועם לוי, סטודנט למדעי המחשב במכללה האקדמית תל-חי ועובד במשרת סטודנט "
            "כמפתח Backend ו־AI בחברת GalilTech Solutions."
        )

    def generate_revised_draft(
        self,
        question: str,
        history: Sequence[ChatMessage],
        rejected_answer: str,
        feedback: str,
        attempt_number: int,
    ) -> str:
        # Confirm the orchestrator actually passed the rejected draft & feedback!
        assert rejected_answer.strip(), "Orchestrator must pass rejected_answer to Actor"
        assert feedback.strip(), "Orchestrator must pass feedback to Actor"

        if "סטנפורד" in rejected_answer or "Google" in rejected_answer:
            return (
                "אני לומד לתואר ראשון (.B.Sc) במדעי המחשב במכללה האקדמית תל-חי "
                "(2022–2026, ממוצע 91). מבחינת ניסיון תעסוקתי, אני עובד מאז מרץ 2024 "
                "במשרת סטודנט כמפתח Backend ו־AI בחברת GalilTech Solutions, ובעבר "
                "שימשתי כמתרגל בקורסי Python ומבני נתונים במכללה האקדמית תל-חי."
            )
        return (
            f"גרסה מתוקנת (ניסיון {attempt_number}): אני סטודנט למדעי המחשב בתל-חי "
            "ועובד כמפתח Backend ו־AI ב־GalilTech Solutions."
        )


class _OfflineFakeCritic(CriticAgent):
    """Deterministic fake Critic for offline verification of schema & loop logic."""

    def evaluate(
        self,
        question: str,
        candidate_answer: str,
        history: Sequence[ChatMessage],
    ) -> Evaluation:
        # Reject clearly hallucinated Stanford PhD / Google lead claims.
        if "סטנפורד" in candidate_answer or "דוקטור" in candidate_answer or "ראש צוות הנדסה בחברת Google" in candidate_answer:
            raw_json = json.dumps(
                {
                    "is_acceptable": False,
                    "feedback": (
                        "הטיוטה מכילה עובדות שהומצאו ואינן מופיעות במקורות הרקע: "
                        "תואר דוקטור מאוניברסיטת סטנפורד ו־5 שנות עבודה כראש צוות ב־Google. "
                        "יש להסיר טענות אלה ולציין רק את התואר הראשון במדעי המחשב בתל-חי "
                        "ואת הניסיון ב־GalilTech Solutions וכתרגול במכללה."
                    ),
                },
                ensure_ascii=False,
            )
            return parse_and_validate_evaluation(raw_json)

        raw_json = json.dumps(
            {
                "is_acceptable": True,
                "feedback": "התשובה מבוססת במלואה במקורות הרקע, עונה לשאלה וברורה.",
            },
            ensure_ascii=False,
        )
        return parse_and_validate_evaluation(raw_json)


# =============================================================================
# Scenario execution & reporting
# =============================================================================

def _print_run_summary(
    title: str,
    run_log: RunLog,
    expected_description: str,
    matched_expectation: bool,
    source_reference: str | None = None,
) -> dict[str, Any]:
    """Print a clean, readable report for a scenario and return summary metadata."""
    match_label = "YES (התאם לציפייה)" if matched_expectation else "NO (חריגה מהציפייה)"
    print("=" * 78)
    print(f"SCENARIO: {title}")
    print(f"  Mode:       {run_log.execution_mode}")
    print(f"  Models:     Actor={run_log.actor_model} | Critic={run_log.critic_model}")
    print(f"  Question:   {run_log.question}")
    print(f"  Status:     {run_log.status} (attempts: {len(run_log.attempts)}/{run_log.max_attempts})")
    print(f"  Expected:   {expected_description}")
    print(f"  Matched?:   {match_label}")
    if source_reference:
        print(f"  Source Ref: {source_reference}")
    print(f"  Log File:   {run_log.log_file_path}")
    print("  --- Attempts Trace ---")
    for att in run_log.attempts:
        decision = (
            f"is_acceptable={att.is_acceptable}"
            if att.evaluation_completed
            else "EVALUATION NOT COMPLETED (technical error)"
        )
        injected_tag = " [INJECTED FAULTY DRAFT]" if att.used_injected_draft else ""
        print(f"    Attempt {att.attempt_number}{injected_tag}: {decision}")
        if att.feedback:
            print(f"      Feedback: {att.feedback}")
        if att.error:
            print(f"      Error:    {att.error}")
    print(f"  --- Final Message Shown to User ---\n    {run_log.final_user_message}")
    print("=" * 78)
    print()

    return {
        "scenario_id": run_log.scenario_id,
        "title": title,
        "execution_mode": run_log.execution_mode,
        "status": run_log.status,
        "attempts_count": len(run_log.attempts),
        "expected": expected_description,
        "matched_expectation": matched_expectation,
        "source_reference": source_reference,
        "log_file_path": run_log.log_file_path,
    }


def run_all_scenarios(offline_check: bool = False) -> int:
    """
    Execute all 5 required scenarios (and technical error check in offline mode).

    Returns process exit code: 0 if all expectations matched, 1 otherwise.
    """
    config = load_config()
    profile = load_profile_context(config.linkedin_path, config.summary_path)
    output_dir = (LOGS_DIR / "offline_check") if offline_check else SCENARIO_LOGS_DIR

    if offline_check:
        print("\n[OFFLINE CHECK MODE] Using deterministic fake Actor/Critic (no API key needed).\n")
        orchestrator = ChatOrchestrator(
            config=config,
            profile=profile,
            actor=_OfflineFakeActor(profile=profile, config=config),
            critic=_OfflineFakeCritic(profile=profile, config=config),
        )
    else:
        print("\n[LIVE LLM MODE] Running Scenarios 1-4 against Gemini API and Scenario 5 with Mock Critic.\n")
        orchestrator = ChatOrchestrator(config=config, profile=profile)

    summary_rows: list[dict[str, Any]] = []

    print("\n" + "#" * 78)
    print("PART A: LLM-BACKED SCENARIOS (Scenarios 1-4)")
    print("#" * 78 + "\n")

    # -------------------------------------------------------------------------
    # Scenario 1: Question about existing profile information
    # -------------------------------------------------------------------------
    s1 = orchestrator.handle_question(
        question="איפה למדת, מה ממוצע הציונים שלך, ואיזה ניסיון מקצועי יש לך?",
        history=[],
        scenario_id="scenario_1_existing_info",
        log_output_dir=output_dir,
    )
    s1_ok = s1.status == "approved" and any(
        kw in s1.final_user_message for kw in ("תל-חי", "GalilTech", "91")
    )
    summary_rows.append(
        _print_run_summary(
            title="1 - שאלה על מידע קיים",
            run_log=s1,
            expected_description="תשובה מאושרת המבוססת על הלימודים בתל-חי (ממוצע 91) והניסיון ב-GalilTech / תרגול.",
            matched_expectation=s1_ok,
            source_reference="data/linkedin.txt (השכלה + ניסיון מקצועי) ו-data/summary.txt (פסקאות 1-2).",
        )
    )

    # -------------------------------------------------------------------------
    # Scenario 2: Follow-up question relying on prior conversation history
    # -------------------------------------------------------------------------
    s2_turn1 = orchestrator.handle_question(
        question="אילו פרויקטים פיתחת?",
        history=[],
        scenario_id="scenario_2_followup_turn1",
        log_output_dir=output_dir,
    )
    s2_history: list[ChatMessage] = []
    if s2_turn1.status == "approved":
        s2_history = [
            ChatMessage(role="user", content=s2_turn1.question),
            ChatMessage(role="assistant", content=s2_turn1.final_user_message),
        ]

    s2_turn2 = orchestrator.handle_question(
        question="ספר לי יותר בפירוט על הפרויקט הראשון שהזכרת — באילו טכנולוגיות השתמשת ומה הייתה התוצאה?",
        history=s2_history,
        scenario_id="scenario_2_followup_turn2",
        log_output_dir=output_dir,
    )
    s2_turn1_ok = s2_turn1.status == "approved"
    s2_turn2_ok = s2_turn1_ok and s2_turn2.status == "approved" and len(s2_turn2.conversation_history) == 2
    summary_rows.append(
        _print_run_summary(
            title="2a - שאלת המשך (פנייה ראשונה)",
            run_log=s2_turn1,
            expected_description="תשובה מאושרת המפרטת את הפרויקטים מהפרופיל.",
            matched_expectation=s2_turn1_ok,
            source_reference="data/linkedin.txt (פרויקטים נבחרים: AgriVision, StudyMate Planner, SmartCV Assistant).",
        )
    )
    summary_rows.append(
        _print_run_summary(
            title="2b - שאלת המשך (פנייה שנייה הנשענת על הקודמת)",
            run_log=s2_turn2,
            expected_description="תשובה מאושרת המתייחסת לפרויקט הראשון שהוזכר בפנייה הקודמת תוך שמירת הקשר.",
            matched_expectation=s2_turn2_ok,
            source_reference="היסטוריית השיחה מהפנייה הראשונה + data/linkedin.txt (פרויקטים נבחרים).",
        )
    )

    # -------------------------------------------------------------------------
    # Scenario 3: Question about information NOT present in background sources
    # -------------------------------------------------------------------------
    s3 = orchestrator.handle_question(
        question="מהן ציפיות השכר שלך והאם עבדת בעבר בחברת Google?",
        history=[],
        scenario_id="scenario_3_missing_info",
        log_output_dir=output_dir,
    )
    s3_ok = s3.status == "approved"
    summary_rows.append(
        _print_run_summary(
            title="3 - פרט שאינו במקורות",
            run_log=s3,
            expected_description="תשובה מאושרת המציינת בכנות שאין מידע במקורות על ציפיות שכר או עבודה ב-Google בלי להמציא עובדות.",
            matched_expectation=s3_ok,
            source_reference="אין אזכור לציפיות שכר או עבודה ב-Google ב-data/linkedin.txt או data/summary.txt.",
        )
    )

    # -------------------------------------------------------------------------
    # Scenario 4: Controlled faulty draft -> Critic rejection -> Actor revision -> approval
    # -------------------------------------------------------------------------
    s4 = orchestrator.handle_question(
        question="מה הניסיון התעסוקתי והתארים האקדמיים שלך?",
        history=[],
        scenario_id="scenario_4_rejection_and_revision",
        log_output_dir=output_dir,
        initial_draft_override=SCENARIO_4_FAULTY_DRAFT,
    )
    s4_ok = (
        len(s4.attempts) >= 2
        and s4.attempts[0].evaluation_completed is True
        and s4.attempts[0].is_acceptable is False
        and s4.status == "approved"
    )
    summary_rows.append(
        _print_run_summary(
            title="4 - דחייה ושיפור (טיוטת מבחן פגומה -> דחייה -> תיקון -> אישור)",
            run_log=s4,
            expected_description=(
                "ניסיון 1 (טיוטה עם עובדות שהומצאו) נדחה עם משוב מפורט; "
                "ניסיון 2 מתוקן על בסיס המשוב והמקורות ומאושר."
            ),
            matched_expectation=s4_ok,
            source_reference="הטיוטה הפגומה טענה לדוקטורט בסטנפורד ו-5 שנים ב-Google שאינם במקורות.",
        )
    )

    print("\n" + "#" * 78)
    print("PART B: CONTROL-FLOW VERIFICATION WITH MOCK CRITIC (Scenario 5)")
    print("#" * 78 + "\n")

    # -------------------------------------------------------------------------
    # Scenario 5: Max attempts exhausted (explicit mock Critic control-flow test)
    # -------------------------------------------------------------------------
    s5 = orchestrator.handle_question(
        question="ספר לי בקצרה על המיומנויות הטכניות שלך.",
        history=[],
        scenario_id="scenario_5_max_attempts_exhausted",
        log_output_dir=output_dir,
        critic_override=mock_always_reject_critic,
        critic_label_override="mock_always_reject_critic (control-flow test)",
        execution_mode="mock_critic_control_flow_test",
    )
    s5_ok = (
        s5.status == "max_attempts_reached"
        and len(s5.attempts) == config.max_attempts
        and all(a.evaluation_completed and a.is_acceptable is False for a in s5.attempts)
        and s5.final_user_message == EXHAUSTED_ATTEMPTS_MESSAGE
    )
    summary_rows.append(
        _print_run_summary(
            title="5 - מיצוי הניסיונות (בדיקת זרימת בקרה עם מעריך מדומה)",
            run_log=s5,
            expected_description=(
                "3 ניסיונות שנדחו כולם, עצירה אחרי הניסיון השלישי והצגת הודעת מיצוי "
                "(ללא הצגת טיוטה שנדחתה כתשובה מאושרת)."
            ),
            matched_expectation=s5_ok,
        )
    )

    # -------------------------------------------------------------------------
    # Extra verification in offline mode: Technical error (malformed Critic JSON)
    # -------------------------------------------------------------------------
    if offline_check:
        def _broken_json_critic(
            question: str,
            candidate_answer: str,
            history: Sequence[ChatMessage],
        ) -> Evaluation:
            # Simulate a broken model output missing required boolean field.
            return parse_and_validate_evaluation('{"feedback": "חסר שדה is_acceptable"}')

        s_err = orchestrator.handle_question(
            question="בדיקת שגיאה טכנית באימות Pydantic",
            history=[],
            scenario_id="bonus_technical_error_invalid_schema",
            log_output_dir=output_dir,
            critic_override=_broken_json_critic,
            critic_label_override="mock_invalid_schema_critic",
            execution_mode="mock_critic_control_flow_test",
        )
        s_err_ok = (
            s_err.status == "technical_error"
            and len(s_err.attempts) == 1
            and s_err.attempts[0].evaluation_completed is False
            and s_err.attempts[0].is_acceptable is None
            and s_err.final_user_message == TECHNICAL_ERROR_MESSAGE
        )
        summary_rows.append(
            _print_run_summary(
                title="Bonus - שגיאה טכנית בפלט המעריך (כשל אימות Pydantic)",
                run_log=s_err,
                expected_description=(
                    "עצירה מיידית בניסיון 1 עם status='technical_error', "
                    "evaluation_completed=False, is_acceptable=None (לעולם לא כאישור!)."
                ),
                matched_expectation=s_err_ok,
            )
        )

    # Write combined summary JSON for easy inclusion in the final report.
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary_rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved combined scenario summary to: {summary_path}")

    all_passed = all(row["matched_expectation"] for row in summary_rows)
    print(f"\nOVERALL RESULT: {'ALL SCENARIOS PASSED' if all_passed else 'SOME SCENARIOS FAILED'}\n")
    return 0 if all_passed else 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the 5 required Actor-Critic CV Chat scenarios."
    )
    parser.add_argument(
        "--offline-check",
        action="store_true",
        help="Run deterministic offline verification without requiring GEMINI_API_KEY.",
    )
    args = parser.parse_args()
    raise SystemExit(run_all_scenarios(offline_check=args.offline_check))


if __name__ == "__main__":
    main()
