"""
Execution logger for recording every Actor-Critic run to structured JSON files.

Every user question produces one JSON log file inside `logs/` (or a chosen
subdirectory such as `logs/scenarios/`). The log captures:
- scenario_id, timestamp, question, and prior conversation history
- model names and execution mode (live LLM vs. controlled/mock test)
- final status (approved / max_attempts_reached / technical_error)
- every individual attempt: attempt number, candidate draft, Critic decision,
  feedback, and any technical error.

Keeping drafts and Critic feedback in separate log files ensures the Gradio
chat history stays clean and shows only the final messages to the user.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from src.config import LOGS_DIR
from src.schemas import RunLog


def _sanitize_filename(name: str) -> str:
    """Keep only safe filename characters so logs save reliably on Windows and Linux."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip())
    return cleaned.strip("_") or "run"


def save_run_log(run_log: RunLog, output_dir: Path = LOGS_DIR) -> Path:
    """
    Persist a `RunLog` to a UTF-8 JSON file and update `run_log.log_file_path`.

    Uses `ensure_ascii=False` so Hebrew questions, drafts, and Critic feedback
    are directly readable when opening the JSON file in any text editor.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    safe_id = _sanitize_filename(run_log.scenario_id)
    file_path = output_dir / f"{stamp}_{safe_id}.json"

    # Store the relative path (when inside the project) for tidy logs.
    run_log.log_file_path = str(file_path)

    payload = run_log.model_dump(mode="json")
    file_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return file_path


def format_run_log_markdown(run_log: RunLog) -> str:
    """
    Render a human-readable Hebrew Markdown summary of a `RunLog`.

    Used by the separate inspection drawer in Gradio (outside the chat history)
    so reviewers can inspect drafts, Critic decisions, and feedback easily.
    """
    status_labels = {
        "approved": "אושרה (approved)",
        "max_attempts_reached": "מוצו 3 ניסיונות ללא אישור (max_attempts_reached)",
        "technical_error": "שגיאה טכנית (technical_error)",
    }

    lines = [
        f"**מזהה תרחיש:** `{run_log.scenario_id}`",
        f"**מצב סיום:** {status_labels.get(run_log.status, run_log.status)}",
        f"**מודל יוצר (Actor):** `{run_log.actor_model}` | **מודל מעריך (Critic):** `{run_log.critic_model}`",
        f"**קובץ יומן:** `{run_log.log_file_path or 'לא נשמר'}`",
        "",
        "---",
    ]

    if run_log.error_message:
        lines.append(f"**שגיאה טכנית:** {run_log.error_message}")
        lines.append("")

    for attempt in run_log.attempts:
        lines.append(f"### ניסיון {attempt.attempt_number}")
        if attempt.used_injected_draft:
            lines.append("*(טיוטת מבחן פגומה שהוזנה באופן מבוקר)*")

        if attempt.candidate_answer is not None:
            lines.append(f"**טיוטה מועמדת:**\n> {attempt.candidate_answer.replace(chr(10), chr(10) + '> ')}")
        else:
            lines.append("**טיוטה מועמדת:** *(לא נוצרה עקב שגיאה טכנית)*")

        if attempt.evaluation_completed:
            decision_text = "אושרה (True)" if attempt.is_acceptable else "נדחתה (False)"
            lines.append(f"**החלטת המעריך:** {decision_text}")
            lines.append(f"**משוב המעריך:** {attempt.feedback}")
        else:
            lines.append("**החלטת המעריך:** ההערכה לא הושלמה עקב שגיאה טכנית")
            if attempt.error:
                lines.append(f"**פרטי השגיאה:** `{attempt.error}`")

        lines.append("")

    return "\n".join(lines)
