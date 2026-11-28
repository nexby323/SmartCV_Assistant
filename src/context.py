"""
Background profile loading and prompt engineering for the Actor and Critic.

This module implements the Context Engineering principles from Lecture 2
(Slides 14, 19, and 20):
- Loads the two static background files (`data/linkedin.txt` and `data/summary.txt`).
- Normalizes conversation history into a clean, readable structure.
- Builds separate, explicit System and User prompts for the Actor (draft creator)
  and the Critic (structured evaluator).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from src.config import LINKEDIN_FILE, SUMMARY_FILE
from src.schemas import ChatMessage


@dataclass(frozen=True)
class ProfileContext:
    """Holds the loaded LinkedIn profile and personal summary texts."""

    linkedin_text: str
    summary_text: str

    @property
    def combined_background(self) -> str:
        """Return both sources formatted cleanly for insertion into LLM prompts."""
        return (
            "=== מקור 1: פרופיל LinkedIn ===\n"
            f"{self.linkedin_text}\n\n"
            "=== מקור 2: סיכום אישי ===\n"
            f"{self.summary_text}"
        )


def load_profile_context(
    linkedin_path: Path = LINKEDIN_FILE,
    summary_path: Path = SUMMARY_FILE,
) -> ProfileContext:
    """
    Read the LinkedIn and personal summary text files from disk.

    Raises a clear FileNotFoundError or ValueError if either file is missing
    or empty, so setup issues are caught immediately rather than producing
    hallucinated answers.
    """
    if not linkedin_path.exists():
        raise FileNotFoundError(f"Background file not found: {linkedin_path}")
    if not summary_path.exists():
        raise FileNotFoundError(f"Background file not found: {summary_path}")

    linkedin_text = linkedin_path.read_text(encoding="utf-8").strip()
    summary_text = summary_path.read_text(encoding="utf-8").strip()

    if not linkedin_text:
        raise ValueError(f"Background file is empty: {linkedin_path}")
    if not summary_text:
        raise ValueError(f"Background file is empty: {summary_path}")

    return ProfileContext(linkedin_text=linkedin_text, summary_text=summary_text)


def _extract_text_from_gradio_content(raw_content: Any) -> str:
    """
    Extract plain text from Gradio message content.

    In Gradio 6, a message's `content` can be either a plain string OR a list
    of content blocks like `[{"type": "text", "text": "..."}]`. Handling both
    keeps the conversation history clean and prevents crashes across versions.
    """
    if isinstance(raw_content, str):
        return raw_content.strip()
    if isinstance(raw_content, list):
        parts: list[str] = []
        for item in raw_content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(part.strip() for part in parts if part and part.strip())
    return str(raw_content or "").strip()


def normalize_history(raw_history: Sequence[Any] | None) -> list[ChatMessage]:
    """
    Convert Gradio chat history (or existing ChatMessage objects) into a clean
    list of `ChatMessage` instances.

    Supports:
    - `ChatMessage` objects
    - Dicts of the form `{"role": "user" | "assistant", "content": ...}`
    - Legacy `(user_msg, assistant_msg)` tuples for backward compatibility
    """
    if not raw_history:
        return []

    normalized: list[ChatMessage] = []
    for entry in raw_history:
        if isinstance(entry, ChatMessage):
            if entry.content.strip():
                normalized.append(entry)
        elif isinstance(entry, dict):
            role = entry.get("role")
            text = _extract_text_from_gradio_content(entry.get("content", ""))
            if role in ("user", "assistant") and text:
                normalized.append(ChatMessage(role=role, content=text))
        elif isinstance(entry, (tuple, list)) and len(entry) == 2:
            user_text = _extract_text_from_gradio_content(entry[0])
            assistant_text = _extract_text_from_gradio_content(entry[1])
            if user_text:
                normalized.append(ChatMessage(role="user", content=user_text))
            if assistant_text:
                normalized.append(ChatMessage(role="assistant", content=assistant_text))

    return normalized


def format_conversation_history(history: Sequence[ChatMessage]) -> str:
    """Format prior conversation turns as readable Hebrew dialogue text."""
    if not history:
        return "(אין היסטוריית שיחה קודמת — זוהי השאלה הראשונה בשיחה.)"

    lines: list[str] = []
    for msg in history:
        speaker = "משתמש" if msg.role == "user" else "נציג הפרופיל"
        lines.append(f"{speaker}: {msg.content}")
    return "\n".join(lines)


# =============================================================================
# ACTOR PROMPTS (Draft Creator - Part A)
# =============================================================================

def build_actor_system_prompt(profile: ProfileContext) -> str:
    """
    Build the System Prompt for the Actor (response generator).

    Defines the persona, Hebrew response style, strict factual grounding in the
    provided LinkedIn and summary files, and explicit honesty when facts are
    missing from the background sources.
    """
    return f"""אתה נציג אישי מקצועי המייצג את נועם לוי (פרופיל לדוגמה) בשיחת צ׳אט בעברית, ועונה בגוף ראשון ("אני") על שאלות בנוגע ללימודים, ניסיון מקצועי, מיומנויות, פרויקטים ורקע אישי.

כללי התנהגות מחייבים:
1. ביסוס מוחלט במקורות: כל עובדה אישית או מקצועית בתשובה (מקומות עבודה, תפקידים, תאריכים, ממוצע ציונים, מיומנויות, פרויקטים, נתונים מספריים והישגים) חייבת להופיע במפורש במקורות הרקע שלהלן. חל איסור מוחלט להמציא, לנחש או להשלים עובדות אישיות שאינן מופיעות במקורות.
2. שקיפות לגבי מידע חסר: אם המשתמש שואל על פרט שלא מופיע במקורות הרקע (כגון ציפיות שכר, פרטי התקשרות אישיים, חברות שלא עבדתי בהן, תארים נוספים או טכנולוגיות שלא מופיעות בפרופיל), יש לציין זאת במפורש ובכנות, ולהסביר איזה מידע חסר במקורות — מבלי להמציא עובדות חלופיות.
3. שמירה על הקשר השיחה: התייחס להיסטוריית השיחה הקודמת כאשר המשתמש שואל שאלת המשך.
4. סגנון ובהירות: ענה בעברית טבעית, ברורה, עניינית ומכבדת. שמור על תשובות ממוקדות וקריאות, והימנע מהקדמות מיותרות או הגזמות שיווקיות.
5. בעת תיקון טיוטה: אם הועברו אליך טיוטה שנדחתה ומשוב מהמעריך, תקן את כל הנקודות שהועלו במשוב, הסר כל טענה שאינה מגובה במקורות, ונסח תשובה נקייה ומלאה לשיחה (אל תזכיר במשתמע את המילים "מעריך", "טיוטה" או "משוב" בתשובה למשתמש).

מקורות הרקע המאושרים בלבד:
{profile.combined_background}
"""


def build_actor_initial_prompt(question: str, history: Sequence[ChatMessage]) -> str:
    """Build the Actor's user message for Attempt #1 (initial draft)."""
    formatted_history = format_conversation_history(history)
    return (
        "היסטוריית השיחה עד כה:\n"
        f"{formatted_history}\n\n"
        "שאלת המשתמש הנוכחית:\n"
        f"{question}\n\n"
        "כתוב תשובה ברורה, מבוססת-מקורות ובגוף ראשון בעברית לשאלת המשתמש."
    )


def build_actor_revision_prompt(
    question: str,
    history: Sequence[ChatMessage],
    rejected_answer: str,
    feedback: str,
    attempt_number: int,
) -> str:
    """
    Build the Actor's user message for a revision attempt (Attempts 2..MAX_ATTEMPTS).

    Explicitly supplies both the previously rejected draft AND the Critic's
    feedback alongside the question and conversation history (Part C requirement).
    """
    formatted_history = format_conversation_history(history)
    return (
        f"זהו ניסיון תיקון מספר {attempt_number}. הטיוטה הקודמת שלך נדחתה על ידי מעריך האיכות.\n\n"
        "היסטוריית השיחה עד כה:\n"
        f"{formatted_history}\n\n"
        "שאלת המשתמש המקורית:\n"
        f"{question}\n\n"
        "הטיוטה שנדחתה:\n"
        f"{rejected_answer}\n\n"
        "משוב המעריך לתיקון:\n"
        f"{feedback}\n\n"
        "הנחיה: כתוב גרסה מתוקנת ומלאה של התשובה בעברית שפותרת את כל ההערות במשוב, "
        "נאמנה לחלוטין למקורות הרקע, ועונה ישירות למשתמש (בלי לציין שמדובר בתיקון או להזכיר את המעריך)."
    )


# =============================================================================
# CRITIC PROMPTS (Structured Evaluator - Part B)
# =============================================================================

SYSTEM_EVALUATOR_PROMPT: str = """אתה מעריך איכות קפדני (Critic / System Evaluator) של תשובות צ׳אט המייצג אדם על בסיס מקורות רקע סגורים.
תפקידך לבדוק האם התשובה המועמדת של היוצר (Actor) ראויה להצגה למשתמש, ולהחזיר החלטה מובנית בלבד בהתאם לסכמת Evaluation.

עליך לבדוק את התשובה לפי ארבעת הקריטריונים המחייבים הבאים:
א. ביסוס במקורות (Grounding): כל עובדה, הישג, תפקיד, תאריך, חברה, ציון, מיומנות, פרויקט או פרט אישי על בעל הפרופיל חייב להיות נתמך במפורש במקורות הרקע (פרופיל LinkedIn והסיכום האישי). אם התשובה מכילה ולו פרט אישי או מקצועי אחד שהומצא או הוגזם מעבר לכתוב במקורות — חובה לדחות (is_acceptable = false).
ב. מענה לשאלה והקשר השיחה (Relevance & Context): התשובה חייבת לענות ישירות לבקשת המשתמש ולהתייחס כראוי להיסטוריית השיחה (במיוחד בשאלות המשך הנשענות על תשובה קודמת). אם התשובה מתחמקת, לא עונה על מה שנשאל או מתעלמת מהקשר השיחה — יש לדחות.
ג. טיפול במידע חסר (Missing Information Handling): כאשר המשתמש שואל על פרט שאינו מופיע במקורות, התשובה חייבת להבהיר בכנות מה חסר ולא להמציא עובדות. שים לב: תשובה שמציינת בצדק ובבהירות שאין מספיק מידע במקורות היא תשובה טובה ויש לאשר אותה (is_acceptable = true), כל עוד היא אכן עומדת בשאר הקריטריונים.
ד. בהירות וסגנון (Clarity & Style): התשובה צריכה להיות כתובה בעברית ברורה, עניינית, בגוף ראשון (כנציג בעל הפרופיל), בלי לחשוף מנגנונים פנימיים (כמו "המעריך" או "הטיוטה").

כללים למילוי הפלט המובנה (Evaluation):
- is_acceptable: true רק אם התשובה עומדת בכל ארבעת הקריטריונים. אם אחד הקריטריונים נכשל — false.
- feedback: נימוק קצר, מדויק ומעשי בעברית.
  * במקרה של דחייה: משוב כללי כמו "התשובה אינה טובה" אינו קביל! חובה לציין במפורש מהי הטענה הלא-מבוססת או מה חסר בתשובה, ולתת הנחיה מעשית וברורה כיצד לתקן אותה.
  * במקרה של אישור: ציין בקצרה שהתשובה מבוססת במקורות, עונה לשאלה וברורה.
"""


def build_critic_user_prompt(
    question: str,
    candidate_answer: str,
    profile: ProfileContext,
    history: Sequence[ChatMessage],
) -> str:
    """
    Build the Critic's User Evaluator prompt containing every piece of evidence
    needed to verify the candidate answer against the background sources.
    """
    formatted_history = format_conversation_history(history)
    return (
        "אנא בדוק את התשובה המועמדת הבאה אל מול מקורות הרקע, היסטוריית השיחה ושאלת המשתמש.\n\n"
        "=== מקורות הרקע המאושרים ===\n"
        f"{profile.combined_background}\n\n"
        "=== היסטוריית השיחה הרלוונטית ===\n"
        f"{formatted_history}\n\n"
        "=== שאלת המשתמש ===\n"
        f"{question}\n\n"
        "=== התשובה המועמדת לבדיקה ===\n"
        f"{candidate_answer}\n\n"
        "החזר אובייקט JSON תקין התואם לסכמת Evaluation עם השדות is_acceptable ו-feedback בלבד."
    )
