"""
Gradio Hebrew Chat UI for the Personal CV Assistant with an Actor-Critic loop.

Design goals (Assignment Part A & Part C):
- Full Hebrew right-to-left (RTL) chat interface built with Gradio.
- The main conversation window displays ONLY user messages and the final
  response returned by the Orchestrator — intermediate rejected drafts and
  Critic feedback are NEVER mixed into the chat history.
- Every turn is persisted as a structured JSON log under `logs/`.
- A separate, collapsed inspection drawer below the chat lets a reviewer
  inspect the latest turn's attempts, Critic decisions, and feedback cleanly.
"""

from __future__ import annotations

import os
from typing import Any

import gradio as gr

from src.config import load_config
from src.logger import format_run_log_markdown
from src.orchestrator import ChatOrchestrator
from src.schemas import ChatMessage

# Keep Gradio analytics off by default for faster, quieter local startup.
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

# Custom RTL styling so Hebrew text, buttons, and Markdown align naturally.
RTL_CSS = """
.gradio-container {
    direction: rtl;
    text-align: right;
    max-width: 960px !important;
    margin: 0 auto !important;
}
.gradio-container .prose,
.gradio-container .markdown-text,
.gradio-container textarea,
.gradio-container input {
    direction: rtl;
    text-align: right;
}
"""

EXAMPLE_QUESTIONS: list[str] = [
    "איפה למדת ומה ממוצע הציונים שלך?",
    "ספר לי על הניסיון המקצועי שלך ב־GalilTech Solutions.",
    "אילו פרויקטים פיתחת במהלך הלימודים?",
    "מהן ציפיות השכר שלך והאם עבדת בעבר ב־Google?",
]


def create_app(orchestrator: ChatOrchestrator | None = None) -> gr.Blocks:
    """
    Assemble and return the Gradio Blocks application.

    Separated into a factory function so tests can verify UI construction
    without binding a network port.
    """
    app_orchestrator = orchestrator or ChatOrchestrator()
    config = app_orchestrator.config

    def handle_user_submit(
        user_message: str,
        visible_history: list[dict[str, Any]],
        approved_history: list[ChatMessage],
        turn_counter: int,
    ) -> tuple[str, list[dict[str, Any]], list[ChatMessage], int, str]:
        """
        Process a user message through the Actor-Critic orchestrator.

        Notice we maintain two histories:
        - `visible_history`: what the user sees in the Gradio Chatbot (final
          user questions and final system responses).
        - `approved_history`: clean Q&A pairs passed into future LLM calls so
          temporary technical errors or attempt-exhaustion notices don't
          confuse follow-up context.
        """
        cleaned = (user_message or "").strip()
        if not cleaned:
            return "", visible_history, approved_history, turn_counter, gr.skip()

        next_turn = turn_counter + 1
        run_log = app_orchestrator.handle_question(
            question=cleaned,
            history=approved_history,
            scenario_id=f"ui_turn_{next_turn}",
            save_log=True,
        )

        updated_visible = list(visible_history) + [
            {"role": "user", "content": cleaned},
            {"role": "assistant", "content": run_log.final_user_message},
        ]

        # Only append to LLM conversation memory when the answer was approved,
        # keeping follow-up context accurate and grounded.
        updated_approved = list(approved_history)
        if run_log.status == "approved":
            updated_approved.extend(
                [
                    ChatMessage(role="user", content=cleaned),
                    ChatMessage(role="assistant", content=run_log.final_user_message),
                ]
            )

        inspection_md = format_run_log_markdown(run_log)
        return "", updated_visible, updated_approved, next_turn, inspection_md

    def clear_conversation() -> tuple[str, list[dict[str, Any]], list[ChatMessage], int, str]:
        """Reset both the displayed chat and the underlying conversation memory."""
        return (
            "",
            [],
            [],
            0,
            "יומן הבדיקה יוצג כאן לאחר שליחת שאלה (נפרד מהיסטוריית השיחה).",
        )

    with gr.Blocks(title="צ׳אט קורות חיים אישי — Actor-Critic") as demo:
        gr.Markdown(
            f"""
# צ׳אט קורות חיים אישי — נועם לוי (פרופיל לדוגמה)

שלום! אפשר לשאול אותי בעברית על **הלימודים**, **הניסיון המקצועי**, **המיומנויות** ו**הפרויקטים** שלי.
כל תשובה עוברת בדיקת איכות אוטומטית (יוצר תשובה `Actor` + מעריך מובנה `Critic` עם אימות `Pydantic`, עד {config.max_attempts} ניסיונות) כדי לוודא שהיא מבוססת אך ורק על מקורות הרקע.

> **מודלים פעילים:** Actor = `{config.actor_model}` | Critic = `{config.critic_model}`
"""
        )

        # Hidden state storing approved turns for follow-up context and turn index.
        approved_history_state = gr.State([])
        turn_counter_state = gr.State(0)

        chatbot = gr.Chatbot(
            label="שיחה עם נציג הפרופיל",
            height=430,
            rtl=True,
            placeholder="שאלו אותי כל שאלה על הלימודים, הניסיון או הפרויקטים שלי...",
        )

        with gr.Row():
            msg_input = gr.Textbox(
                placeholder="הקלידו שאלה בעברית ולחצו Enter...",
                show_label=False,
                rtl=True,
                scale=5,
                autofocus=True,
            )
            send_btn = gr.Button("שליחה", variant="primary", scale=1)
            clear_btn = gr.Button("ניקוי שיחה", variant="secondary", scale=1)

        gr.Examples(
            examples=[[q] for q in EXAMPLE_QUESTIONS],
            inputs=[msg_input],
            label="שאלות לדוגמה",
        )

        # Separate inspection area outside the chat history for reviewing drafts/feedback.
        with gr.Accordion("יומן בדיקה והערכה אחרון (נפרד מהיסטוריית השיחה)", open=False):
            inspection_output = gr.Markdown(
                "יומן הבדיקה יוצג כאן לאחר שליחת שאלה (נפרד מהיסטוריית השיחה)."
            )

        submit_inputs = [msg_input, chatbot, approved_history_state, turn_counter_state]
        submit_outputs = [
            msg_input,
            chatbot,
            approved_history_state,
            turn_counter_state,
            inspection_output,
        ]

        msg_input.submit(
            fn=handle_user_submit,
            inputs=submit_inputs,
            outputs=submit_outputs,
        )
        send_btn.click(
            fn=handle_user_submit,
            inputs=submit_inputs,
            outputs=submit_outputs,
        )
        clear_btn.click(
            fn=clear_conversation,
            inputs=[],
            outputs=submit_outputs,
        )

    return demo


def main() -> None:
    """Entry point for running the Gradio server locally or inside Docker."""
    config = load_config()
    demo = create_app()
    demo.launch(
        server_name=config.server_name,
        server_port=config.app_port,
        theme=gr.themes.Soft(),
        css=RTL_CSS,
    )


if __name__ == "__main__":
    main()
