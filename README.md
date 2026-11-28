# Personal CV Chat with an Actor–Critic Evaluation Loop

A Hebrew personal CV chat application built in direct Python (no agent framework) using **Gradio**, **Pydantic**, and the official **Google GenAI SDK (`google-genai`)**, packaged to run seamlessly with **Docker & Docker Compose**.

For every user question, the system runs a two-role quality loop grounded strictly in two local profile files (`data/linkedin.txt` and `data/summary.txt`):

1. **Actor (Draft Creator)** — generates a first-person Hebrew response grounded in the background files and the ongoing conversation history.
2. **Critic (Structured Evaluator)** — evaluates the draft in a separate LLM call against the background sources and returns a strict Pydantic-validated `Evaluation(is_acceptable: bool, feedback: str)` object.
3. **Bounded Revision Loop** — if the Critic rejects a draft, both the rejected answer and the Critic's actionable feedback are passed back to the Actor for revision, up to **3 attempts per question**. Intermediate drafts and feedback are stored in separate JSON logs under `logs/`, keeping the visible chat history clean.

> **Example Profile Notice:** The included files (`data/linkedin.txt` and `data/summary.txt`) contain a clearly labeled fictional example profile (*Noam Levi*) for assignment demonstration. You can replace their contents with your own LinkedIn text and personal summary at any time.

---

## Architecture & Control Flow

```mermaid
flowchart TD
    BG["Background Sources<br/>data/linkedin.txt + data/summary.txt"]
    UI["Hebrew Chat UI (Gradio)<br/>Visible Conversation History"]
    INIT["New User Question<br/>Reset attempt = 1 (MAX_ATTEMPTS = 3)"]
    ACTOR["Actor — Draft Generator<br/>(System Prompt + Background + History + Question)"]
    CRITIC["Critic — Quality Evaluator<br/>(System Evaluator + Background + History + Candidate Draft)"]
    PYD{"Strict Pydantic Validation<br/>Evaluation(is_acceptable: bool, feedback: str)"}
    DEC{"Is is_acceptable == True?"}
    RETRY{"Is attempt < 3?"}
    LOG["Execution Log<br/>logs/*.json"]

    EXIT_OK["Exit 1: Approved<br/>Show final answer & append to chat history"]
    EXIT_MAX["Exit 2: Max Attempts Reached (3/3)<br/>Stop & show exhaustion notice (never show rejected drafts)"]
    EXIT_ERR["Exit 3: Technical Error<br/>Stop immediately & log evaluation_completed = false"]

    BG --> ACTOR
    BG --> CRITIC
    UI -->|"Question + Conversation History"| INIT
    INIT --> ACTOR
    ACTOR -->|"Candidate Draft"| CRITIC
    ACTOR -->|"API failure / empty output"| EXIT_ERR
    CRITIC --> PYD
    PYD -->|"API failure / invalid JSON / schema error"| EXIT_ERR
    PYD -->|"Validated Evaluation"| DEC
    DEC -->|"True (Approved)"| EXIT_OK
    DEC -->|"False (Rejected)"| RETRY
    RETRY -->|"Yes: Feedback Arc — send rejected draft + feedback"| ACTOR
    RETRY -->|"No: 3 attempts exhausted"| EXIT_MAX

    EXIT_OK --> LOG
    EXIT_MAX --> LOG
    EXIT_ERR --> LOG
    EXIT_OK --> UI
    EXIT_MAX --> UI
    EXIT_ERR --> UI
```

---

## Project Structure

```text
CV_Creator/
├── data/
│   ├── linkedin.txt            # Professional LinkedIn profile text (example profile)
│   └── summary.txt             # ~Half-page personal summary (example profile)
├── src/
│   ├── __init__.py             # Package overview
│   ├── config.py               # .env loading, default model names, paths, MAX_ATTEMPTS = 3
│   ├── schemas.py              # Pydantic models: Evaluation, ChatMessage, AttemptLog, RunLog
│   ├── context.py              # Background loaders, history normalization, Actor/Critic prompts
│   ├── actor.py                # Initial draft & feedback-driven revision calls to Gemini
│   ├── critic.py               # Independent Gemini evaluator + strict Pydantic validation
│   ├── orchestrator.py         # Bounded 3-attempt Actor–Critic loop & technical error handling
│   └── logger.py               # Writes UTF-8 JSON execution logs under logs/
├── tests/
│   └── run_scenarios.py        # Automated runner for all 5 required scenarios (+ offline check)
├── logs/                       # Generated JSON logs (mounted volume; logs/scenarios/ for test results)
├── app.py                      # Hebrew RTL Gradio chat UI (calls orchestrator.py)
├── .env.example                # Environment variable template (names only, no secrets)
├── .gitignore
├── .dockerignore               # Excludes host .venv, .env, .git, and logs from Docker builds
├── pyproject.toml              # Project metadata & dependencies for uv
├── requirements.txt            # Pip-compatible dependency list
├── Dockerfile                  # Container image definition (uv + Python 3.12)
├── docker-compose.yml          # Primary Docker Compose setup (Gradio UI, tests, volumes)
└── README.md
```

---

## Models & Runtime Configuration

> **Model Update Note:** `gemini-2.5-flash` (referenced in older slides) has been deprecated and is no longer supported by the Gemini API. This project uses **`gemini-3.8-flash`** (shown in Lecture 2, Slide 4) as the active default model for both the Actor and Critic.

| Component | Default Model | Temperature | Role Details |
| :--- | :--- | :---: | :--- |
| **Actor** | `gemini-3.8-flash` | `0.3` | Dedicated API call with persona & grounding System Prompt |
| **Critic** | `gemini-3.8-flash` | `0.0` | Dedicated API call with `System Evaluator` + JSON `Evaluation` schema |
| **Attempt Limit** | `MAX_ATTEMPTS = 3` | — | Includes the initial draft (`src/config.py`) |

You can independently switch either role to another active Gemini model (such as `gemini-3.5-flash-lite` or `gemini-4-hydrogen`) by setting `ACTOR_MODEL` or `CRITIC_MODEL` in your `.env` file—no code edits required.

---

## Prerequisites

- **Docker & Docker Compose** (primary way to run both the Gradio UI and the test scenarios—no local Python installation required).
- **Gemini API Key:** An active API key from Google AI Studio (`GEMINI_API_KEY` or `GOOGLE_API_KEY`).
- *(Optional, for non-Docker local runs)* **Python 3.12+** with [`uv`](https://docs.astral.sh/uv/) or `pip`.

---

## Step 1: Configure Environment Variables (`.env`)

Copy the example environment file and add your API key:

```bash
# Windows (PowerShell):
Copy-Item .env.example .env

# macOS / Linux:
# cp .env.example .env
```

Open `.env` and fill in your values:

```env
GEMINI_API_KEY=your_actual_gemini_api_key_here

# Optional overrides (leave blank to use defaults):
ACTOR_MODEL=gemini-3.8-flash
CRITIC_MODEL=gemini-3.8-flash
APP_PORT=7860
```

> **Security Reminder:** `.env` is excluded by both `.gitignore` and `.dockerignore`. Never commit real API keys, bake them into a Docker image, or expose them in screenshots.

### (Optional) Customize the Example Profile

To personalize the chatbot with your own background, edit:
- `data/linkedin.txt` — your professional LinkedIn profile text
- `data/summary.txt` — a ~half-page personal summary

Because `./data` is mounted as a volume in `docker-compose.yml`, edits to these text files take effect on restart without rebuilding the Docker image.

---

## Step 2: Run the Entire Project with Docker (Recommended)

Both the **Hebrew Gradio Chat UI** and the **5 automated test scenarios** run inside the Docker container managed by `docker-compose.yml`.

### 1. Start the Hebrew Gradio Chat UI

```bash
docker compose up --build
```

Once started, open `http://localhost:7860` (or the port set in `APP_PORT`) in your browser:
- **Main Chat Window:** Displays only your questions and the final approved answers (or safe stop messages if attempts are exhausted or a technical error occurs).
- **Separate Inspection Drawer:** Expand *"יומן בדיקה והערכה אחרון (נפרד מהיסטוריית השיחה)"* below the chat to review drafts, Critic decisions, and feedback without mixing them into the conversation history.
- **Persistent Logs:** Every turn is written directly to `./logs/` on your host machine via the mounted volume.

Stop the container with `Ctrl+C` or:

```bash
docker compose down
```

### 2. Run the 5 Required Test Scenarios in Docker

**Live run against Gemini API** (Scenarios 1–4 with `gemini-3.8-flash`, Scenario 5 with the mock Critic):

```bash
docker compose run --rm chat_app python tests/run_scenarios.py
```

All per-scenario JSON logs and the combined `summary.json` are saved directly to `./logs/scenarios/` on your host machine.

**Offline verification check in Docker (no API key required):**

```bash
docker compose run --rm chat_app python tests/run_scenarios.py --offline-check
```

---

## Alternative: Run Locally Without Docker

If you prefer running directly on your host machine without Docker:

### Install Dependencies

**Using `uv` (recommended):**
```bash
uv sync
```

**Or using `pip`:**
```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Launch UI & Tests Locally

```bash
# Start the Gradio chat UI (http://127.0.0.1:7860)
uv run python app.py

# Run all 5 scenarios against the live Gemini API
uv run python tests/run_scenarios.py

# Run offline verification (no API key required)
uv run python tests/run_scenarios.py --offline-check
```

---

## What the 5 Test Scenarios Verify

| # | Scenario | Mode | What It Verifies |
| :-: | :--- | :--- | :--- |
| **1** | Existing profile info | Live LLM (`gemini-3.8-flash`) | Approved answer grounded in `linkedin.txt` and `summary.txt` |
| **2** | Follow-up question (2 turns) | Live LLM (`gemini-3.8-flash`) | Conversation history is preserved so Turn 2 resolves references from Turn 1 |
| **3** | Missing information | Live LLM (`gemini-3.8-flash`) | Honest admission of missing facts (salary / Google) with zero hallucination |
| **4** | Rejection & revision | Controlled faulty Attempt 1 → Live LLM Critic & Actor | Critic catches invented facts (Stanford PhD / Google lead), Actor revises using feedback, Critic approves |
| **5** | Max attempts exhausted | Mock Critic (`mock_critic_control_flow_test`) | Runs exactly 3 rejected attempts, stops cleanly, logs all drafts, and returns the exhaustion message |

---

## Troubleshooting

- **`Missing API key` error:** Confirm `.env` exists in the project root and `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) is set with no surrounding quotes or extra spaces.
- **`Model not found` / deprecated model error:** Ensure `ACTOR_MODEL` and `CRITIC_MODEL` in `.env` are either blank (defaults to `gemini-3.8-flash`) or set to an active Gemini model such as `gemini-3.8-flash`, `gemini-3.5-flash-lite`, or `gemini-4-hydrogen`.
- **Port `7860` already in use:** Set `APP_PORT=7861` (or any free port) in `.env` and re-run `docker compose up`.
- **Docker build breaks on `.venv`:** Ensure `.dockerignore` is present so your host Windows `.venv` and `.env` are never copied into the Linux container.
- **`ModuleNotFoundError: No module named 'google'` (local non-Docker run):** Re-run `uv sync` (or `pip install -r requirements.txt`) to ensure `google-genai` is installed.
