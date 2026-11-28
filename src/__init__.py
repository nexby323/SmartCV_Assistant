"""
Core backend package for the Personal CV Chat with an Actor-Critic loop.

Each module has one clear responsibility:
- config.py:       Environment variables, model names, file paths, and loop limits.
- schemas.py:      Pydantic data models (Evaluation, AttemptLog, RunLog, ChatMessage).
- context.py:      Loads background profile files and builds Actor/Critic prompts.
- actor.py:        Calls the LLM to generate initial drafts and revised answers.
- critic.py:       Calls the LLM to evaluate drafts and validates the Evaluation schema.
- orchestrator.py: Coordinates the Actor-Critic loop (up to 3 attempts) and error handling.
- logger.py:       Writes structured per-question JSON execution logs to logs/.
"""
