# Official Astral uv image with Python 3.12 on Debian Bookworm Slim
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

# Set the working directory inside the container
WORKDIR /app

# Configure uv and Gradio runtime environment variables
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    GRADIO_ANALYTICS_ENABLED="False" \
    GRADIO_SERVER_NAME="0.0.0.0" \
    GRADIO_SERVER_PORT="7860"

# Install Python dependencies first in a cached layer (rebuilt only when lock/toml change)
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-install-project --no-dev

# Copy the application code (.dockerignore excludes .venv, .env, .git, and logs)
COPY . /app

# Make sure the container's Linux virtual environment is first on PATH
ENV PATH="/app/.venv/bin:$PATH"

# Expose the default Gradio port
EXPOSE 7860

# Start the Hebrew Gradio chat application
CMD ["python", "app.py"]
