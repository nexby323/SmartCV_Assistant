# Standart image for UV projects by docker
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
# Working on the /app directory in the image 
WORKDIR /app
# Set the enviroment variables for the UV and GRADIO configurations
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    GRADIO_SERVER_NAME="0.0.0.0" \
    GRADIO_SERVER_PORT="7860"

# Install dependencies first (cached layer to speed up build)
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-install-project --no-dev

# Copy project source and sync
COPY . /app
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

ENV PATH="/app/.venv/bin:$PATH"

# The port that used here 
EXPOSE 7860
# Run the main application 
CMD ["python", "app.py"]