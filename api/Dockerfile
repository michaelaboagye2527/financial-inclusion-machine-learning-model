
FROM python:3.14-slim

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Copy dependency configuration
COPY pyproject.toml uv.lock ./

# Install production dependencies only
ENV UV_COMPILE_BYTECODE=1
ENV UV_LINK_MODE=copy

RUN uv sync --locked --no-dev --no-install-project

# Copy application files
COPY api/ ./api/
COPY models/ ./models/
COPY training/ ./training/

# Activate the virtual environment
ENV PATH="/app/.venv/bin:$PATH"

# Expose FastAPI port
EXPOSE 8000

# Start FastAPI
CMD ["uvicorn", "api.backend:app", "--host", "0.0.0.0", "--port", "8000"]
