# ─── Stage 1: Builder ────────────────────────────────────────────────────────
# Full build environment: compilers, headers, uv, all Python deps
FROM python:3.11-slim AS builder

# Python env flags
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    # Tell uv to install into a known path we can copy later
    UV_PROJECT_ENVIRONMENT=/app/.venv

# Build-time system deps (compilers needed for psycopg2, tiktoken, etc.)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy uv binary from the official Astral image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Copy dependency manifests first for layer caching
COPY pyproject.toml README.md ./
COPY uv.lock* ./

# Install all dependencies into /app/.venv  (no project itself yet)
RUN uv sync --frozen --no-install-project --no-dev

# Copy source and do final project install
COPY . .
RUN uv sync --frozen --no-dev


# ─── Stage 2: Runtime ────────────────────────────────────────────────────────
# Slim runtime image — no compilers, no build cache, no uv
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    # Point PATH to the venv so `python` and scripts work directly
    PATH="/app/.venv/bin:$PATH"

# Only runtime system libs (libpq for psycopg2, libgomp for sentence-transformers)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy only the built venv and application source from the builder
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/app ./app
COPY --from=builder /app/alembic ./alembic
COPY --from=builder /app/alembic.ini ./
COPY --from=builder /app/pyproject.toml ./
COPY --from=builder /app/README.md ./

# ── Playwright: skip installing browser binaries unless you need them ─────────
# If your app USES playwright for scraping, uncomment the two lines below.
# The browsers add ~700 MB–1.5 GB; install only what you need.
# RUN playwright install chromium --with-deps
# ENV PLAYWRIGHT_BROWSERS_PATH=/ms-playwright

# Expose the API port
EXPOSE 8000

# Run via the venv's uvicorn directly (no uv needed at runtime)
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]