# One image for the watcher, the dashboard and the API (compose project churnguard-local). libgomp1 is needed by
# xgboost. The project installs editable (uv's default), so REPO_ROOT is /app, where the compose mounts land.
FROM python:3.11.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 HOME=/tmp
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY README.md LICENSE ./
COPY src ./src
COPY dashboard ./dashboard
COPY .streamlit ./.streamlit
COPY db ./db
RUN uv sync --frozen --no-dev
