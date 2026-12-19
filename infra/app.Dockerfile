# One image for the watcher and the API, which also serves the console (compose project churnguard-local).
# Stage 1 builds the console's web app with Node, so `make up` needs no Node on the host. Stage 2 is the Python
# app: libgomp1 is needed by xgboost; the project installs editable (uv's default), so REPO_ROOT is /app, where the
# compose mounts land and where the API finds web/dist.
FROM node:24.13.0-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/index.html web/vite.config.ts web/tsconfig.json ./
COPY web/public ./public
COPY web/src ./src
RUN npm run build

FROM python:3.11.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 HOME=/tmp
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY README.md LICENSE ./
COPY src ./src
COPY db ./db
RUN uv sync --frozen --no-dev
COPY --from=web /web/dist ./web/dist
