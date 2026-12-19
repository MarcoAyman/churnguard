# ChurnGuard targets. Every Python command runs in the uv venv; the stack is compose project churnguard-local.
SHELL := /bin/bash
.DEFAULT_GOAL := help
UV ?= uv
WEB_SRC := $(shell find web/src web/public web/index.html web/vite.config.ts web/tsconfig.json web/package.json -type f 2>/dev/null)
CG = $(UV) run python -m churnguard
COMPOSE = docker compose --project-directory . --env-file .env -f infra/docker-compose.yml
SCENARIO ?= steady

.PHONY: help env sync up down migrate train data eda project status test test-golden test-scenarios pin-golden lint fmt \
	reset-training-data watch dashboard api score promote simulate bootstrap e2e readme export web web-test web-check

help:
	@echo "setup:    make env | sync | up | down | migrate | bootstrap"
	@echo "pipeline: make train [TUNE=1] | data | eda | project [SCENARIO=steady] | status [RUN=<run_id>]"
	@echo "ops:      make simulate [SCENARIO=data_drift] | score FILE=<landed file> | promote VERSION=<version>"
	@echo "services: make watch | dashboard | api (from this checkout; make up runs them in containers)"
	@echo "web:      make web | web-test | web-check | export"
	@echo "checks:   make test | test-golden | test-scenarios | e2e | readme | pin-golden VERSION=v3.0.2 | lint | fmt"
	@echo "danger:   make reset-training-data (empties training_rows and feature_stats)"

env:
	@python3 infra/make_env.py

sync:
	$(UV) sync --frozen

up: ## start postgres, mlflow, watcher and the api, which serves the console (127.0.0.1 only)
	@test -f .env || (echo "no .env: run make env first" && exit 1)
	mkdir -p runs landing/incoming landing/requests landing/rejected landing/processed models/registry data/sim \
		data/raw mlartifacts
	$(COMPOSE) up -d --wait postgres
	$(CG) db migrate --database all
	$(COMPOSE) up -d --build --wait --remove-orphans
	@echo "Postgres 127.0.0.1:54101, MLflow http://127.0.0.1:5000, console and API http://127.0.0.1:8000"

down:
	$(COMPOSE) down

migrate:
	$(CG) db migrate --database all

train:
	$(CG) train $(if $(TUNE),--tune,)

data:
	$(CG) train --to 1

eda:
	$(CG) train --to 2

project: ## train, promote if none in production, simulate a month, score, monitor, report
	$(CG) run --promote-when-none --scenario $(SCENARIO); code=$$?; if [ $$code -eq 2 ]; then echo "completed with alerts (exit code 2)"; exit 0; fi; exit $$code

watch: ## run the watcher in this terminal (instead of the container)
	$(CG) watch

dashboard: web ## the console on http://127.0.0.1:8000 from this checkout: builds web/dist, then FastAPI serves it
	$(CG) serve-api

api: ## FastAPI on 127.0.0.1:8000 from this checkout (serves web/dist if built; make dashboard builds it first)
	$(CG) serve-api

score: ## score one landed file: make score FILE=landing/incoming/customers_2027-01-19.csv
	$(CG) score $(FILE); code=$$?; if [ $$code -eq 2 ]; then echo "completed with alerts (exit code 2)"; exit 0; fi; exit $$code

promote: ## make promote VERSION=v3.0.2
	$(CG) promote $(VERSION)

simulate: ## next simulated month into landing/incoming: make simulate SCENARIO=data_drift
	$(CG) simulate --scenario $(SCENARIO)

bootstrap: ## first start: stack, migrations, data, Run project
	$(MAKE) up migrate data project

e2e: ## end-to-end test on the running stack (main DB)
	$(UV) run pytest -m e2e -s -v tests/e2e

readme: ## regenerate docs/results/latest.json and the README numbers block from real runs
	$(CG) report-numbers --write

export: ## the console's static snapshot -> web/public/data/ (committed); run make readme first
	$(CG) export

web/node_modules/.package-lock.json: web/package-lock.json
	cd web && npm ci

web/dist/index.html: web/node_modules/.package-lock.json $(WEB_SRC)
	cd web && npm run build

web: web/dist/index.html ## build the console's web app into web/dist (only when its sources changed)

web-test: web/node_modules/.package-lock.json ## as in CI: tsc, vitest and the vite build
	cd web && npx tsc --noEmit && npx vitest run && npx vite build

web-check: web/node_modules/.package-lock.json ## Playwright on the static build at 1440x900 and 390x844: no console errors, no sideways scroll
	cd web && npx playwright install chromium && npx playwright test

status:
	$(CG) status $(RUN)

test:
	$(UV) run pytest

test-golden:
	$(UV) run pytest -m golden tests/golden -v

test-scenarios: ## P4 scenarios on the test DB (trains and promotes v3.0.2 there)
	$(UV) run pytest -m scenario -s -v tests/scenarios

pin-golden:
	$(CG) pin-golden $(VERSION)

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

fmt:
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

reset-training-data:
	$(CG) db reset-training-data --yes
