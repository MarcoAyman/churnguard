# ChurnGuard P0/P1 targets. Every Python command runs in the uv venv.
SHELL := /bin/bash
.DEFAULT_GOAL := help
UV ?= uv
CG = $(UV) run python -m churnguard
COMPOSE = docker compose --project-directory . --env-file .env -f infra/docker-compose.yml

.PHONY: help env sync up down migrate train data eda project status test test-golden test-scenarios pin-golden lint fmt reset-training-data

help:
	@echo "setup:    make env | sync | up | down | migrate"
	@echo "pipeline: make train [TUNE=1] | data | eda | project | status [RUN=<run_id>]"
	@echo "checks:   make test | test-golden | test-scenarios | pin-golden VERSION=v2.0.0 | lint | fmt"
	@echo "danger:   make reset-training-data (empties training_rows and feature_stats)"

env:
	@python3 infra/make_env.py

sync:
	$(UV) sync --frozen

up:
	@test -f .env || (echo "no .env: run make env first" && exit 1)
	mkdir -p mlartifacts
	$(COMPOSE) up -d --wait postgres
	$(CG) db migrate --database all
	$(COMPOSE) up -d --build --wait mlflow
	@echo "Postgres on 127.0.0.1:54101, MLflow on http://127.0.0.1:5000"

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

project:
	$(CG) run

status:
	$(CG) status $(RUN)

test:
	$(UV) run pytest

test-golden:
	$(UV) run pytest -m golden tests/golden -v

test-scenarios: ## P4 scenarios on the test DB (trains and promotes v2.0.0 there)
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
