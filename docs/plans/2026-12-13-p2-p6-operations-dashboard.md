# ChurnGuard P2 to P6 (operations, monitoring, reporting, dashboard, end to end) Implementation Plan

> **Historical plan (2026-12-13).** Its numbers (2,077 customers, 1,453 / 312 / 312 split, v2.0.0) predate v3.0.0. Since 2026-12-16 the stage 1 family rule keeps 1,471 customers (1,029 / 221 / 221); current numbers are in README.md and docs/results/latest.json.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build everything after training on top of the P0+P1 core: the remaining migrations and the Pandera contract, landing and quarantine, the request-file watcher with the stale-run reaper, `stage6-batch_scoring`, `stage7-monitoring`, `stage8-reporting`, the aging-population simulator, the FastAPI `/predict` + `/health`, the Streamlit Dashboard and Pipeline run pages (real run outputs only), `make project` end to end, and a README whose numbers are generated from run outputs.

**Architecture:** Same package and rules as P0+P1. Stages 6 to 8 are packages `stages/stage6_batch_scoring/` to `stages/stage8_reporting/` with `stage.py::run(ctx)`, driven by the P1 runner, which this plan generalises from "training only" to the three run kinds (`run_training`, `run_scoring`, `run_project`, `run_next_month`). A run is still one `batch_runs` row plus `runs/<run_id>/<stage>/manifest.json`. The dashboard reads only `batch_runs`, `pipeline_events`, the tables and views (read role) and the stage files whose sha256 matches their manifest.

**Tech Stack:** everything pinned in P0+P1, plus `pandera==0.36.0`, `streamlit==1.68.0`, `fastapi==0.168.0`, `uvicorn==0.40.0`, `httpx==0.28.1` (TestClient). Docker: one app image `python:3.11.11-slim` + `uv 0.13.7` for the watcher, dashboard and api services.

---

## 0. Read this first (every implementer)

### 0.1 Where things are

| What | Path |
|---|---|
| Repo (work here) | `/home/marco-hanna/Desktop/Gmail/KnowledgeBase/project/churnguard/churnguard/` (branch `restructure-local`) |
| The P0+P1 plan (its sections 0 and 1 apply here unchanged) | `docs/plans/2026-12-13-p0-p1-training-pipeline.md` |
| Authoritative design | `../STAGE_PIPELINE_PLAN.md` (wins on conflict: 5.6 to 5.8 stage contracts, 6 manifest and events, 7 Pipeline run page, 8 CLI, 11 cuts), `../RESTRUCTURE_PLAN.md` (5 database, 6 monitoring and 6.7 simulator, 7 dashboard tabs, 10.1 P2 to P6) |
| Engine to port (read only) | `../agentic_rebuild/app/engine/ml/churnguard_ml/` (`AGENTIC/` below). Only `explain/reasons.py` lines 17-151 and `drift/psi.py` lines 94-97 are ported here |

**Precondition:** P0+P1 is finished: `make test` green, `make train` built v2.0.0, `tests/golden/v2.0.0/metrics.json` is committed (P1 Task C12). This plan imports only these P1 interfaces, exactly as P1 defines them: `core/stages.py` (`STAGES`, `RUN_KINDS`, `get_stage`, `stages_for`), `core/paths.py` (`Paths`, `REPO_ROOT`, `make_run_id`), `core/config.py` (`Settings`, `load_settings`, `ModelConfig`, `load_model_config`, `deep_merge`, `SettingsError`, `ConfigError`), `core/db.py` (`connect`, `PgRunStore`, `RunLocked`, `DatabaseUnavailable`, `apply_migrations`, `truncate_all`, `PROJECT_TABLES`), `core/manifest.py` (`Manifest`, `read_manifest`, `file_entry`, `db_entry`, `to_jsonable`), `core/events.py` (`Event`, `EventWriter`, `PgEventSink`, `MemoryEventSink`), `core/render.py` (`TerminalRenderer`, `summary_lines`, `blocked_lines`, `fmt_int`, `fmt_shape`, `fmt_duration`, `STATE_LABEL`), `core/runner.py` (`StageContext`, `RunOptions`, `RunResult`, `StageFailed`, `run_training`, `_run_stage`, `load_stage_module`, `code_info`, `EXIT_*`), `core/hashing.py` (`sha256_file`, `sha256_json`), `core/contract/customers.py` (`INPUT_COLUMNS`, `TEXT_ALLOWED`, `RANGES`, `INTEGER_COLUMNS`, `NULLABLE`), `core/training_rows.py` (`load_frame`), `stages/stage3_feature_engineering/bundle.py` (`FeatureBundle`), and the `training_run_factory` fixture.

### 0.2 Hard rules (P1 section 0.2 applies; these are added)

1. Never open, print or `cat` a `.env` file. Never touch `/home/marco-hanna/Downloads/starting SAAS/`. Never push. Every commit message ends with the line `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Plain English, no em dashes.
2. **Real outputs only in the dashboard.** No mock, demo, sample, fake or seeded rows anywhere under `dashboard/`. Every number on screen comes from a manifest, a stage file (only when its sha256 matches the manifest), a DB table or a view. Numeric literals other than `0` and `1` live only in `dashboard/layout.py` (UI geometry and timers). Task F1 adds the test that enforces this; it runs on every `make test`.
3. Tiers are computed only by SQL `tier_of()`. Python never assigns HIGH, MEDIUM or LOW.
4. Monitoring bands live only in `config/pipeline.yaml`. The DDL holds none.
5. A stage still imports only from `core/` and earlier stages. `core/` imports no stage and no `simulator`. The API, the watcher and the dashboard may import stage helpers.
6. Row-level data is never committed (no landed CSV, no predictions export). Aggregates in `docs/results/latest.json` are fine (Task F10).

### 0.3 Where the design docs conflict, and what this plan does

| # | Conflict | This plan |
|---|---|---|
| 1 | P1 `core/stages.py` (and its test) pins the stage 8 step `campaign_sizes` and the file `campaign_sizes.csv`; cut 3 removes the campaign-size panel | Step and file stay (STAGE 11 cut 3 says the file stays); no dashboard panel |
| 2 | 6.3 says unseen levels such as "BNPL" are not quarantined, but `customers.preferred_payment_mode` is the `payment_mode` enum and the contract checks allowed values | BNPL rows are quarantined. Stage 6 counts unseen levels on the received file before quarantine (`contract_report.json`), so data_drift still raises A5 (unseen) and A3 (quarantine rate) |
| 3 | 7.8 check 4 allows inputs outside the run only under `data/raw/`, `landing/`, `models/registry/` or a table, but 5.8 lists `config/offers.yaml` as a stage 8 input | `config/` is an allowed input prefix; so is `tests/golden/` (stage 5's golden check file), if P1 records it as an input |
| 4 | 8.1 dropped A's `--promote`; the brief asks `make project` to train, promote, simulate, score | `run --promote-when-none` promotes this run's staging model only when nothing is in production; the dashboard never passes it |
| 5 | `monitor_results` UQ (batch_run_id, monitor, subject, metric) breaks when one labels run grades two cohorts | `UNIQUE NULLS NOT DISTINCT (batch_run_id, monitor, subject, metric, cohort_batch_run_id)` |
| 6 | 6.6 calls an alert "an alert event", but the P1 `pipeline_events.kind` CHECK allows only stage_start, step, stage_end | Alerts are `step` events with step `alert` (stage 7) or `validate` / `validate_outcomes` (A2); level warn or critical |
| 7 | 5.8 step 6 "close the run" vs P1, where the runner closes `batch_runs` | The runner closes the run; stage 8 `finish` reports the exit code |
| 8 | 5.6 eligibility selects "active, scoreable customers" but G7 says only landed customers are scored | The eligibility SQL also filters `last_seen_run_id = this run` |
| 9 | Master P3 puts the flagged-share reference in `pipeline.yaml`; STAGE 2.4 says no fact has two homes | Reference values are read from `model_versions.metrics` (`val_scoreable`, `test_scoreable`); `pipeline.yaml` holds only bands and cites the measured values in comments |
| 10 | A watcher-start reap has no run of its own, but `pipeline_events` needs `batch_run_id` or `model_version_id` | The reap event is written on the reaped run with `seq = max(seq) + 1` |
| 11 | 7.4 watcher mounts omit `data/sim/` (simulator state) and `tests/golden/` (stage 5 golden check) | Both added |
| 12 | P1 `tests/db/test_migrations.py::test_p1_tables_exist` pins exactly 5 tables | Updated to the 10 tables in Task D1 |
| 13 | 5.4 "promote writes two registry events" with no production model to archive | Always two events (archive step, then promote step) |
| 14 | 6.7 data_drift also says "leavers replaced faster" and "next month precision down" | Not built: data_drift changes only the drop file, which is what the 10.1 P4 acceptance checks |
| 15 | 5.4 `rollback_model` | Cut (cut 2: rollback demo) |
| 16 | Master 7.1 "the dashboard does not recompute metrics" vs cohort AUC and Brier need Python | Stage 7 computes them and stores them in `monitor_results`; the dashboard reads them |
| 17 | The master plan's "one customer through the model" panel | Not in this plan's dashboard scope (brief lists the four tabs and the Pipeline run page); the Lineage lookup stays |

### 0.4 Pinned numbers this plan asserts (from P1 section 0.4)

Test split 312 rows: 50 tenure-0, 262 scoreable, 25 scoreable churners. v2.0.0 threshold `0.25968611240386963`, medium floor `0.10968611240386963`. `val_scoreable`: flagged share `0.13307984790874525`, mean probability `0.13002032041549683`. `test_scoreable`: recall `0.72`, precision `0.5`, 36 flagged. Train medians: tenure 8, order_count 1. Everything else (scenario PSI values, cohort sizes) is **measured** in Task E11 and written into `config/pipeline.yaml` comments and the README block, never typed by hand.

### 0.5 Test markers (P1 section 0.6 plus three)

| Marker | Needs | Default |
|---|---|---|
| `db`, `data`, `mlflow`, `golden` | as P1 | as P1 |
| `scenario` | db + data; trains and promotes in the test DB | deselected; `make test-scenarios` |
| `e2e` | the full stack from `make up` on the main DB | deselected; `make e2e` |
| `slow` | db + data; subprocess watcher | runs in `make test` (about 40 s) |

`pyproject.toml` `addopts` becomes `-ra -m 'not golden and not scenario and not e2e'` (Task D3).

---

## 1. File map

```
config/pipeline.yaml                         stage6..8 sections + simulator (D3, bands measured in E11)
config/offers.yaml                           retention rules R01..R99 (E6)
db/migrations/0004_operations_tables.sql     enums, tier_of, 5 tables (D1)
db/migrations/0005_operations_triggers_and_promote.sql   insert-only, updated_at, promote_model (D1)
db/migrations/0006_operations_views.sql      6 views (D2)
db/migrations/0007_operations_grants.sql     grants for the 5 tables and 6 views (D2)
src/churnguard/core/paths.py                 + landing, sim, pipeline/offers config, from_env (D3)
src/churnguard/core/config.py                + load_pipeline_config (D3), load_settings(need=) (E12)
src/churnguard/core/stages.py                + KIND_STEPS, steps_for (D3)
src/churnguard/core/db.py                    PROJECT_TABLES += 5 tables (D1)
src/churnguard/core/contract/customers_schema.py   Pandera contract, to_canonical, validate_customers (D4)
src/churnguard/core/contract/outcomes.py     outcomes contract (E4)
src/churnguard/core/landing.py               names, order, moves, duplicate check (D5)
src/churnguard/core/requests.py              request file: submit, validate, claim (D6)
src/churnguard/core/runner.py                _execute, run_scoring, run_project, run_next_month (D7, E10)
src/churnguard/core/registry.py              production_row, promote (D8)
src/churnguard/core/offers.py                offers.yaml engine (E6)
src/churnguard/core/stage_view.py            StageView, pane states, handoff and path checks (F2)
src/churnguard/core/results.py               README numbers from real outputs (F10)
src/churnguard/watch.py                      Watcher: reaper, request claim, landed files (D9)
src/churnguard/stages/stage6_batch_scoring/  __init__, model_loader, reasons, scorer, store, stage (D10-D13)
src/churnguard/stages/stage7_monitoring/     __init__, bands, drift, schema_drift, prediction_drift, alerts,
                                             labels, performance, store, stage (E1-E5)
src/churnguard/stages/stage8_reporting/      __init__, lists, report, stage (E7-E8)
src/churnguard/simulator/                    __init__, population, scenarios, drops (E9-E10)
src/churnguard/api/                          __init__, main (E12)
src/churnguard/cli.py                        + score, promote, watch, simulate, serve-api, report-numbers (D8, D9, D13, E10, E12, F10)
dashboard/                                   __init__, app.py, layout.py, logic.py, queries.py,
                                             pages/{dashboard, pipeline_run}.py, tabs/{sales, ml, eda, database}.py,
                                             components/{stage_view, last_training}.py (F1-F7)
infra/app.Dockerfile, infra/docker-compose.yml (watcher, dashboard, api) (F8)
Makefile, README.md, docs/results/latest.json (F8-F10)
tests/ops_helpers.py                         model row, runs, landed files from the test split (D1, D13)
tests/conftest.py                            + promoted_model fixture (D13), project_runs fixture (F5)
tests/db/test_operations_schema.py, test_views.py (D1, D2)
tests/core/test_pipeline_config.py, test_customers_schema.py, test_landing.py, test_requests.py,
            test_runner_kinds.py, test_registry.py, test_offers.py, test_stage_view.py, test_results.py
tests/watch/test_watch.py, test_reaper_kill.py (D9)
tests/stage6_batch_scoring/ ... stage8_reporting/, tests/simulator/, tests/api/ (D, E)
tests/scenarios/test_scenarios.py (E11), tests/dashboard/ (F), tests/e2e/test_e2e.py (F9)
```

---

## Chunk D: P2 (database, contract, landing, requests, watcher, reaper) and stage6-batch_scoring

### Task D1: Migrations 0004 and 0005 (tables, tier_of, triggers, promote_model)

**Files:**
- Create: `db/migrations/0004_operations_tables.sql`, `db/migrations/0005_operations_triggers_and_promote.sql`, `tests/ops_helpers.py`, `tests/db/test_operations_schema.py`
- Modify: `src/churnguard/core/db.py` (`PROJECT_TABLES`), `tests/db/test_migrations.py` (`test_p1_tables_exist`)

- [ ] **Step 1: Write `tests/ops_helpers.py`**

```python
"""Helpers for operations tests: a valid model_versions row, a run row, a customer row."""
from __future__ import annotations

import json
from datetime import date

H64 = "a" * 64


def insert_model_version(conn, version: str = "v9.0.0", *, stage: str = "staging", threshold: float = 0.3,
                         medium_floor: float = 0.15, gates_passed: bool = True) -> int:
    """A complete model_versions row (the caller rolls back). Production rows get promoted_at, and any current
    production model (v2.0.0 from the promoted_model fixture) is archived first, inside the same transaction."""
    promoted = "now()" if stage == "production" else "NULL"
    if stage == "production":
        conn.execute("UPDATE model_versions SET stage = 'archived', archived_at = now() WHERE stage = 'production'")
    return conn.execute(
        "INSERT INTO model_versions (version, stage, algorithm, artifact_dir, manifest_sha256, model_sha256, "
        "bundle_sha256, reference_profile_sha256, feature_set_sha256, decision_threshold, threshold_method, "
        "medium_floor, cost_fn_eur, cost_fp_eur, metrics, gate_results, gates_passed, params, train_rows, val_rows, "
        f"test_rows, data_source_sha256, trained_at, promoted_at) VALUES (%s, %s::model_stage, 'xgboost', "
        "%s, %s, %s, %s, %s, %s, %s, 'recall_target_and_precision_floor', %s, 150, 15, %s, '{}', %s, '{}', "
        f"1, 1, 1, %s, now(), {promoted}) RETURNING model_version_id",
        (version, stage, f"models/registry/{version}", H64, H64, H64, H64, H64, threshold, medium_floor,
         json.dumps({"val_scoreable": {"n_samples": 263, "flagged": 35},
                     "test_scoreable": {"recall": 0.72, "precision": 0.5}}), gates_passed, H64),
    ).fetchone()[0]


def insert_run(conn, run_type: str = "scoring", status: str = "completed") -> str:
    done = "now()" if status != "running" else "NULL"
    return str(conn.execute(
        f"INSERT INTO batch_runs (run_type, triggered_by, status, completed_at) VALUES (%s::run_type, 'manual', "
        f"%s::run_status, {done}) RETURNING batch_run_id", (run_type, status),
    ).fetchone()[0])


def insert_customer(conn, customer_id: str, run_id: str, *, tenure: float = 5.0, order_count: int = 2,
                    as_of: date = date(2027, 1, 19)) -> None:
    conn.execute(
        "INSERT INTO customers (customer_id, gender, city_tier, marital_status, preferred_payment_mode, "
        "preferred_login_device, preferred_order_cat, tenure_months, order_count, number_of_address, "
        "number_of_device_registered, cashback_amount, satisfaction_score, complain, features_as_of, "
        "first_seen_run_id, last_seen_run_id) VALUES (%s, 'Male', 1, 'Single', 'UPI', 'Computer', 'Fashion', %s, %s, "
        "2, 3, 150.25, 3, false, %s, %s, %s)",
        (customer_id, tenure, order_count, as_of, run_id, run_id),
    )
```

- [ ] **Step 2: Write the failing test `tests/db/test_operations_schema.py`**

```python
from datetime import date

import psycopg
import pytest
from ops_helpers import insert_customer, insert_model_version, insert_run

from churnguard.core.db import connect

pytestmark = pytest.mark.db


def _prediction(conn, run_id, customer_id, mv_id, p, threshold=0.3, floor=0.15):
    return conn.execute(
        "INSERT INTO predictions (batch_run_id, customer_id, model_version_id, as_of_date, churn_probability, "
        "threshold_used, medium_floor_used, shap_top_reasons, features_snapshot) VALUES (%s, %s, %s, %s, %s, %s, "
        "%s, '[]', '{}') RETURNING prediction_id, risk_tier::text, churn_label",
        (run_id, customer_id, mv_id, date(2027, 1, 19), p, threshold, floor),
    ).fetchone()


@pytest.mark.parametrize("p,tier", [(0.3, "HIGH"), (0.299, "MEDIUM"), (0.15, "MEDIUM"), (0.1499, "LOW")])
def test_tier_of_is_the_only_tier_rule(settings, test_db, p, tier):
    with connect(settings, "admin", test_db) as conn:
        assert conn.execute("SELECT tier_of(%s, 0.3, 0.15)::text", (p,)).fetchone()[0] == tier


def test_prediction_tier_and_label_are_generated(settings, test_db):
    with connect(settings, "admin", test_db) as conn:
        mv = insert_model_version(conn)
        run = insert_run(conn)
        insert_customer(conn, "C-1", run)
        insert_customer(conn, "C-2", run)
        assert _prediction(conn, run, "C-1", mv, 0.3)[1:] == ("HIGH", True)
        assert _prediction(conn, run, "C-2", mv, 0.2)[1:] == ("MEDIUM", False)
        conn.rollback()


def test_a_prediction_must_use_its_models_thresholds(settings, test_db):
    with connect(settings, "admin", test_db) as conn:
        mv = insert_model_version(conn)
        run = insert_run(conn)
        insert_customer(conn, "C-1", run)
        with pytest.raises(psycopg.errors.ForeignKeyViolation):
            _prediction(conn, run, "C-1", mv, 0.5, threshold=0.31)
        conn.rollback()


@pytest.mark.parametrize("table_sql", ["UPDATE predictions SET churn_probability = 0.9",
                                       "DELETE FROM predictions"])
def test_predictions_are_insert_only(settings, test_db, table_sql):
    with connect(settings, "admin", test_db) as conn:
        mv = insert_model_version(conn)
        run = insert_run(conn)
        insert_customer(conn, "C-1", run)
        _prediction(conn, run, "C-1", mv, 0.4)
        with pytest.raises(psycopg.errors.RaiseException, match="insert-only"):
            conn.execute(table_sql)
        conn.rollback()


def test_overlapping_outcome_windows_are_refused_and_skippable(settings, test_db):
    sql = ("INSERT INTO customer_outcomes (customer_id, window_start, window_end, churned, source, observed_at, "
           "labels_batch_run_id) VALUES ('C-1', %s, %s, false, 'simulated', now(), %s)")
    with connect(settings, "admin", test_db) as conn:
        run = insert_run(conn, "labels")
        insert_customer(conn, "C-1", run)
        conn.execute(sql, (date(2027, 1, 19), date(2027, 2, 18), run))
        cur = conn.execute(sql + " ON CONFLICT DO NOTHING", (date(2027, 2, 8), date(2027, 3, 10), run))
        assert cur.rowcount == 0
        with pytest.raises(psycopg.errors.ExclusionViolation):
            conn.execute(sql, (date(2027, 2, 8), date(2027, 3, 10), run))
        conn.rollback()


def test_customer_rules(settings, test_db):
    with connect(settings, "admin", test_db) as conn:
        run = insert_run(conn)
        insert_customer(conn, "C-0", run, tenure=0.0)
        insert_customer(conn, "C-5", run, tenure=5.0)
        rows = dict(conn.execute("SELECT customer_id, is_scoreable FROM customers").fetchall())
        assert rows == {"C-0": False, "C-5": True}
        with pytest.raises(psycopg.errors.CheckViolation):
            insert_customer(conn, "bad id!", run)
        conn.rollback()


def test_promote_model_archives_the_old_one_and_writes_two_events(settings, test_db):
    with connect(settings, "admin", test_db) as conn:
        insert_model_version(conn, "v9.0.0", stage="production")
        new_id = insert_model_version(conn, "v9.1.0", threshold=0.31, medium_floor=0.16)
        assert conn.execute("SELECT promote_model('v9.1.0', 'pytest', 'test')").fetchone()[0] == new_id
        stages = dict(conn.execute("SELECT version, stage::text FROM model_versions WHERE version LIKE 'v9.%'"))
        assert stages == {"v9.0.0": "archived", "v9.1.0": "production"}
        events = conn.execute("SELECT step, stage, message FROM pipeline_events WHERE step = 'registry' "
                              "ORDER BY event_id DESC LIMIT 2").fetchall()
        assert [e[2] for e in events][::-1] == ["v9.0.0 production -> archived (replaced by v9.1.0)",
                                                "v9.1.0 staging -> production"]
        assert all(e[1] is None for e in events)
        conn.rollback()


def test_a_second_production_model_is_refused(settings, test_db):
    with connect(settings, "admin", test_db) as conn:
        insert_model_version(conn, "v9.0.0", stage="production")
        insert_model_version(conn, "v9.1.0", threshold=0.31, medium_floor=0.16)
        with pytest.raises(psycopg.errors.UniqueViolation):
            conn.execute("UPDATE model_versions SET stage = 'production', promoted_at = now() "
                         "WHERE version = 'v9.1.0'")
        conn.rollback()


def test_only_a_staging_model_can_be_promoted(settings, test_db):
    with connect(settings, "admin", test_db) as conn:
        insert_model_version(conn, "v9.0.0", stage="rejected", gates_passed=False)
        with pytest.raises(psycopg.errors.RaiseException, match="only a staging model"):
            conn.execute("SELECT promote_model('v9.0.0', 'pytest', 'test')")
        conn.rollback()
```

- [ ] **Step 3: Run it to see it fail**

Run: `uv run pytest tests/db/test_operations_schema.py -v`
Expected: FAIL, `function tier_of(...) does not exist` and `relation "customers" does not exist`.

- [ ] **Step 4: Write `db/migrations/0004_operations_tables.sql`**

```sql
-- 0004: operations enums, tier_of() and the five operations tables (RESTRUCTURE_PLAN.md 5.2-5.5,
-- STAGE_PIPELINE_PLAN.md 10.1). Append-only. No monitoring threshold lives in the DDL (5.1).
CREATE EXTENSION IF NOT EXISTS btree_gist;

CREATE TYPE risk_tier AS ENUM ('HIGH', 'MEDIUM', 'LOW', 'ONBOARDING');
CREATE TYPE monitor_kind AS ENUM ('data_drift', 'schema_drift', 'prediction_drift', 'performance');
CREATE TYPE monitor_status AS ENUM ('none', 'warning', 'critical', 'insufficient_data');
CREATE TYPE outcome_source AS ENUM ('simulated', 'observed', 'manual');

-- The only place a tier is computed: HIGH from the threshold, MEDIUM from the floor, else LOW.
CREATE FUNCTION tier_of(p double precision, threshold double precision, medium_floor double precision)
RETURNS risk_tier LANGUAGE sql IMMUTABLE STRICT PARALLEL SAFE AS $$
    SELECT CASE WHEN p >= threshold THEN 'HIGH'::risk_tier
                WHEN p >= medium_floor THEN 'MEDIUM'::risk_tier
                ELSE 'LOW'::risk_tier END
$$;

-- 3. customers: who the customer is and their latest state. Upserted by stage 6, deactivated by stage 7.
CREATE TABLE customers (
    customer_id                      text           PRIMARY KEY CHECK (customer_id ~ '^[A-Za-z0-9_-]{1,40}$'),
    gender                           gender         NOT NULL,
    city_tier                        smallint       NOT NULL CHECK (city_tier BETWEEN 1 AND 3),
    marital_status                   marital_status NOT NULL,
    preferred_payment_mode           payment_mode   NOT NULL,
    preferred_login_device           login_device   NOT NULL,
    preferred_order_cat              order_category NOT NULL,
    tenure_months                    numeric(5,1)   NOT NULL CHECK (tenure_months >= 0),
    order_count                      smallint       NOT NULL CHECK (order_count >= 0),
    day_since_last_order             smallint       CHECK (day_since_last_order >= 0),
    hour_spend_on_app                numeric(4,1)   CHECK (hour_spend_on_app BETWEEN 0 AND 24),
    number_of_address                smallint       NOT NULL CHECK (number_of_address >= 1),
    number_of_device_registered      smallint       NOT NULL CHECK (number_of_device_registered >= 1),
    coupon_used                      smallint       CHECK (coupon_used >= 0),
    cashback_amount                  numeric(10,2)  NOT NULL CHECK (cashback_amount >= 0),
    order_amount_hike_from_last_year numeric(6,2),
    warehouse_to_home                numeric(6,1)   CHECK (warehouse_to_home > 0),
    satisfaction_score               smallint       NOT NULL CHECK (satisfaction_score BETWEEN 1 AND 5),
    complain                         boolean        NOT NULL,
    features_as_of                   date           NOT NULL,
    is_scoreable                     boolean        GENERATED ALWAYS AS (tenure_months >= 1 AND order_count >= 1) STORED,
    is_active                        boolean        NOT NULL DEFAULT true,
    deactivated_at                   timestamptz,
    first_seen_run_id                uuid           NOT NULL REFERENCES batch_runs,
    last_seen_run_id                 uuid           NOT NULL REFERENCES batch_runs,
    created_at                       timestamptz    NOT NULL DEFAULT now(),
    updated_at                       timestamptz    NOT NULL DEFAULT now(),
    CHECK (is_active = (deactivated_at IS NULL))
);
CREATE INDEX customers_scoreable_active ON customers (is_scoreable) WHERE is_active;
CREATE INDEX customers_last_seen ON customers (last_seen_run_id);

-- 5. quarantine_rows: rows the contract refused. Insert-only.
CREATE TABLE quarantine_rows (
    quarantine_id  bigint      GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    batch_run_id   uuid        NOT NULL REFERENCES batch_runs,
    row_number     integer     NOT NULL CHECK (row_number >= 2),
    customer_id    text,
    raw_record     jsonb       NOT NULL,
    failed_checks  jsonb       NOT NULL CHECK (jsonb_typeof(failed_checks) = 'array'
                                               AND jsonb_array_length(failed_checks) > 0),
    quarantined_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX quarantine_rows_run ON quarantine_rows (batch_run_id);

-- 6. predictions: every score ever made. Insert-only; tier and label generated; thresholds pinned to the model.
CREATE TABLE predictions (
    prediction_id     bigint           GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    batch_run_id      uuid             NOT NULL REFERENCES batch_runs,
    customer_id       text             NOT NULL REFERENCES customers,
    model_version_id  integer          NOT NULL,
    as_of_date        date             NOT NULL,
    churn_probability double precision NOT NULL CHECK (churn_probability BETWEEN 0 AND 1),
    threshold_used    double precision NOT NULL,
    medium_floor_used double precision NOT NULL,
    churn_label       boolean          GENERATED ALWAYS AS (churn_probability >= threshold_used) STORED,
    risk_tier         risk_tier        GENERATED ALWAYS AS (tier_of(churn_probability, threshold_used,
                                                                    medium_floor_used)) STORED,
    shap_top_reasons  jsonb            NOT NULL CHECK (jsonb_typeof(shap_top_reasons) = 'array'
                                                       AND jsonb_array_length(shap_top_reasons) <= 3),
    features_snapshot jsonb            NOT NULL CHECK (jsonb_typeof(features_snapshot) = 'object'),
    predicted_at      timestamptz      NOT NULL DEFAULT now(),
    UNIQUE (batch_run_id, customer_id),
    FOREIGN KEY (model_version_id, threshold_used, medium_floor_used)
        REFERENCES model_versions (model_version_id, decision_threshold, medium_floor)
);
CREATE INDEX predictions_customer_asof ON predictions (customer_id, as_of_date DESC);
CREATE INDEX predictions_run ON predictions (batch_run_id);

-- 7. customer_outcomes: ground truth per closed 30-day window. Insert-only; windows never overlap.
CREATE TABLE customer_outcomes (
    outcome_id          bigint         GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    customer_id         text           NOT NULL REFERENCES customers,
    prediction_id       bigint         UNIQUE REFERENCES predictions,
    window_start        date           NOT NULL,
    window_end          date           NOT NULL,
    churned             boolean        NOT NULL,
    churn_date          date,
    source              outcome_source NOT NULL,
    observed_at         timestamptz    NOT NULL,
    labels_batch_run_id uuid           NOT NULL REFERENCES batch_runs,
    CHECK (window_end > window_start),
    CHECK (churned = (churn_date IS NOT NULL)),
    EXCLUDE USING gist (customer_id WITH =, daterange(window_start, window_end, '[)') WITH &&)
);
CREATE INDEX customer_outcomes_customer ON customer_outcomes (customer_id, window_start DESC);

-- 9. monitor_results: one row per monitored number. Insert-only. Status written by code from pipeline.yaml.
CREATE TABLE monitor_results (
    result_id           bigint           GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    batch_run_id        uuid             NOT NULL REFERENCES batch_runs,
    cohort_batch_run_id uuid             REFERENCES batch_runs,
    model_version_id    integer          REFERENCES model_versions,
    monitor             monitor_kind     NOT NULL,
    subject             text             NOT NULL,
    metric              text             NOT NULL CHECK (metric IN ('psi', 'missing_rate', 'unseen_share',
                                             'quarantine_rate', 'column_missing', 'column_added', 'flagged_share',
                                             'mean_probability', 'recall', 'precision', 'auc_roc', 'brier',
                                             'business_cost_eur', 'n_labelled', 'n_churned')),
    value               double precision,
    reference_value     double precision,
    n_rows              integer,
    status              monitor_status   NOT NULL,
    details             jsonb            NOT NULL DEFAULT '{}'::jsonb,
    created_at          timestamptz      NOT NULL DEFAULT now(),
    CHECK (monitor <> 'performance' OR cohort_batch_run_id IS NOT NULL),
    UNIQUE NULLS NOT DISTINCT (batch_run_id, monitor, subject, metric, cohort_batch_run_id)
);
CREATE INDEX monitor_results_lookup ON monitor_results (monitor, subject, created_at DESC);
```

- [ ] **Step 5: Write `db/migrations/0005_operations_triggers_and_promote.sql`**

```sql
-- 0005: insert-only history, the customers updated_at trigger and promote_model() (RESTRUCTURE_PLAN.md 5.4).
-- refuse_change() comes from 0002. rollback_model() is cut (STAGE_PIPELINE_PLAN.md 11, cut 2).
CREATE TRIGGER predictions_insert_only BEFORE UPDATE OR DELETE ON predictions
    FOR EACH ROW EXECUTE FUNCTION refuse_change();
CREATE TRIGGER customer_outcomes_insert_only BEFORE UPDATE OR DELETE ON customer_outcomes
    FOR EACH ROW EXECUTE FUNCTION refuse_change();
CREATE TRIGGER quarantine_rows_insert_only BEFORE UPDATE OR DELETE ON quarantine_rows
    FOR EACH ROW EXECUTE FUNCTION refuse_change();
CREATE TRIGGER monitor_results_insert_only BEFORE UPDATE OR DELETE ON monitor_results
    FOR EACH ROW EXECUTE FUNCTION refuse_change();

CREATE FUNCTION touch_updated_at() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    NEW.updated_at := now();
    RETURN NEW;
END
$$;
CREATE TRIGGER customers_touch BEFORE UPDATE ON customers FOR EACH ROW EXECUTE FUNCTION touch_updated_at();

-- One transaction: archive the current production model (if any), promote the staging target, write two
-- registry events (stage NULL, step 'registry'). The partial unique index is the hard guard.
CREATE FUNCTION promote_model(p_version text, p_actor text, p_reason text) RETURNS integer
LANGUAGE plpgsql AS $$
DECLARE
    target   model_versions%ROWTYPE;
    previous model_versions%ROWTYPE;
BEGIN
    SELECT * INTO target FROM model_versions WHERE version = p_version FOR UPDATE;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'promote_model: no model version %', p_version;
    END IF;
    IF target.stage <> 'staging' OR NOT target.gates_passed THEN
        RAISE EXCEPTION 'promote_model: % is %; only a staging model with passed gates can be promoted',
            p_version, target.stage;
    END IF;
    SELECT * INTO previous FROM model_versions WHERE stage = 'production' FOR UPDATE;
    IF FOUND THEN
        UPDATE model_versions SET stage = 'archived', archived_at = now()
            WHERE model_version_id = previous.model_version_id;
        INSERT INTO pipeline_events (model_version_id, stage, kind, step, level, message, payload)
        VALUES (previous.model_version_id, NULL, 'step', 'registry', 'info',
                format('%s production -> archived (replaced by %s)', previous.version, p_version),
                jsonb_build_object('version', previous.version, 'from', 'production', 'to', 'archived',
                                   'actor', p_actor, 'reason', p_reason));
    ELSE
        INSERT INTO pipeline_events (model_version_id, stage, kind, step, level, message, payload)
        VALUES (target.model_version_id, NULL, 'step', 'registry', 'info', 'no production model to archive',
                jsonb_build_object('version', NULL, 'actor', p_actor, 'reason', p_reason));
    END IF;
    UPDATE model_versions SET stage = 'production', promoted_at = now()
        WHERE model_version_id = target.model_version_id;
    INSERT INTO pipeline_events (model_version_id, stage, kind, step, level, message, payload)
    VALUES (target.model_version_id, NULL, 'step', 'registry', 'info',
            format('%s staging -> production', p_version),
            jsonb_build_object('version', p_version, 'from', 'staging', 'to', 'production',
                               'actor', p_actor, 'reason', p_reason));
    RETURN target.model_version_id;
END
$$;
```

- [ ] **Step 6: Update `PROJECT_TABLES` in `src/churnguard/core/db.py`** (truncate order does not matter, `CASCADE` is used)

```python
PROJECT_TABLES = ("pipeline_events", "monitor_results", "customer_outcomes", "predictions", "quarantine_rows",
                  "customers", "training_rows", "feature_stats", "model_versions", "batch_runs")
```

- [ ] **Step 7: Update `test_p1_tables_exist` in `tests/db/test_migrations.py`** (rename it; P1's 5-table assertion is now wrong)

```python
def test_the_ten_tables_exist(settings, test_db):
    with connect(settings, "admin", test_db) as conn:
        names = {r[0] for r in conn.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")}
    assert names == {"training_rows", "feature_stats", "batch_runs", "model_versions", "pipeline_events",
                     "customers", "quarantine_rows", "predictions", "customer_outcomes", "monitor_results",
                     "schema_migrations"}
```

- [ ] **Step 8: Migrate and run the DB tests**

Run:
```bash
uv run python -m churnguard db migrate --database all
uv run pytest tests/db -v
```
Expected: three lines like `churnguard: 2 migration(s) applied: 0004_operations_tables.sql, 0005_operations_triggers_and_promote.sql`, then all `tests/db` tests pass (P1's 23 plus 13 new: `36 passed`).

- [ ] **Step 9: Commit**

```bash
git add db/migrations/0004_operations_tables.sql db/migrations/0005_operations_triggers_and_promote.sql \
  src/churnguard/core/db.py tests/ops_helpers.py tests/db/test_operations_schema.py tests/db/test_migrations.py
git commit -q -m "feat(db): operations tables, tier_of, insert-only triggers, promote_model
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task D2: Migrations 0006 (six views) and 0007 (grants)

**Files:**
- Create: `db/migrations/0006_operations_views.sql`, `db/migrations/0007_operations_grants.sql`, `tests/db/test_views.py`

- [ ] **Step 1: Write the failing test `tests/db/test_views.py`**

```python
from datetime import date

import psycopg
import pytest
from ops_helpers import insert_customer, insert_model_version, insert_run

from churnguard.core.db import connect

pytestmark = pytest.mark.db
VIEWS = ("v_customer_ml_features", "v_customer_latest_risk", "v_top_at_risk", "v_churn_trend",
         "v_cohort_performance", "v_prediction_lineage")
NEW_TABLES = ("customers", "quarantine_rows", "predictions", "customer_outcomes", "monitor_results")


def _predict(conn, run, cid, mv, p, as_of):
    return conn.execute(
        "INSERT INTO predictions (batch_run_id, customer_id, model_version_id, as_of_date, churn_probability, "
        "threshold_used, medium_floor_used, shap_top_reasons, features_snapshot) VALUES (%s, %s, %s, %s, %s, 0.3, "
        "0.15, '[]', '{}') RETURNING prediction_id", (run, cid, mv, as_of, p)).fetchone()[0]


def test_six_views_exist(settings, test_db):
    with connect(settings, "admin", test_db) as conn:
        names = {r[0] for r in conn.execute("SELECT viewname FROM pg_views WHERE schemaname = 'public'")}
    assert set(VIEWS) <= names


def test_latest_risk_onboarding_and_top_at_risk(settings, test_db):
    with connect(settings, "admin", test_db) as conn:
        mv = insert_model_version(conn)
        run = insert_run(conn)
        insert_customer(conn, "T-new", run, tenure=0.0)
        insert_customer(conn, "T-a", run)
        insert_customer(conn, "T-b", run)
        _predict(conn, run, "T-a", mv, 0.10, date(2026, 12, 20))
        _predict(conn, run, "T-a", mv, 0.40, date(2027, 1, 19))
        _predict(conn, run, "T-b", mv, 0.20, date(2027, 1, 19))
        tiers = dict(conn.execute("SELECT customer_id, risk_tier::text FROM v_customer_latest_risk "
                                  "WHERE customer_id LIKE 'T-%'").fetchall())
        assert tiers == {"T-new": "ONBOARDING", "T-a": "HIGH", "T-b": "MEDIUM"}
        top = conn.execute("SELECT rank, customer_id FROM v_top_at_risk WHERE customer_id LIKE 'T-%' "
                           "ORDER BY rank").fetchall()
        assert [r[1] for r in top] == ["T-a", "T-b"]
        conn.rollback()


def test_ml_features_carries_cooldown_inputs(settings, test_db):
    with connect(settings, "admin", test_db) as conn:
        mv = insert_model_version(conn)
        run = insert_run(conn)
        insert_customer(conn, "F-1", run)
        _predict(conn, run, "F-1", mv, 0.2, date(2027, 1, 19))
        row = conn.execute("SELECT last_scored_as_of, is_scoreable, last_seen_run_id::text FROM "
                           "v_customer_ml_features WHERE customer_id = 'F-1'").fetchone()
        assert row == (date(2027, 1, 19), True, run)
        conn.rollback()


def test_cohort_performance_counts(settings, test_db):
    with connect(settings, "admin", test_db) as conn:
        mv = insert_model_version(conn)
        run = insert_run(conn)
        labels = insert_run(conn, "labels")
        for cid, p, churned in (("P-1", 0.9, True), ("P-2", 0.9, False), ("P-3", 0.1, True), ("P-4", 0.1, False)):
            insert_customer(conn, cid, run)
            pid = _predict(conn, run, cid, mv, p, date(2027, 1, 19))
            conn.execute(
                "INSERT INTO customer_outcomes (customer_id, prediction_id, window_start, window_end, churned, "
                "churn_date, source, observed_at, labels_batch_run_id) VALUES (%s, %s, '2027-01-19', '2027-02-18', "
                "%s, %s, 'simulated', now(), %s)", (cid, pid, churned, date(2027, 1, 30) if churned else None, labels))
        row = conn.execute('SELECT n_labelled, n_churned, tp, fp, fn, tn, recall, "precision", business_cost_eur '
                           "FROM v_cohort_performance WHERE cohort_batch_run_id = %s", (run,)).fetchone()
        assert row[:6] == (4, 2, 1, 1, 1, 1)
        assert row[6] == 0.5 and row[7] == 0.5 and float(row[8]) == 165.0
        conn.rollback()


def test_read_role_reads_everything_and_writes_nothing(settings, test_db):
    with connect(settings, "read", test_db) as conn:
        for name in (*NEW_TABLES, *VIEWS):
            conn.execute(f"SELECT count(*) FROM {name}")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("DELETE FROM customers")
        conn.rollback()


def test_app_role_can_upsert_customers(settings, test_db):
    with connect(settings, "app", test_db) as conn:
        run = insert_run(conn)
        insert_customer(conn, "A-1", run)
        conn.execute("UPDATE customers SET is_active = false, deactivated_at = now() WHERE customer_id = 'A-1'")
        conn.rollback()
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/db/test_views.py -v`
Expected: FAIL, `relation "v_customer_latest_risk" does not exist` (and privilege errors for the roles).

- [ ] **Step 3: Write `db/migrations/0006_operations_views.sql`**

```sql
-- 0006: the six views (RESTRUCTURE_PLAN.md 5.4). KPI totals, heatmaps and timelines are dashboard queries.

-- The scorer's contract: one flat row per active customer, with the cooldown input.
CREATE VIEW v_customer_ml_features AS
SELECT c.customer_id, c.gender::text AS gender, c.city_tier, c.marital_status::text AS marital_status,
       c.preferred_payment_mode::text AS preferred_payment_mode,
       c.preferred_login_device::text AS preferred_login_device, c.preferred_order_cat::text AS preferred_order_cat,
       c.tenure_months, c.order_count, c.day_since_last_order, c.hour_spend_on_app, c.number_of_address,
       c.number_of_device_registered, c.coupon_used, c.cashback_amount, c.order_amount_hike_from_last_year,
       c.warehouse_to_home, c.satisfaction_score, c.complain,
       c.features_as_of, c.is_scoreable, c.last_seen_run_id,
       CASE WHEN c.is_scoreable THEN 0
            WHEN c.tenure_months < 1 THEN ceil((1 - c.tenure_months) * 30)::integer END AS days_until_scoreable,
       ls.last_scored_as_of
FROM customers c
LEFT JOIN LATERAL (SELECT max(p.as_of_date) AS last_scored_as_of FROM predictions p
                   WHERE p.customer_id = c.customer_id) ls ON true
WHERE c.is_active;

-- One row per active customer: latest prediction, its tier, ONBOARDING when not scoreable and never scored.
CREATE VIEW v_customer_latest_risk AS
SELECT c.customer_id, lp.prediction_id, lp.batch_run_id, lp.as_of_date, lp.churn_probability, lp.churn_label,
       COALESCE(lp.risk_tier, CASE WHEN NOT c.is_scoreable THEN 'ONBOARDING'::risk_tier END) AS risk_tier,
       lp.shap_top_reasons, lp.model_version_id, mv.version AS model_version, c.features_as_of, c.is_scoreable,
       c.tenure_months, c.last_seen_run_id, o.churned AS outcome_churned, o.churn_date AS outcome_churn_date
FROM customers c
LEFT JOIN LATERAL (SELECT p.* FROM predictions p WHERE p.customer_id = c.customer_id
                   ORDER BY p.as_of_date DESC, p.prediction_id DESC LIMIT 1) lp ON true
LEFT JOIN model_versions mv ON mv.model_version_id = lp.model_version_id
LEFT JOIN customer_outcomes o ON o.prediction_id = lp.prediction_id
WHERE c.is_active;

CREATE VIEW v_top_at_risk AS
SELECT row_number() OVER (ORDER BY r.churn_probability DESC, r.customer_id) AS rank, r.*
FROM v_customer_latest_risk r
WHERE r.risk_tier IN ('HIGH', 'MEDIUM')
ORDER BY r.churn_probability DESC, r.customer_id
LIMIT 20;

CREATE VIEW v_churn_trend AS
SELECT r.batch_run_id, r.run_dir, r.as_of_date, r.completed_at, r.customers_scored, r.high_count, r.medium_count,
       r.low_count, r.onboarding_count, r.high_count::double precision / NULLIF(r.customers_scored, 0) AS share_high,
       r.drift_alert, r.max_psi, r.max_psi_feature, r.alerts_raised, r.duration_seconds
FROM (SELECT * FROM batch_runs WHERE run_type = 'scoring' AND status = 'completed'
      ORDER BY completed_at DESC LIMIT 10) r
ORDER BY r.completed_at;

CREATE VIEW v_cohort_performance AS
SELECT p.batch_run_id AS cohort_batch_run_id, r.as_of_date, r.run_dir, p.model_version_id,
       count(*) AS n_labelled,
       count(*) FILTER (WHERE o.churned) AS n_churned,
       count(*) FILTER (WHERE p.churn_label AND o.churned) AS tp,
       count(*) FILTER (WHERE p.churn_label AND NOT o.churned) AS fp,
       count(*) FILTER (WHERE NOT p.churn_label AND o.churned) AS fn,
       count(*) FILTER (WHERE NOT p.churn_label AND NOT o.churned) AS tn,
       (count(*) FILTER (WHERE p.churn_label AND o.churned))::double precision
           / NULLIF(count(*) FILTER (WHERE o.churned), 0) AS recall,
       (count(*) FILTER (WHERE p.churn_label AND o.churned))::double precision
           / NULLIF(count(*) FILTER (WHERE p.churn_label), 0) AS "precision",
       (count(*) FILTER (WHERE NOT p.churn_label AND o.churned)) * max(mv.cost_fn_eur)
           + (count(*) FILTER (WHERE p.churn_label AND NOT o.churned)) * max(mv.cost_fp_eur) AS business_cost_eur
FROM predictions p
JOIN customer_outcomes o ON o.prediction_id = p.prediction_id
JOIN batch_runs r ON r.batch_run_id = p.batch_run_id
JOIN model_versions mv ON mv.model_version_id = p.model_version_id
GROUP BY p.batch_run_id, r.as_of_date, r.run_dir, p.model_version_id;

CREATE VIEW v_prediction_lineage AS
SELECT p.prediction_id, p.customer_id, p.as_of_date, p.churn_probability, p.risk_tier,
       r.batch_run_id, r.run_dir, r.source_file, r.source_sha256, r.config_sha256, r.code_version,
       mv.version AS model_version, mv.model_sha256, mv.bundle_sha256, mv.reference_profile_sha256,
       mv.feature_set_sha256, mv.mlflow_run_id, mv.git_sha, mv.data_source_sha256, mv.trained_by_run_id,
       o.churned AS outcome_churned, o.churn_date AS outcome_churn_date, o.window_start, o.window_end
FROM predictions p
JOIN batch_runs r ON r.batch_run_id = p.batch_run_id
JOIN model_versions mv ON mv.model_version_id = p.model_version_id
LEFT JOIN customer_outcomes o ON o.prediction_id = p.prediction_id;
```

- [ ] **Step 4: Write `db/migrations/0007_operations_grants.sql`**

```sql
-- 0007: grants for the operations tables and views (RESTRUCTURE_PLAN.md 5.8). Two roles only.
GRANT SELECT, INSERT ON customers, quarantine_rows, predictions, customer_outcomes, monitor_results TO churnguard_app;
GRANT UPDATE ON customers TO churnguard_app;
GRANT SELECT ON customers, quarantine_rows, predictions, customer_outcomes, monitor_results TO churnguard_read;
GRANT SELECT ON v_customer_ml_features, v_customer_latest_risk, v_top_at_risk, v_churn_trend, v_cohort_performance,
    v_prediction_lineage TO churnguard_app, churnguard_read;
```

- [ ] **Step 5: Migrate and run**

Run:
```bash
uv run python -m churnguard db migrate --database all
uv run pytest tests/db -v
```
Expected: `2 migration(s) applied: 0006_operations_views.sql, 0007_operations_grants.sql` per database; `42 passed`.

- [ ] **Step 6: Commit**

```bash
git add db/migrations/0006_operations_views.sql db/migrations/0007_operations_grants.sql tests/db/test_views.py
git commit -q -m "feat(db): six operations views and role grants
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task D3: `config/pipeline.yaml`, `load_pipeline_config`, landing paths, per-kind steps, markers

**Files:**
- Create: `config/pipeline.yaml`, `tests/core/test_pipeline_config.py`
- Modify: `src/churnguard/core/config.py`, `src/churnguard/core/paths.py`, `src/churnguard/core/stages.py`, `pyproject.toml`, `.gitignore`

- [ ] **Step 1: Write the failing test `tests/core/test_pipeline_config.py`**

```python
import pytest

from churnguard.core.config import ConfigError, load_pipeline_config
from churnguard.core.paths import Paths
from churnguard.core.stages import get_stage, steps_for


def test_pipeline_config_has_the_operations_sections():
    cfg = load_pipeline_config()
    for name in ("stage6-batch_scoring", "stage7-monitoring", "stage8-reporting", "simulator"):
        assert cfg.section(name)
    assert cfg.section("stage6-batch_scoring")["cooldown_days"] == 30
    assert cfg.section("stage6-batch_scoring")["chunk_size"] == 500
    assert cfg.section("stage7-monitoring")["psi"] == {"warning": 0.10, "critical": 0.20}
    assert cfg.section("stage7-monitoring")["min_rows_psi"] == 300
    assert cfg.section("stage7-monitoring")["performance"]["min_churners"] == 30


def test_a_missing_section_is_refused(tmp_path):
    path = tmp_path / "pipeline.yaml"
    path.write_text("stage6-batch_scoring: {}\n")
    with pytest.raises(ConfigError, match="stage7-monitoring"):
        load_pipeline_config(path)


def test_landing_paths_follow_the_work_folder(tmp_path):
    p = Paths(work=tmp_path)
    assert p.incoming_dir == tmp_path / "landing" / "incoming"
    assert p.rejected_dir == tmp_path / "landing" / "rejected"
    assert p.requests_dir == tmp_path / "landing" / "requests"
    assert p.processed_dir("r1") == tmp_path / "landing" / "processed" / "r1"
    assert p.sim_dir == tmp_path / "data" / "sim"
    assert p.pipeline_config.name == "pipeline.yaml" and p.offers_config.name == "offers.yaml"


def test_paths_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("CHURNGUARD_WORK_DIR", str(tmp_path))
    assert Paths.from_env().base == tmp_path
    monkeypatch.delenv("CHURNGUARD_WORK_DIR")
    assert Paths.from_env().work is None


def test_steps_per_run_kind():
    s7, s8 = get_stage(7), get_stage(8)
    assert steps_for(s7, "scoring") == ("drift_data", "drift_schema", "drift_prediction", "alert")
    assert steps_for(s7, "labels") == ("land_outcomes", "validate_outcomes", "labels", "performance", "alert")
    assert steps_for(s8, "labels") == ("run_report", "finish")
    assert steps_for(s8, "scoring") == s8.steps
    assert steps_for(get_stage(6), "scoring") == get_stage(6).steps
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/core/test_pipeline_config.py -v`
Expected: FAIL, `ImportError: cannot import name 'load_pipeline_config'`.

- [ ] **Step 3: Write `config/pipeline.yaml`**

```yaml
# ChurnGuard operations config: one section per operations stage (the key is the stage folder name) plus the
# simulator. Every monitoring band lives here and nowhere else (RESTRUCTURE_PLAN.md 5.1); the DDL holds none.
# Reference values are NOT copied here: stage 7 reads them from model_versions.metrics of the production model
# (flagged share = val_scoreable.flagged / val_scoreable.n_samples; test_scoreable recall and precision).
# v2.0.0, measured in P1: flagged 35 of 263 = 0.13307984790874525; test_scoreable recall 0.72, precision 0.5.
stage6-batch_scoring:
  cooldown_days: 30            # as_of - last_scored_as_of >= 30 (equals the label window, so windows never overlap)
  chunk_size: 500
  top_reasons: 3
stage7-monitoring:
  label_window_days: 30
  share_floor: 0.0001
  min_rows_psi: 300            # fewer rows: insufficient_data, no alert (6.2)
  psi: {warning: 0.10, critical: 0.20}                      # none < 0.10, warning 0.10 to 0.20, critical > 0.20
  quarantine_rate: {warning: 0.02, critical: 0.10}          # none < 2 %, warning 2 to 10 %, critical > 10 %
  unseen_share: {critical: 0.05}                            # none at 0, warning up to 5 %, critical > 5 %
  missing_rate_increase: {warning: 0.05, critical: 0.20}    # points above the training missing rate
  flagged_share_ratio: {none: [0.67, 1.5], warning: [0.5, 2.0]}
  a4_min_warning_features: 3
  performance:
    min_churners: 30
    warning_drop: 0.10         # warning when more than 0.10 below test_scoreable
    critical_drop: 0.20
    metrics: [recall, precision]
  outcome_source: simulated
stage8-reporting:
  expected_loss_eur: 150       # expected loss = probability x 150 EUR, an assumption from the v1 spec
simulator:
  start_date: "2027-01-19"
  cadence_days: 30
  copies: 3                    # the 312 test customers drawn 3 times under new ids (decided 2026-12-13)
  seed: 42
  fill: median                 # median | sample: how null tenure_months and order_count are filled (E11 decides)
  bad_row_share: 0.02
  hazard: {churner: 1.0, stayer: 0.0, onboarding: 0.0}      # per 30-day window; tuned in E11
  joiners_per_leaver: 1.0
  aging:
    day_since_last_order: [-3, 3]
    order_count: [0, 1]
    coupon_used: [0, 1]
    cashback_amount: [-5.0, 5.0]
    hour_spend_on_app: [-0.5, 0.5]
    complain_flip: 0.01
  scenarios:
    data_drift: {tenure_halved_share: 0.6, cod_share: 0.3, bnpl_share: 0.03, extra_days_since_last_order: 5}
    silent_decay: {min_tenure: 10, city_tier: 3, hazard: 0.6}
    broken_file: {rename: {OrderCount: Order_Count}}
```

- [ ] **Step 4: Add `load_pipeline_config` to `src/churnguard/core/config.py`** (after `load_model_config`)

```python
PIPELINE_SECTIONS = ("stage6-batch_scoring", "stage7-monitoring", "stage8-reporting", "simulator")


def load_pipeline_config(path: Path | None = None, overrides: Mapping | None = None) -> ModelConfig:
    """config/pipeline.yaml as a ModelConfig (same section and sha256 helpers); sections are checked."""
    path = REPO_ROOT / "config" / "pipeline.yaml" if path is None else Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if overrides:
        data = deep_merge(data, overrides)
    missing = [k for k in PIPELINE_SECTIONS if k not in data]
    if missing:
        raise ConfigError(f"{path} lacks sections {missing}")
    return ModelConfig(data=data, path=path)
```

- [ ] **Step 5: Add to `Paths` in `src/churnguard/core/paths.py`** (inside the class, after `mlartifacts_dir`; add `import os` at the top)

```python
    @classmethod
    def from_env(cls) -> Paths:
        """Work folder from CHURNGUARD_WORK_DIR (tests, the dashboard and the watcher container), else the repo."""
        work = os.environ.get("CHURNGUARD_WORK_DIR")
        return cls(work=Path(work) if work else None)

    @property
    def pipeline_config(self) -> Path:
        return self.config_dir / "pipeline.yaml"

    @property
    def offers_config(self) -> Path:
        return self.config_dir / "offers.yaml"

    @property
    def landing_dir(self) -> Path:
        return self.base / "landing"

    @property
    def incoming_dir(self) -> Path:
        return self.landing_dir / "incoming"

    @property
    def rejected_dir(self) -> Path:
        return self.landing_dir / "rejected"

    @property
    def requests_dir(self) -> Path:
        return self.landing_dir / "requests"

    def processed_dir(self, run_id: str) -> Path:
        return self.landing_dir / "processed" / run_id

    @property
    def sim_dir(self) -> Path:
        return self.base / "data" / "sim"
```

- [ ] **Step 6: Add per-kind steps to `src/churnguard/core/stages.py`** (append)

```python
# Stages that run in two kinds execute a subset of their steps (STAGE_PIPELINE_PLAN.md 6.2, 5.7, 5.8).
KIND_STEPS: dict[tuple[str, str], tuple[str, ...]] = {
    ("stage7-monitoring", "scoring"): ("drift_data", "drift_schema", "drift_prediction", "alert"),
    ("stage7-monitoring", "labels"): ("land_outcomes", "validate_outcomes", "labels", "performance", "alert"),
    ("stage8-reporting", "labels"): ("run_report", "finish"),
}


def steps_for(spec: StageSpec, kind: str) -> tuple[str, ...]:
    """The steps a stage runs in a run kind (the pane's checklist)."""
    return KIND_STEPS.get((spec.name, kind), spec.steps)
```

- [ ] **Step 7: Markers and ignores**

In `pyproject.toml` `[tool.pytest.ini_options]` set:
```toml
pythonpath = ["tests", "."]
addopts = "-ra -m 'not golden and not scenario and not e2e'"
markers = [
    "db: needs Postgres from make up and a .env",
    "data: needs data/raw/E_Commerce_Dataset.xlsx",
    "mlflow: needs the MLflow server on 127.0.0.1:5000",
    "golden: the v1.0.0 parity run (make test-golden)",
    "slow: starts a watcher subprocess (about 40 s)",
    "scenario: trains, promotes and runs the simulator scenarios in the test DB (make test-scenarios)",
    "e2e: the full stack from make up on the main DB (make e2e)",
]
```
Append to `.gitignore`:
```
landing/
data/sim/
docs/results/*.tmp
```

- [ ] **Step 8: Run**

Run: `uv run pytest tests/core -v`
Expected: all pass (`5` new in `test_pipeline_config.py`; the P1 `test_stages.py` still `8 passed`).

- [ ] **Step 9: Commit**

```bash
git add config/pipeline.yaml src/churnguard/core/config.py src/churnguard/core/paths.py src/churnguard/core/stages.py \
  pyproject.toml .gitignore tests/core/test_pipeline_config.py
git commit -q -m "feat(core): pipeline.yaml, landing paths and per-kind stage steps
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task D4: The Pandera customer contract

**Files:**
- Create: `src/churnguard/core/contract/customers_schema.py`, `tests/core/test_customers_schema.py`
- Modify: `pyproject.toml`, `uv.lock` (add pandera)

- [ ] **Step 1: Add the dependency**

Run: `uv add "pandera==0.36.0"`
Expected: `uv.lock` updated; `uv run python -c "import pandera; print(pandera.__version__)"` prints `0.36.0`. If uv cannot resolve 0.36.0 for Python 3.11, run `uv add "pandera>=0.24,<1"`, then pin the version it chose with `==` in `pyproject.toml` and note it in the commit message (the code below needs `pandera.pandas`, added in 0.24).

- [ ] **Step 2: Write the failing test `tests/core/test_customers_schema.py`**

```python
import pandas as pd
from fakes import CUSTOMER_ROW

from churnguard.core.contract.customers_schema import (
    REQUIRED_RAW,
    to_canonical,
    unseen_levels,
    validate_customers,
)

MAPPING = {"id": "CustomerID", "columns": {
    "Gender": "gender", "CityTier": "city_tier", "MaritalStatus": "marital_status",
    "PreferredPaymentMode": "preferred_payment_mode", "PreferredLoginDevice": "preferred_login_device",
    "PreferedOrderCat": "preferred_order_cat", "Tenure": "tenure_months", "OrderCount": "order_count",
    "DaySinceLastOrder": "day_since_last_order", "HourSpendOnApp": "hour_spend_on_app",
    "NumberOfAddress": "number_of_address", "NumberOfDeviceRegistered": "number_of_device_registered",
    "CouponUsed": "coupon_used", "CashbackAmount": "cashback_amount",
    "OrderAmountHikeFromlastYear": "order_amount_hike_from_last_year", "WarehouseToHome": "warehouse_to_home",
    "SatisfactionScore": "satisfaction_score", "Complain": "complain"}}
ALIASES = {"PreferredPaymentMode": {"CC": "Credit Card", "Cash on Delivery": "COD"},
           "PreferredLoginDevice": {"Phone": "Mobile Phone"}, "PreferedOrderCat": {"Mobile Phone": "Mobile"}}
RAW_OF = {v: k for k, v in MAPPING["columns"].items()}


def _raw_frame(n=100, bad=20):
    rows = []
    for i in range(n):
        rows.append({"CustomerID": f"C-{i:04d}", **{RAW_OF[k]: v for k, v in CUSTOMER_ROW.items()}})
    kinds = [("CityTier", 4), ("Tenure", -1.0), ("Gender", "Unknown"), ("OrderCount", None)]
    for j in range(bad):
        column, value = kinds[j % 4]
        row = {"CustomerID": f"BAD-{j:03d}", **{RAW_OF[k]: v for k, v in CUSTOMER_ROW.items()}}
        row[column] = value
        rows.append(row)
    return pd.DataFrame(rows)


def test_required_raw_columns_are_the_id_and_the_18_inputs():
    assert REQUIRED_RAW(MAPPING)[0] == "CustomerID" and len(REQUIRED_RAW(MAPPING)) == 19


def test_twenty_planted_bad_rows_give_twenty_quarantined_rows_with_named_checks():
    frame, missing, extra = to_canonical(_raw_frame(), MAPPING, ALIASES)
    assert missing == [] and extra == []
    result = validate_customers(frame)
    assert len(result.valid) == 100 and len(result.quarantined) == 20
    checks = {(c["column"], c["check"]) for fc in result.quarantined["failed_checks"] for c in fc}
    assert checks == {("city_tier", "range"), ("tenure_months", "range"), ("gender", "allowed"),
                      ("order_count", "not_null")}
    assert result.quarantined["row_number"].tolist() == list(range(102, 122))
    assert result.failures_per_check == {"city_tier:range": 5, "tenure_months:range": 5, "gender:allowed": 5,
                                         "order_count:not_null": 5}


def test_a_missing_column_is_reported_before_validation():
    raw = _raw_frame(5, 0).drop(columns=["OrderCount"]).assign(Order_Count=1)
    _, missing, extra = to_canonical(raw, MAPPING, ALIASES)
    assert missing == ["OrderCount"] and extra == ["Order_Count"]


def test_aliases_apply_before_the_contract():
    raw = _raw_frame(3, 0)
    raw.loc[0, "PreferredPaymentMode"] = "CC"
    frame, _, _ = to_canonical(raw, MAPPING, ALIASES)
    assert frame.loc[0, "preferred_payment_mode"] == "Credit Card"
    assert len(validate_customers(frame).valid) == 3


def test_unseen_levels_are_counted_on_the_received_rows():
    raw = _raw_frame(10, 0)
    raw.loc[:2, "PreferredPaymentMode"] = "BNPL"
    frame, _, _ = to_canonical(raw, MAPPING, ALIASES)
    assert unseen_levels(frame) == {"preferred_payment_mode": {"BNPL": 3}}
    assert len(validate_customers(frame).quarantined) == 3


def test_duplicate_ids_and_bad_ids_are_quarantined():
    raw = _raw_frame(4, 0)
    raw.loc[1, "CustomerID"] = "C-0000"
    raw.loc[2, "CustomerID"] = "no spaces allowed"
    frame, _, _ = to_canonical(raw, MAPPING, ALIASES)
    result = validate_customers(frame)
    assert sorted(result.quarantined["row_number"]) == [2, 3, 4]
```

- [ ] **Step 3: Run it to see it fail**

Run: `uv run pytest tests/core/test_customers_schema.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'churnguard.core.contract.customers_schema'`.

- [ ] **Step 4: Write `src/churnguard/core/contract/customers_schema.py`**

```python
"""The customer contract as a Pandera schema, built from the rule table in core/contract/customers.py (one
source of rules). Live data adds two rules: tenure_months and order_count are gate fields and must not be
null, and customer_id must match the DB pattern and be unique within a file."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaErrors

from churnguard.core.contract.customers import INPUT_COLUMNS, INTEGER_COLUMNS, NULLABLE, RANGES, TEXT_ALLOWED

ID_COLUMN = "customer_id"
ID_PATTERN = r"^[A-Za-z0-9_-]{1,40}$"
GATE_COLUMNS = ("tenure_months", "order_count")
CHECK_NAMES = {"not_nullable": "not_null", "field_uniqueness": "unique"}


def REQUIRED_RAW(mapping: Mapping) -> list[str]:  # noqa: N802 (reads like the constant it stands for)
    """Raw column names a landed customers file must have: the id, then the 18 inputs in mapping order."""
    return [mapping["id"], *mapping["columns"]]


def to_canonical(raw: pd.DataFrame, mapping: Mapping, aliases: Mapping) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Rename raw columns by the mapping and apply the stage 1 aliases (keyed by raw column).
    Returns (frame with customer_id + present inputs, missing raw columns, extra raw columns)."""
    required = REQUIRED_RAW(mapping)
    missing = [c for c in required if c not in raw.columns]
    extra = [c for c in raw.columns if c not in required]
    frame = raw[[c for c in required if c in raw.columns]].copy()
    for column, table in aliases.items():
        if column in frame.columns:
            frame[column] = frame[column].replace(table)
    frame = frame.rename(columns={mapping["id"]: ID_COLUMN, **mapping["columns"]}).reset_index(drop=True)
    if ID_COLUMN in frame.columns:
        frame[ID_COLUMN] = frame[ID_COLUMN].astype("string").astype(object)
    return frame, missing, extra


def customer_schema() -> pa.DataFrameSchema:
    columns: dict[str, pa.Column] = {
        ID_COLUMN: pa.Column(str, pa.Check.str_matches(ID_PATTERN, name="id_pattern"), nullable=False, unique=True),
    }
    for col in INPUT_COLUMNS:
        if col in TEXT_ALLOWED:
            columns[col] = pa.Column(str, pa.Check.isin(list(TEXT_ALLOWED[col]), name="allowed"), nullable=False)
            continue
        lo, hi = RANGES[col]
        checks = [pa.Check.in_range(lo, hi, name="range")]
        if col in INTEGER_COLUMNS:
            checks.append(pa.Check(lambda s: s == s.round(), name="integer"))
        columns[col] = pa.Column(float, checks, nullable=col in NULLABLE and col not in GATE_COLUMNS, coerce=True)
    return pa.DataFrameSchema(columns, strict=False)


def unseen_levels(frame: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Text values outside the allowed levels (after aliases), counted on every received row."""
    out: dict[str, dict[str, int]] = {}
    for col, allowed in TEXT_ALLOWED.items():
        if col not in frame.columns:
            continue
        values = frame[col].dropna()
        counts = values[~values.isin(allowed)].astype(str).value_counts()
        if len(counts):
            out[col] = {str(k): int(v) for k, v in counts.sort_index().items()}
    return out


@dataclass
class ContractResult:
    valid: pd.DataFrame                    # customer_id + 18 inputs, coerced, original row order
    quarantined: pd.DataFrame              # row_number, customer_id, raw_record, failed_checks
    failures_per_check: dict[str, int]     # "column:check" -> rows


def _check_name(raw: str) -> str:
    if raw.startswith("coerce_dtype"):
        return "numeric"
    return CHECK_NAMES.get(raw, raw)


def validate_customers(frame: pd.DataFrame) -> ContractResult:
    """Run the schema lazily; every failing row goes to quarantine with all its failed checks.
    row_number is the line in the source file (header is line 1)."""
    schema = customer_schema()
    cols = [ID_COLUMN, *INPUT_COLUMNS]
    try:
        valid = schema.validate(frame[cols], lazy=True)
        return ContractResult(valid, pd.DataFrame(columns=["row_number", "customer_id", "raw_record",
                                                           "failed_checks"]), {})
    except SchemaErrors as exc:
        cases = exc.failure_cases.dropna(subset=["index"])
    per_row: dict[int, list[dict]] = {}
    for case in cases.itertuples(index=False):
        value = case.failure_case
        per_row.setdefault(int(case.index), []).append(
            {"column": case.column, "check": _check_name(str(case.check)),
             "value": None if pd.isna(value) else str(value)})
    bad = sorted(per_row)
    quarantined = pd.DataFrame({
        "row_number": [i + 2 for i in bad],
        "customer_id": [None if pd.isna(frame.at[i, ID_COLUMN]) else str(frame.at[i, ID_COLUMN]) for i in bad],
        "raw_record": [{k: (None if pd.isna(v) else v) for k, v in frame.loc[i, cols].items()} for i in bad],
        "failed_checks": [per_row[i] for i in bad],
    })
    counts: dict[str, int] = {}
    for checks in per_row.values():
        for key in sorted({f"{c['column']}:{c['check']}" for c in checks}):
            counts[key] = counts.get(key, 0) + 1
    valid = schema.validate(frame.loc[~frame.index.isin(bad), cols], lazy=True)
    return ContractResult(valid, quarantined, counts)
```

Note: for duplicate ids, Pandera flags every occurrence (`unique=True`), so both `C-0000` rows are quarantined; the test expects rows 2, 3 and 4.

- [ ] **Step 5: Run**

Run: `uv run pytest tests/core/test_customers_schema.py -v`
Expected: `6 passed`. If a Pandera check name differs (print `exc.failure_cases["check"].unique()` once), add it to `CHECK_NAMES`; never change the test's expected names.

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml uv.lock src/churnguard/core/contract/customers_schema.py tests/core/test_customers_schema.py
git commit -q -m "feat(contract): Pandera customer contract with quarantine and unseen-level counts
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task D5: `core/landing.py` (file names, order, moves, duplicate check)

**Files:**
- Create: `src/churnguard/core/landing.py`, `tests/core/test_landing.py`

- [ ] **Step 1: Write the failing test `tests/core/test_landing.py`**

```python
from datetime import date

import pytest

from churnguard.core.landing import (
    LandingError,
    kind_of,
    landed_files,
    move_processed,
    move_rejected,
    next_landed_file,
    parse_name,
)


def _touch(folder, name, text="x"):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(text)
    return folder / name


def test_parse_name_and_kind():
    assert parse_name("customers_2027-01-19.csv") == ("customers", date(2027, 1, 19))
    assert kind_of("outcomes_2027-02-18.csv") == "labels"
    assert kind_of("customers_2027-02-18.csv") == "scoring"
    for bad in ("customers_2027-1-19.csv", "orders_2027-01-19.csv", "customers_2027-01-19.xlsx"):
        with pytest.raises(LandingError):
            parse_name(bad)


def test_order_is_as_of_then_outcomes_first(tmp_path):
    for name in ("customers_2027-02-18.csv", "outcomes_2027-02-18.csv", "customers_2027-01-19.csv",
                 "customers_2027-03-20.csv.tmp", ".hidden.csv", "notes.txt"):
        _touch(tmp_path, name)
    names = [p.name for p in landed_files(tmp_path)]
    assert names == ["customers_2027-01-19.csv", "outcomes_2027-02-18.csv", "customers_2027-02-18.csv", "notes.txt"]
    assert next_landed_file(tmp_path).name == "customers_2027-01-19.csv"
    assert next_landed_file(tmp_path / "missing") is None


def test_moves_keep_the_name_and_write_the_reason(tmp_path):
    src = _touch(tmp_path / "incoming", "customers_2027-01-19.csv")
    done = move_processed(src, tmp_path / "processed" / "run1")
    assert done == tmp_path / "processed" / "run1" / "customers_2027-01-19.csv" and not src.exists()
    again = _touch(tmp_path / "incoming", "customers_2027-01-19.csv")
    first = move_rejected(again, tmp_path / "rejected", "missing column OrderCount")
    third = _touch(tmp_path / "incoming", "customers_2027-01-19.csv")
    second = move_rejected(third, tmp_path / "rejected", "duplicate")
    assert first.name == "customers_2027-01-19.csv" and second.name == "customers_2027-01-19-1.csv"
    assert (tmp_path / "rejected" / "customers_2027-01-19.csv.reason.txt").read_text() == "missing column OrderCount\n"
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/core/test_landing.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'churnguard.core.landing'`.

- [ ] **Step 3: Write `src/churnguard/core/landing.py`**

```python
"""The landing seam (STAGE_PIPELINE_PLAN.md 2.3): landing/incoming holds only work still to do. A processed
file moves to landing/processed/<run_id>/, a refused one to landing/rejected/ with a .reason.txt beside it."""
from __future__ import annotations

import os
import re
from datetime import date
from pathlib import Path

FILE_PATTERN = re.compile(r"^(customers|outcomes)_(\d{4}-\d{2}-\d{2})\.csv$")
KIND_OF_PREFIX = {"customers": "scoring", "outcomes": "labels"}


class LandingError(ValueError):
    pass


def parse_name(path: str | Path) -> tuple[str, date]:
    name = Path(path).name
    match = FILE_PATTERN.match(name)
    if not match:
        raise LandingError(f"{name}: expected customers_YYYY-MM-DD.csv or outcomes_YYYY-MM-DD.csv")
    try:
        return match.group(1), date.fromisoformat(match.group(2))
    except ValueError:
        raise LandingError(f"{name}: {match.group(2)} is not a date") from None


def kind_of(path: str | Path) -> str:
    return KIND_OF_PREFIX[parse_name(path)[0]]


def _order(path: Path) -> tuple:
    try:
        prefix, as_of = parse_name(path)
        return (0, as_of, 0 if prefix == "outcomes" else 1, path.name)
    except LandingError:
        return (1, date.max, 2, path.name)   # unknown names last; the watcher rejects them


def landed_files(incoming: Path) -> list[Path]:
    """Files waiting in incoming/, oldest as_of first, an outcomes file before the customers file of the same
    date (its labels run grades the previous month before the next scoring run). Skips *.tmp and dotfiles."""
    if not incoming.is_dir():
        return []
    files = [p for p in incoming.iterdir() if p.is_file() and not p.name.startswith(".") and p.suffix != ".tmp"]
    return sorted(files, key=_order)


def next_landed_file(incoming: Path) -> Path | None:
    files = landed_files(incoming)
    return files[0] if files else None


def _free_name(folder: Path, name: str) -> Path:
    target = folder / name
    stem, suffix, n = Path(name).stem, Path(name).suffix, 1
    while target.exists():
        target = folder / f"{stem}-{n}{suffix}"
        n += 1
    return target


def move_processed(path: Path, processed_dir: Path) -> Path:
    processed_dir.mkdir(parents=True, exist_ok=True)
    target = processed_dir / path.name
    os.replace(path, target)
    return target


def move_rejected(path: Path, rejected_dir: Path, reason: str) -> Path:
    rejected_dir.mkdir(parents=True, exist_ok=True)
    target = _free_name(rejected_dir, path.name)
    os.replace(path, target)
    (rejected_dir / f"{target.name}.reason.txt").write_text(reason.rstrip() + "\n", encoding="utf-8")
    return target


def processed_by(conn, sha256: str) -> str | None:
    """run_dir of a non-failed scoring or labels run that already took a file with this sha256."""
    row = conn.execute(
        "SELECT run_dir FROM batch_runs WHERE source_sha256 = %s AND status <> 'failed' AND run_type <> 'training' "
        "LIMIT 1", (sha256,)).fetchone()
    return None if row is None else (row[0] or "an earlier run")
```

- [ ] **Step 4: Run**

Run: `uv run pytest tests/core/test_landing.py -v`
Expected: `3 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/churnguard/core/landing.py tests/core/test_landing.py
git commit -q -m "feat(core): landing file names, order and moves
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task D6: `core/requests.py` (the dashboard's request file)

**Files:**
- Create: `src/churnguard/core/requests.py`, `tests/core/test_requests.py`

- [ ] **Step 1: Write the failing test `tests/core/test_requests.py`**

```python
import json
import os
import time

import pytest

from churnguard.core.requests import (
    BadRequest,
    RequestExists,
    claim_request,
    pending_age_seconds,
    submit_request,
    validate_request,
)

GOOD = {"kind": "project", "tune": False, "scenario": "steady", "pace_seconds": 2}


def test_submit_creates_exactly_one_pending_file(tmp_path):
    path = submit_request(tmp_path, GOOD)
    assert path == tmp_path / "pending.json" and json.loads(path.read_text()) == GOOD
    with pytest.raises(RequestExists, match="a run is already requested"):
        submit_request(tmp_path, {**GOOD, "kind": "training"})
    assert json.loads(path.read_text())["kind"] == "project"


@pytest.mark.parametrize("change", [{"kind": "deploy"}, {"tune": "yes"}, {"scenario": "resend"},
                                    {"pace_seconds": 99}, {"extra": 1}])
def test_bad_requests_are_refused(change):
    with pytest.raises(BadRequest):
        validate_request({**GOOD, **change})


def test_claim_moves_the_file_and_returns_the_request(tmp_path):
    submit_request(tmp_path, GOOD)
    claimed, data = claim_request(tmp_path, tmp_path / "rejected")
    assert data == GOOD and claimed.parent == tmp_path and claimed.name.startswith("claimed-")
    assert not (tmp_path / "pending.json").exists()
    assert claim_request(tmp_path, tmp_path / "rejected") is None


def test_a_bad_file_is_rejected_with_a_reason(tmp_path):
    (tmp_path / "pending.json").write_text(json.dumps({"kind": "deploy"}))
    old = time.time() - 5
    os.utime(tmp_path / "pending.json", (old, old))
    with pytest.raises(BadRequest):
        claim_request(tmp_path, tmp_path / "rejected")
    reasons = list((tmp_path / "rejected").glob("*.reason.txt"))
    assert len(reasons) == 1 and "kind" in reasons[0].read_text()


def test_a_half_written_file_waits_for_the_next_tick(tmp_path):
    (tmp_path / "pending.json").write_text("{")
    assert claim_request(tmp_path, tmp_path / "rejected") is None
    assert (tmp_path / "pending.json").exists()


def test_pending_age(tmp_path):
    assert pending_age_seconds(tmp_path) is None
    submit_request(tmp_path, GOOD)
    assert 0 <= pending_age_seconds(tmp_path) < 5
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/core/test_requests.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'churnguard.core.requests'`.

- [ ] **Step 3: Write `src/churnguard/core/requests.py`**

```python
"""The request file (STAGE_PIPELINE_PLAN.md 7.4, decision 2). The Pipeline run page creates
landing/requests/pending.json with O_CREAT | O_EXCL (the fixed name is the double-click guard); the watcher
claims it by renaming it, then the runner moves it to runs/<run_id>/request.json."""
from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

from churnguard.core.landing import move_rejected

PENDING = "pending.json"
REQUEST_KINDS = ("project", "training", "scoring")
SCENARIOS = ("steady", "data_drift", "silent_decay", "broken_file")
MAX_PACE_SECONDS = 10.0
HALF_WRITTEN_GRACE_SECONDS = 2.0


class RequestExists(RuntimeError):
    pass


class BadRequest(ValueError):
    pass


def validate_request(data: Mapping) -> dict:
    keys = {"kind", "tune", "scenario", "pace_seconds"}
    if not isinstance(data, Mapping) or set(data) != keys:
        raise BadRequest(f"a request has exactly the keys {sorted(keys)}")
    if data["kind"] not in REQUEST_KINDS:
        raise BadRequest(f"kind {data['kind']!r} is not one of {REQUEST_KINDS}")
    if not isinstance(data["tune"], bool):
        raise BadRequest("tune must be true or false")
    if data["scenario"] not in SCENARIOS:
        raise BadRequest(f"scenario {data['scenario']!r} is not one of {SCENARIOS}")
    pace = data["pace_seconds"]
    if isinstance(pace, bool) or not isinstance(pace, int | float) or not 0 <= pace <= MAX_PACE_SECONDS:
        raise BadRequest(f"pace_seconds must be a number from 0 to {MAX_PACE_SECONDS:g}")
    return {"kind": data["kind"], "tune": data["tune"], "scenario": data["scenario"], "pace_seconds": pace}


def submit_request(requests_dir: Path, request: Mapping) -> Path:
    data = validate_request(request)
    requests_dir.mkdir(parents=True, exist_ok=True)
    path = requests_dir / PENDING
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        raise RequestExists("a run is already requested") from None
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(data, handle)
    return path


def pending_age_seconds(requests_dir: Path) -> float | None:
    path = requests_dir / PENDING
    return time.time() - path.stat().st_mtime if path.exists() else None


def claim_request(requests_dir: Path, rejected_dir: Path) -> tuple[Path, dict] | None:
    """(claimed path, request) or None when there is nothing to claim yet. A bad request moves to
    rejected_dir with a reason and raises BadRequest."""
    path = requests_dir / PENDING
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        if (pending_age_seconds(requests_dir) or 0) < HALF_WRITTEN_GRACE_SECONDS:
            return None
        raw = None
    claimed = requests_dir / f"claimed-{datetime.now(UTC):%Y%m%d-%H%M%S-%f}.json"
    os.replace(path, claimed)
    try:
        return claimed, validate_request(raw)
    except BadRequest as exc:
        move_rejected(claimed, rejected_dir, f"request refused: {exc}")
        raise
```

- [ ] **Step 4: Run**

Run: `uv run pytest tests/core/test_requests.py -v`
Expected: `10 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/churnguard/core/requests.py tests/core/test_requests.py
git commit -q -m "feat(core): request file with exclusive create, validation and claim
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task D7: Runner for all three run kinds (`_execute`, `run_scoring`, `run_project`, `run_next_month`)

**Files:**
- Modify: `src/churnguard/core/runner.py`
- Test: `tests/core/test_runner_kinds.py`

- [ ] **Step 1: Write the failing test `tests/core/test_runner_kinds.py`**

```python
import io
import json
from types import SimpleNamespace

from churnguard.core.events import MemoryEventSink
from churnguard.core.paths import Paths
from churnguard.core.runner import RunOptions, StageFailed, run_project, run_scoring, run_training


class StoreStub:
    def __init__(self):
        self.rows, self.lock_depth, self.n = {}, 0, 0

    def acquire_lock(self):
        self.lock_depth += 1

    def release_lock(self):
        self.lock_depth -= 1

    def reap_stale(self):
        return []

    def open_run(self, run_type, triggered_by, config_sha256, code_version):
        from datetime import UTC, datetime
        self.n += 1
        rid = f"{self.n:08x}-0000-4000-8000-000000000000"
        self.rows[rid] = {"type": run_type, "trigger": triggered_by, "status": "running"}
        return rid, datetime(2027, 1, 19, 10, 0, self.n, tzinfo=UTC)

    def set_run_dir(self, rid, run_dir):
        self.rows[rid]["dir"] = run_dir

    def close_completed(self, rid, model_version_id=None):
        self.rows[rid]["status"] = "completed"

    def close_failed(self, rid, stage, step, message):
        self.rows[rid].update(status="failed", stage=stage, message=message)


def _loader(fail: str | None = None, alert: str | None = None):
    def load(spec):
        def run(ctx):
            first = ctx.spec.steps[0] if ctx.spec.name != "stage7-monitoring" else "drift_data"
            with ctx.step(first) as s:
                s.detail = f"{spec.name} ran"
            if spec.name == fail:
                raise StageFailed("boom", "x")
            if spec.name == alert:
                ctx.alert = True
            ctx.model_version_id = 7 if spec.name == "stage5-evaluation_registry" else ctx.model_version_id
        return SimpleNamespace(run=run)
    return load


def _landed(paths, name="customers_2027-01-19.csv"):
    paths.incoming_dir.mkdir(parents=True, exist_ok=True)
    (paths.incoming_dir / name).write_text("CustomerID\n")
    return paths.incoming_dir / name


def test_a_scoring_run_has_stages_6_to_8_and_a_file_trigger(tmp_path):
    store, paths, out = StoreStub(), Paths(work=tmp_path), io.StringIO()
    result = run_scoring(_landed(paths), RunOptions(triggered_by="file_arrival"), paths=paths, out=out,
                         run_store=store, event_sink=MemoryEventSink(), stage_loader=_loader())
    assert result.status == "completed" and list(result.levels) == ["stage6-batch_scoring", "stage7-monitoring",
                                                                       "stage8-reporting"]
    row = next(iter(store.rows.values()))
    assert row["type"] == "scoring" and row["trigger"] == "file_arrival" and "_scoring_" in row["dir"]
    manifest = json.loads((result.run_dir / "stage6-batch_scoring" / "manifest.json").read_text())
    assert manifest["config"]["file"] == "config/pipeline.yaml"


def test_an_outcomes_file_runs_stages_7_and_8(tmp_path):
    paths = Paths(work=tmp_path)
    result = run_scoring(_landed(paths, "outcomes_2027-02-18.csv"), paths=paths, out=io.StringIO(),
                         run_store=StoreStub(), event_sink=MemoryEventSink(), stage_loader=_loader())
    assert list(result.levels) == ["stage7-monitoring", "stage8-reporting"] and result.run_dir.name.count("_labels_")


def test_an_alert_gives_exit_2(tmp_path):
    paths = Paths(work=tmp_path)
    result = run_scoring(_landed(paths), paths=paths, out=io.StringIO(), run_store=StoreStub(),
                         event_sink=MemoryEventSink(), stage_loader=_loader(alert="stage7-monitoring"))
    assert result.exit_code == 2


def test_the_request_file_moves_into_the_run_folder(tmp_path):
    paths = Paths(work=tmp_path)
    claimed = tmp_path / "claimed.json"
    claimed.write_text('{"kind": "training"}')
    result = run_training(RunOptions(request_file=str(claimed), mlflow=False), paths=paths, out=io.StringIO(),
                          run_store=StoreStub(), event_sink=MemoryEventSink(), stage_loader=_loader())
    assert (result.run_dir / "request.json").read_text() == '{"kind": "training"}' and not claimed.exists()


def test_project_runs_training_then_the_simulated_month_under_one_lock(tmp_path):
    store, paths, out = StoreStub(), Paths(work=tmp_path), io.StringIO()
    depths = []

    def simulate(scenario, **kwargs):
        depths.append(store.lock_depth)
        return [_landed(paths, "outcomes_2027-02-18.csv"), _landed(paths, "customers_2027-02-18.csv")]

    result = run_project(RunOptions(mlflow=False), simulate=simulate, paths=paths, out=out, run_store=store,
                         event_sink=MemoryEventSink(), stage_loader=_loader())
    assert [r["type"] for r in store.rows.values()] == ["training", "labels", "scoring"]
    assert depths == [1] and store.lock_depth == 0 and result.exit_code == 0
    assert "ChurnGuard run project" in out.getvalue()


def test_a_failed_training_blocks_the_scoring_stages(tmp_path):
    store, paths, out = StoreStub(), Paths(work=tmp_path), io.StringIO()
    result = run_project(RunOptions(mlflow=False), simulate=lambda *a, **k: [], paths=paths, out=out,
                         run_store=store, event_sink=MemoryEventSink(),
                         stage_loader=_loader(fail="stage5-evaluation_registry"))
    text = out.getvalue()
    assert result.exit_code == 1 and result.scoring is None and len(store.rows) == 1
    assert "--- stage6-batch_scoring" in text and "BLOCKED (stage5-evaluation_registry failed)" in text
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/core/test_runner_kinds.py -v`
Expected: FAIL, `ImportError: cannot import name 'run_scoring'`.

- [ ] **Step 3: Change `src/churnguard/core/runner.py`**

(a) `RunOptions` gets four fields (append after `command`):
```python
    source_file: str | None = None      # scoring and labels runs: the landed file
    triggered_by: str = "manual"        # manual | file_arrival (run_trigger enum)
    scenario: str = "steady"            # simulator scenario for run_project and run_next_month
    request_file: str | None = None     # claimed request; moved to runs/<run_id>/request.json
```
(b) `StageContext.__init__` gets one line at the end: `self.model_config: ModelConfig | None = None`.
(c) `_run_stage` gets a keyword argument `model_config: ModelConfig | None = None` and sets `ctx.model_config = model_config` right after `ctx` is built.
(d) Imports at the top: `import json`, `import os`, `from collections.abc import Callable, Sequence`, `from dataclasses import replace` (next to P1's `dataclass` import), `load_pipeline_config` added to the existing `churnguard.core.config` import, and `from churnguard.core.landing import kind_of`.
(e) Replace `run_training` and `run_project` with the code below (the loop body is P1's, unchanged except the kind, the trigger, the request move and `model_config`).

```python
@dataclass
class ProjectResult:
    training: RunResult | None
    labels: RunResult | None
    scoring: RunResult | None
    exit_code: int


def _db_handles(settings, options, run_store, event_sink):
    conn = None
    if run_store is None or event_sink is None:
        from churnguard.core.db import PgRunStore, connect
        settings = settings or load_settings()
        conn = connect(settings, "app", settings.database(options.database), autocommit=True)
        run_store = run_store or PgRunStore(conn)
        event_sink = event_sink or PgEventSink(conn)
    return settings, conn, run_store, event_sink


def _execute(kind: str, options: RunOptions, *, config: ModelConfig, model_config: ModelConfig | None,
             settings: Settings | None, paths: Paths, out: TextIO | None, run_store: RunStore | None,
             event_sink: EventSink | None, stage_loader: StageLoader) -> RunResult:
    """One run of any kind: lock, reap, open the batch_runs row, run the stages, close the row."""
    if options.to_stage is not None and options.to_stage not in RUN_KINDS[kind]:
        raise ValueError(f"--to {options.to_stage}: a {kind} run has stages {RUN_KINDS[kind]}")
    renderer = TerminalRenderer(out, options.pace_seconds)
    specs = [s for s in stages_for(kind) if options.to_stage is None or s.number <= options.to_stage]
    settings, conn, run_store, event_sink = _db_handles(settings, options, run_store, event_sink)
    code = code_info(paths)
    run_store.acquire_lock()
    try:
        reaped = run_store.reap_stale()
        batch_run_id, started_at = run_store.open_run(kind, options.triggered_by, config.config_sha256,
                                                      code.get("git_sha"))
        run_id = make_run_id(kind, batch_run_id, started_at)
        run_dir = paths.run_dir(run_id)
        run_dir.mkdir(parents=True)
        run_store.set_run_dir(batch_run_id, f"runs/{run_id}/")
        if options.request_file:
            os.replace(options.request_file, run_dir / "request.json")
        run = RunInfo(run_id, batch_run_id, kind, run_dir, options, code)
        events = EventWriter(event_sink, batch_run_id)
        for stale in reaped:
            events.reap(stale)
        renderer.lines(run_header(HEADER_LABEL.get(options.command, options.command), kind, run_id,
                                  config.config_sha256, code.get("git_sha")))
        levels: dict[str, str] = {}
        alert = False
        model_version_id = None
        for position, spec in enumerate(specs, start=1):
            manifest, ctx = _run_stage(spec, run, paths, config, settings, events, renderer, position, len(specs),
                                       stage_loader, model_config=model_config)
            levels[spec.name] = manifest.level
            alert = alert or ctx.alert
            model_version_id = ctx.model_version_id or model_version_id
            if manifest.status == "failed":
                remaining = [s.name for s in specs if s.number > spec.number]
                if remaining:
                    renderer.lines(blocked_lines(remaining, spec.name))
                err = manifest.error or {}
                run_store.close_failed(batch_run_id, spec.name, err.get("failed_step"), err.get("message", "failed"))
                renderer.lines([footer_failed(run_id, spec.name, f"make {options.command}")])
                return RunResult(run_id, batch_run_id, run_dir, "failed", EXIT_ERROR, levels, spec.name,
                                 model_version_id)
        run_store.close_completed(batch_run_id)
        exit_code = EXIT_ALERT if alert else EXIT_OK
        worst = max(levels.values(), key=_LEVEL_RANK.__getitem__, default="ok")
        renderer.lines([footer_done(run_id, worst, exit_code)])
        return RunResult(run_id, batch_run_id, run_dir, "completed", exit_code, levels, None, model_version_id)
    finally:
        run_store.release_lock()
        if conn is not None:
            conn.close()


def run_training(options: RunOptions | None = None, *, settings: Settings | None = None, paths: Paths | None = None,
                 out: TextIO | None = None, run_store: RunStore | None = None, event_sink: EventSink | None = None,
                 stage_loader: StageLoader = load_stage_module) -> RunResult:
    options = options or RunOptions()
    paths = paths or Paths()
    config = load_model_config(paths.model_config, options.config_overrides)
    return _execute("training", options, config=config, model_config=None, settings=settings, paths=paths, out=out,
                    run_store=run_store, event_sink=event_sink, stage_loader=stage_loader)


def run_scoring(source_file: Path | str, options: RunOptions | None = None, *, settings: Settings | None = None,
                paths: Paths | None = None, out: TextIO | None = None, run_store: RunStore | None = None,
                event_sink: EventSink | None = None, stage_loader: StageLoader = load_stage_module) -> RunResult:
    """Stages 6 to 8 for a customers file, 7 to 8 for an outcomes file (the kind comes from the file name)."""
    paths = paths or Paths()
    options = replace(options or RunOptions(command="score"), source_file=str(source_file))
    config = load_pipeline_config(paths.pipeline_config, options.config_overrides)
    model_config = load_model_config(paths.model_config)
    return _execute(kind_of(source_file), options, config=config, model_config=model_config, settings=settings,
                    paths=paths, out=out, run_store=run_store, event_sink=event_sink, stage_loader=stage_loader)


Simulate = Callable[..., list[Path]]


def _default_simulate(scenario: str, *, settings: Settings | None, paths: Paths, database: str) -> list[Path]:
    from churnguard.simulator.drops import simulate_next_month   # built in Task E10
    return simulate_next_month(scenario, settings=settings, paths=paths, database=database)


def _worst_exit(results: Sequence[RunResult | None]) -> int:
    codes = [r.exit_code for r in results if r is not None]
    return EXIT_ERROR if EXIT_ERROR in codes else (EXIT_ALERT if EXIT_ALERT in codes else EXIT_OK)


def _score_month(options, simulate, settings, paths, out, run_store, event_sink, stage_loader):
    files = simulate(options.scenario, settings=settings, paths=paths, database=options.database)
    follow = replace(options, request_file=None, to_stage=None, config_overrides=None)
    results: dict[str, RunResult] = {}
    for path in files:
        results[kind_of(path)] = run_scoring(path, follow, settings=settings, paths=paths, out=out,
                                             run_store=run_store, event_sink=event_sink, stage_loader=stage_loader)
    return results.get("labels"), results.get("scoring")


def run_project(options: RunOptions | None = None, *, promote_when_none: bool = False, simulate: Simulate | None = None,
                settings: Settings | None = None, paths: Paths | None = None, out: TextIO | None = None,
                run_store: RunStore | None = None, event_sink: EventSink | None = None,
                stage_loader: StageLoader = load_stage_module) -> ProjectResult:
    """Run project (decision 3): a training run, then the simulator drops the next month, then its labels run
    (when it has an outcomes file) and its scoring run, all under one held run lock. promote_when_none is the
    CLI's `run --promote-when-none` only; the dashboard never promotes."""
    options = replace(options or RunOptions(), command="project")
    paths = paths or Paths()
    settings, conn, run_store, event_sink = _db_handles(settings, options, run_store, event_sink)
    run_store.acquire_lock()
    try:
        training = run_training(options, settings=settings, paths=paths, out=out, run_store=run_store,
                                event_sink=event_sink, stage_loader=stage_loader)
        if training.status == "failed":
            TerminalRenderer(out, 0.0).lines(blocked_lines([s.name for s in stages_for("scoring")], training.failed_stage))
            return ProjectResult(training, None, None, EXIT_ERROR)
        if promote_when_none and training.model_version_id is not None:
            from churnguard.core.registry import promote_if_none
            note = promote_if_none(settings, options.database, training.model_version_id, actor="make project")
            TerminalRenderer(out, 0.0).lines([note])
        labels, scoring = _score_month(options, simulate or _default_simulate, settings, paths, out, run_store,
                                       event_sink, stage_loader)
        return ProjectResult(training, labels, scoring, _worst_exit([training, labels, scoring]))
    finally:
        run_store.release_lock()
        if conn is not None:
            conn.close()


def run_next_month(options: RunOptions | None = None, *, simulate: Simulate | None = None,
                   settings: Settings | None = None, paths: Paths | None = None, out: TextIO | None = None,
                   run_store: RunStore | None = None, event_sink: EventSink | None = None,
                   stage_loader: StageLoader = load_stage_module) -> ProjectResult:
    """The dashboard's "Score next month": simulate, then the labels and scoring runs."""
    options = replace(options or RunOptions(), command="score")
    paths = paths or Paths()
    settings, conn, run_store, event_sink = _db_handles(settings, options, run_store, event_sink)
    run_store.acquire_lock()
    try:
        labels, scoring = _score_month(options, simulate or _default_simulate, settings, paths, out, run_store,
                                       event_sink, stage_loader)
        return ProjectResult(None, labels, scoring, _worst_exit([labels, scoring]))
    finally:
        run_store.release_lock()
        if conn is not None:
            conn.close()
```

Notes: `run_project` passes `run_store` into `run_training`, so `_execute` re-acquires the session lock (Postgres session advisory locks are re-entrant) and releases one level; the project keeps holding it between runs, so the watcher cannot take the simulated files. The P1 training tests still pass because `run_training` keeps its signature and behaviour. Remove the P1 `run_project` message "stages 6 to 8 arrive in P3 and P4". In `cli.py` `_cmd_train` keeps working because `ProjectResult` has `exit_code`. `promote_if_none` arrives in Task D8; until then the import sits inside the branch and no test passes `promote_when_none`.

- [ ] **Step 4: Run the new test and every P1 runner test**

Run: `uv run pytest tests/core -v`
Expected: `test_runner_kinds.py` `6 passed`; every P1 test in `tests/core` still passes.

- [ ] **Step 5: Commit**

```bash
git add src/churnguard/core/runner.py tests/core/test_runner_kinds.py
git commit -q -m "feat(runner): scoring and labels runs, run_project and run_next_month under one lock
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task D8: `core/registry.py` and the `promote` command

**Files:**
- Create: `src/churnguard/core/registry.py`, `tests/core/test_registry.py`
- Modify: `src/churnguard/cli.py`, `tests/core/test_cli.py`

- [ ] **Step 1: Write the failing test `tests/core/test_registry.py`**

```python
import pytest
from ops_helpers import insert_model_version

from churnguard.core.db import connect
from churnguard.core.registry import PromotionError, production_row, promote

pytestmark = pytest.mark.db


def test_production_row_and_promote(settings, test_db):
    with connect(settings, "admin", test_db) as conn:
        conn.execute("UPDATE model_versions SET stage = 'archived', archived_at = now() WHERE stage = 'production'")
        assert production_row(conn) is None
        mv = insert_model_version(conn, "v9.0.0")
        assert promote(conn, "v9.0.0", "pytest", "test", commit=False) == mv
        row = production_row(conn)
        assert row["version"] == "v9.0.0" and row["decision_threshold"] == 0.3
        assert row["metrics"]["test_scoreable"]["recall"] == 0.72
        with pytest.raises(PromotionError, match="only a staging model"):
            promote(conn, "v9.0.0", "pytest", "again", commit=False)
        conn.rollback()
```

Append to `tests/core/test_cli.py`:
```python
def test_promote_and_score_are_commands():
    from churnguard.cli import build_parser
    args = build_parser().parse_args(["promote", "v2.0.0", "--reason", "demo"])
    assert args.version == "v2.0.0" and args.actor == "cli" and args.reason == "demo"
    args = build_parser().parse_args(["score", "landing/incoming/customers_2027-01-19.csv", "--pace", "1"])
    assert args.file.endswith(".csv") and args.pace == 1.0
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/core/test_registry.py tests/core/test_cli.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'churnguard.core.registry'` and `invalid choice: 'promote'`.

- [ ] **Step 3: Write `src/churnguard/core/registry.py`**

```python
"""Deployment truth in model_versions (STAGE_PIPELINE_PLAN.md 2.4): which model is in production, and
promotion through the SQL function promote_model() (one transaction, two registry events)."""
from __future__ import annotations

import psycopg

from churnguard.core.config import Settings

PRODUCTION_SQL = (
    "SELECT model_version_id, version, artifact_dir, model_sha256, bundle_sha256, reference_profile_sha256, "
    "decision_threshold, medium_floor, threshold_method, metrics, cost_fn_eur, cost_fp_eur, promoted_at "
    "FROM model_versions WHERE stage = 'production'"
)


class PromotionError(RuntimeError):
    pass


def production_row(conn) -> dict | None:
    cur = conn.execute(PRODUCTION_SQL)
    row = cur.fetchone()
    if row is None:
        return None
    out = dict(zip([d.name for d in cur.description], row, strict=True))
    out["cost_fn_eur"], out["cost_fp_eur"] = float(out["cost_fn_eur"]), float(out["cost_fp_eur"])
    return out


def staging_versions(conn) -> list[str]:
    return [r[0] for r in conn.execute("SELECT version FROM model_versions WHERE stage = 'staging' ORDER BY "
                                       "registered_at")]


def promote(conn, version: str, actor: str, reason: str, *, commit: bool = True) -> int:
    try:
        model_version_id = conn.execute("SELECT promote_model(%s, %s, %s)", (version, actor, reason)).fetchone()[0]
    except psycopg.errors.RaiseException as exc:
        conn.rollback()
        raise PromotionError(str(exc).splitlines()[0].removeprefix("promote_model: ")) from None
    if commit:
        conn.commit()
    return model_version_id


def promote_if_none(settings: Settings, database: str, model_version_id: int, *, actor: str) -> str:
    """Promote this model only when nothing is in production (make project). Returns the line to print."""
    from churnguard.core.db import connect
    with connect(settings, "app", settings.database(database)) as conn:
        current = production_row(conn)
        version = conn.execute("SELECT version FROM model_versions WHERE model_version_id = %s",
                               (model_version_id,)).fetchone()[0]
        if current is not None:
            return f"production stays {current['version']} (make project promotes only when none is in production)"
        promote(conn, version, actor, "first production model for make project")
        return f"promoted {version} to production (no model was in production)"
```

- [ ] **Step 4: Add `promote` and `score` to `src/churnguard/cli.py`**

In `build_parser()` (before `status`):
```python
    promote = sub.add_parser("promote", help="move a staging model to production (archives the current one)")
    promote.add_argument("version")
    promote.add_argument("--actor", default="cli")
    promote.add_argument("--reason", default="promoted from the command line")
    promote.add_argument("--database", choices=["main", "test"], default="main")
    score = sub.add_parser("score", help="stages 6 to 8 for a customers file, 7 to 8 for an outcomes file")
    score.add_argument("file")
    score.add_argument("--pace", type=float, default=0.0, metavar="SECONDS")
    score.add_argument("--database", choices=["main", "test"], default="main")
```
New command functions:
```python
def _cmd_promote(args: argparse.Namespace, out: TextIO) -> int:
    from churnguard.core.config import load_settings
    from churnguard.core.db import connect
    from churnguard.core.registry import PromotionError, production_row, promote
    s = load_settings()
    with connect(s, "app", s.database(args.database)) as conn:
        current = production_row(conn)
        if current is not None and current["version"] == args.version:
            print(f"{args.version} is already in production", file=out)
            return 0
        try:
            promote(conn, args.version, args.actor, args.reason)
        except PromotionError as exc:
            print(f"error: {exc}", file=out)
            return 1
    print(f"{args.version} is now in production"
          + (f"; {current['version']} archived" if current else ""), file=out)
    return 0


def _cmd_score(args: argparse.Namespace, out: TextIO, paths: Paths) -> int:
    from pathlib import Path

    from churnguard.core.runner import RunOptions, run_scoring
    options = RunOptions(pace_seconds=args.pace, database=args.database, command=f"score FILE={args.file}")
    return run_scoring(Path(args.file), options, paths=paths, out=out).exit_code
```
In `main()` add the branches `if args.command == "promote": return _cmd_promote(args, out)` and `if args.command == "score": return _cmd_score(args, out, paths)`, and add `LandingError` (from `churnguard.core.landing`) to the caught exceptions. Change the default `paths = paths or Paths()` to `paths = paths or Paths.from_env()`.

- [ ] **Step 5: Run**

Run: `uv run pytest tests/core/test_registry.py tests/core/test_cli.py -v`
Expected: all pass (`1` registry test, P1 CLI tests plus `1` new).

- [ ] **Step 6: Commit**

```bash
git add src/churnguard/core/registry.py src/churnguard/cli.py tests/core/test_registry.py tests/core/test_cli.py
git commit -q -m "feat: production model lookup, promote command and score command
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task D9: The watcher (`watch.py`): reaper at start, request claim, landed files

**Files:**
- Create: `src/churnguard/watch.py`, `tests/watch/test_watch.py`, `tests/watch/test_reaper_kill.py`
- Modify: `src/churnguard/cli.py`

- [ ] **Step 1: Write the failing unit test `tests/watch/test_watch.py`**

```python
import json

import pytest

from churnguard.core.paths import Paths
from churnguard.core.requests import submit_request
from churnguard.watch import Runners, Watcher

GOOD = {"kind": "project", "tune": True, "scenario": "data_drift", "pace_seconds": 2}


class Calls:
    def __init__(self):
        self.calls = []

    def runners(self):
        def record(name):
            def f(*args, **kwargs):
                self.calls.append((name, args, kwargs))
                return type("R", (), {"exit_code": 0})()
            return f
        return Runners(project=record("project"), training=record("training"), next_month=record("next_month"),
                       scoring=record("scoring"))


def _watcher(tmp_path, calls, processed=None):
    return Watcher(paths=Paths(work=tmp_path), settings=None, runners=calls.runners(),
                   lock_probe=lambda: True, processed_by=lambda sha: processed)


def test_idle_when_nothing_waits(tmp_path):
    assert _watcher(tmp_path, Calls()).poll_once() == "idle"


def test_a_request_starts_its_run_with_its_options(tmp_path):
    calls = Calls()
    submit_request(Paths(work=tmp_path).requests_dir, GOOD)
    assert _watcher(tmp_path, calls).poll_once() == "request"
    name, _, kwargs = calls.calls[0]
    options = kwargs["options"] if "options" in kwargs else calls.calls[0][1][0]
    assert name == "project" and options.tune and options.scenario == "data_drift" and options.pace_seconds == 2
    assert options.request_file.endswith(".json") and options.triggered_by == "manual"


def test_a_landed_file_starts_a_file_arrival_run(tmp_path):
    calls = Calls()
    paths = Paths(work=tmp_path)
    paths.incoming_dir.mkdir(parents=True)
    (paths.incoming_dir / "customers_2027-01-19.csv").write_text("CustomerID\nA\n")
    assert _watcher(tmp_path, calls).poll_once() == "file"
    name, args, kwargs = calls.calls[0]
    assert name == "scoring" and args[0].name == "customers_2027-01-19.csv"
    assert kwargs["options"].triggered_by == "file_arrival"


def test_a_duplicate_file_is_refused_without_a_run(tmp_path):
    calls = Calls()
    paths = Paths(work=tmp_path)
    paths.incoming_dir.mkdir(parents=True)
    (paths.incoming_dir / "customers_2027-01-19.csv").write_text("CustomerID\nA\n")
    w = _watcher(tmp_path, calls, processed="runs/20270119-101500_scoring_51aa0f3c/")
    assert w.poll_once() == "rejected" and calls.calls == []
    reason = (paths.rejected_dir / "customers_2027-01-19.csv.reason.txt").read_text()
    assert "duplicate of runs/20270119-101500_scoring_51aa0f3c/" in reason


def test_an_unknown_file_name_is_refused(tmp_path):
    paths = Paths(work=tmp_path)
    paths.incoming_dir.mkdir(parents=True)
    (paths.incoming_dir / "orders.csv").write_text("x")
    assert _watcher(tmp_path, Calls()).poll_once() == "rejected"


def test_busy_while_another_run_holds_the_lock(tmp_path):
    calls = Calls()
    submit_request(Paths(work=tmp_path).requests_dir, GOOD)
    w = Watcher(paths=Paths(work=tmp_path), settings=None, runners=calls.runners(), lock_probe=lambda: False,
                processed_by=lambda sha: None)
    assert w.poll_once() == "busy" and calls.calls == []
    assert json.loads((Paths(work=tmp_path).requests_dir / "pending.json").read_text())["kind"] == "project"


@pytest.mark.db
def test_reap_at_start_marks_running_rows_failed_with_an_event(settings, test_db, tmp_path):
    from churnguard.core.db import connect
    with connect(settings, "app", test_db, autocommit=True) as conn:
        stale = str(conn.execute("INSERT INTO batch_runs (run_type, triggered_by) VALUES ('scoring', "
                                 "'file_arrival') RETURNING batch_run_id").fetchone()[0])
        conn.execute("INSERT INTO pipeline_events (batch_run_id, seq, stage, kind, level, message) VALUES "
                     "(%s, 1, 'stage6-batch_scoring', 'stage_start', 'info', 'started')", (stale,))
    w = Watcher(paths=Paths(work=tmp_path), settings=settings, database="test")
    assert w.reap_at_start() == [stale]
    with connect(settings, "read", test_db) as conn:
        assert conn.execute("SELECT status::text, failed_step FROM batch_runs WHERE batch_run_id = %s",
                            (stale,)).fetchone() == ("failed", "reap")
        assert conn.execute("SELECT seq, step, level::text FROM pipeline_events WHERE batch_run_id = %s "
                            "ORDER BY seq DESC LIMIT 1", (stale,)).fetchone() == (2, "reap", "critical")
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/watch/test_watch.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'churnguard.watch'`.

- [ ] **Step 3: Write `src/churnguard/watch.py`**

```python
"""The watcher (STAGE_PIPELINE_PLAN.md 7.4, RESTRUCTURE_PLAN.md 5.8). At start it reaps stale runs under the
run lock. Then, once per interval: a pending request first, else the oldest landed file. A duplicate or
unknown file and a bad request move to landing/rejected/ with a reason; no run opens for those."""
from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from churnguard.core.config import Settings, load_settings
from churnguard.core.events import Event, PgEventSink
from churnguard.core.hashing import sha256_file
from churnguard.core.landing import LandingError, kind_of, move_rejected, next_landed_file, processed_by
from churnguard.core.paths import Paths
from churnguard.core.requests import BadRequest, claim_request
from churnguard.core.runner import RunOptions, run_next_month, run_project, run_scoring, run_training


@dataclass(frozen=True)
class Runners:
    project: Callable = run_project
    training: Callable = run_training
    next_month: Callable = run_next_month
    scoring: Callable = run_scoring


class Watcher:
    def __init__(self, *, paths: Paths, settings: Settings | None, database: str = "main",
                 out: TextIO | None = None, pace_seconds: float = 0.0, runners: Runners | None = None,
                 lock_probe: Callable[[], bool] | None = None,
                 processed_by: Callable[[str], str | None] | None = None) -> None:
        self.paths = paths
        self.settings = settings
        self.database = database
        self.out = out if out is not None else sys.stdout
        self.pace = pace_seconds
        self.runners = runners or Runners()
        self._lock_probe = lock_probe or self._probe_lock
        self._processed_by = processed_by or self._db_processed_by

    # -- database helpers ------------------------------------------------------------------------------------
    def _connect(self, autocommit: bool = True):
        from churnguard.core.db import connect
        self.settings = self.settings or load_settings()
        return connect(self.settings, "app", self.settings.database(self.database), autocommit)

    def _probe_lock(self) -> bool:
        """True when no other process holds the run lock right now."""
        from churnguard.core.db import PgRunStore, RunLocked
        with self._connect() as conn:
            store = PgRunStore(conn)
            try:
                store.acquire_lock()
            except RunLocked:
                return False
            store.release_lock()
            return True

    def _db_processed_by(self, sha256: str) -> str | None:
        with self._connect() as conn:
            return processed_by(conn, sha256)

    # -- the reaper --------------------------------------------------------------------------------------------
    def reap_at_start(self) -> list[str]:
        """Mark every `running` row failed (failed_step reap) when the lock is free; write one critical event
        on each reaped run (seq = max + 1). A live CLI run holds the lock, so it is never touched."""
        from churnguard.core.db import PgRunStore, RunLocked
        with self._connect() as conn:
            store = PgRunStore(conn)
            try:
                store.acquire_lock()
            except RunLocked:
                return []
            try:
                reaped = store.reap_stale()
                sink = PgEventSink(conn)
                for run_id in reaped:
                    seq = conn.execute("SELECT COALESCE(max(seq), 0) + 1 FROM pipeline_events WHERE batch_run_id = %s",
                                       (run_id,)).fetchone()[0]
                    sink.write(Event(run_id, seq, None, "step", "reap", "critical",
                                     f"stale run {run_id[:8]} marked failed at watcher start; its file is retried",
                                     {"reaped_batch_run_id": run_id}))
                    print(f"reaped stale run {run_id[:8]}", file=self.out, flush=True)
                return reaped
            finally:
                store.release_lock()

    # -- one tick ----------------------------------------------------------------------------------------------
    def _options(self, **fields) -> RunOptions:
        return RunOptions(database=self.database, mlflow=True, **fields)

    def poll_once(self) -> str:
        """idle | busy | request | file | rejected"""
        requests_dir = self.paths.requests_dir
        landed = next_landed_file(self.paths.incoming_dir)
        if not (requests_dir / "pending.json").exists() and landed is None:
            return "idle"
        if not self._lock_probe():
            return "busy"
        try:
            claimed = claim_request(requests_dir, self.paths.rejected_dir)
        except BadRequest as exc:
            print(f"request refused: {exc}", file=self.out, flush=True)
            return "rejected"
        if claimed is not None:
            path, req = claimed
            options = self._options(tune=req["tune"], pace_seconds=req["pace_seconds"], scenario=req["scenario"],
                                    request_file=str(path), triggered_by="manual",
                                    command={"project": "project", "training": "train", "scoring": "score"}[req["kind"]])
            runner = {"project": self.runners.project, "training": self.runners.training,
                      "scoring": self.runners.next_month}[req["kind"]]
            runner(options=options, settings=self.settings, paths=self.paths, out=self.out)
            return "request"
        if landed is None:
            return "idle"
        return self._handle_file(landed)

    def _handle_file(self, path: Path) -> str:
        try:
            kind_of(path)
        except LandingError as exc:
            move_rejected(path, self.paths.rejected_dir, str(exc))
            return "rejected"
        earlier = self._processed_by(sha256_file(path))
        if earlier is not None:
            move_rejected(path, self.paths.rejected_dir, f"duplicate of {earlier}: same sha256, refused")
            return "rejected"
        options = self._options(triggered_by="file_arrival", pace_seconds=self.pace, command="score")
        self.runners.scoring(path, options=options, settings=self.settings, paths=self.paths, out=self.out)
        return "file"

    def run_forever(self, interval: float = 1.0, max_polls: int | None = None) -> None:
        self.reap_at_start()
        polls = 0
        while max_polls is None or polls < max_polls:
            from churnguard.core.db import RunLocked
            try:
                state = self.poll_once()
            except RunLocked:
                state = "busy"
            polls += 1
            if state in ("idle", "busy"):
                time.sleep(interval)
```

Add `watch` to `src/churnguard/cli.py`:
```python
    watch = sub.add_parser("watch", help="reap stale runs, then run requests and landed files as they arrive")
    watch.add_argument("--interval", type=float, default=1.0)
    watch.add_argument("--once", action="store_true", help="one poll, then exit (tests)")
    watch.add_argument("--pace", type=float, default=0.0, metavar="SECONDS", help="pace for file-arrival runs")
    watch.add_argument("--database", choices=["main", "test"], default="main")
```
```python
def _cmd_watch(args: argparse.Namespace, out: TextIO, paths: Paths) -> int:
    from churnguard.core.config import load_settings
    from churnguard.watch import Watcher
    w = Watcher(paths=paths, settings=load_settings(), database=args.database, out=out, pace_seconds=args.pace)
    w.run_forever(args.interval, max_polls=1 if args.once else None)
    return 0
```
and the branch `if args.command == "watch": return _cmd_watch(args, out, paths)`.

- [ ] **Step 4: Write the kill-and-restart test `tests/watch/test_reaper_kill.py`** (P2 acceptance: kill the watcher mid-run, restart, the run is reaped and the file is retried)

```python
import os
import signal
import subprocess
import sys
import time

import pytest
from ops_helpers import landed_customers_file

from churnguard.core.db import connect
from churnguard.core.paths import Paths
from churnguard.watch import Watcher

pytestmark = [pytest.mark.db, pytest.mark.data, pytest.mark.slow]


def _wait(predicate, timeout=60.0):
    end = time.time() + timeout
    while time.time() < end:
        value = predicate()
        if value:
            return value
        time.sleep(0.3)
    raise AssertionError("timed out")


def test_kill_mid_run_then_restart_reaps_and_retries(promoted_model, settings, test_db):
    paths = Paths(work=promoted_model.work)
    path = landed_customers_file(settings, paths, as_of="2027-03-01", prefix="KILL", bad_rows=0)
    env = {**os.environ, "CHURNGUARD_WORK_DIR": str(paths.base)}
    proc = subprocess.Popen([sys.executable, "-m", "churnguard", "watch", "--database", "test", "--pace", "3"],
                            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with connect(settings, "read", test_db, autocommit=True) as conn:
        def running():
            return conn.execute("SELECT batch_run_id::text FROM batch_runs WHERE status = 'running' AND "
                                "source_file LIKE %s", (f"%{path.name}",)).fetchone()
        stale = _wait(running)[0]
        proc.send_signal(signal.SIGKILL)
        proc.wait(timeout=10)
        assert path.exists(), "a killed run must leave its file in incoming/"
        w = Watcher(paths=paths, settings=settings, database="test")
        assert w.reap_at_start() == [stale]
        assert w.poll_once() == "file"
        rows = conn.execute("SELECT status::text, failed_step FROM batch_runs WHERE source_file LIKE %s "
                            "ORDER BY started_at", (f"%{path.name}",)).fetchall()
        assert rows[0] == ("failed", "reap")
        retried = conn.execute("SELECT count(*) FROM predictions p JOIN batch_runs r USING (batch_run_id) "
                               "WHERE r.source_file LIKE %s", (f"%{path.name}",)).fetchone()[0]
        assert retried == 262
        assert not path.exists()
```

This test needs the `promoted_model` fixture and `landed_customers_file` helper from Task D13; write the file now, run it in D13 Step 7.

- [ ] **Step 5: Run the unit tests**

Run: `uv run pytest tests/watch/test_watch.py -v`
Expected: `7 passed` (the reaper test needs `make up`; without Postgres it skips: `6 passed, 1 skipped`).

- [ ] **Step 6: Commit**

```bash
git add src/churnguard/watch.py src/churnguard/cli.py tests/watch
git commit -q -m "feat: watcher with start-up reaper, request claim and landed files
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task D10: stage 6 `model_loader.py` (hash-verified production model) and `reasons.py` (ported)

**Files:**
- Create: `src/churnguard/stages/stage6_batch_scoring/__init__.py` (empty), `model_loader.py`, `reasons.py`, `tests/stage6_batch_scoring/test_loader_reasons.py`

- [ ] **Step 1: Write the failing test `tests/stage6_batch_scoring/test_loader_reasons.py`**

```python
import json

import numpy as np
import pandas as pd
import pytest

from churnguard.core.hashing import sha256_file
from churnguard.stages.stage6_batch_scoring.model_loader import ModelHashMismatch, verify_registry
from churnguard.stages.stage6_batch_scoring.reasons import SourceColumnShap, reason_label, top_reasons

FILES = ("model.ubj", "feature_bundle.json", "reference_profile.json")


def _registry(tmp_path):
    folder = tmp_path / "models" / "registry" / "v2.0.0"
    folder.mkdir(parents=True)
    for name in FILES:
        (folder / name).write_text(name)
    files = {name: sha256_file(folder / name) for name in FILES}
    (folder / "manifest.json").write_text(json.dumps({"format": "churnguard.registry_manifest/1", "files": files}))
    row = {"artifact_dir": "models/registry/v2.0.0", "model_sha256": files["model.ubj"],
           "bundle_sha256": files["feature_bundle.json"], "reference_profile_sha256": files["reference_profile.json"]}
    return folder, row


def test_verify_registry_returns_the_three_hashes(tmp_path):
    folder, row = _registry(tmp_path)
    assert verify_registry(row, tmp_path) == {n: sha256_file(folder / n) for n in FILES}


def test_a_tampered_model_file_is_refused(tmp_path):
    folder, row = _registry(tmp_path)
    (folder / "model.ubj").write_text("tampered")
    with pytest.raises(ModelHashMismatch, match="model.ubj"):
        verify_registry(row, tmp_path)


def test_shap_is_summed_per_source_and_only_positive_reasons_are_kept():
    sources = ["tenure_months", "preferred_payment_mode", "preferred_payment_mode", "complain"]
    grouper = SourceColumnShap(["tenure_months", "preferred_payment_mode", "complain"], sources)
    per = grouper.per_column(np.array([[0.5, -0.2, 0.3, -0.1]]))
    assert per.tolist() == [[0.5, pytest.approx(0.1), -0.1]]
    assert SourceColumnShap.top_positive(per[0], 3) == [0, 1]


def test_reason_labels_use_the_customers_own_value():
    raw = pd.Series({"day_since_last_order": 9.0, "complain": 1, "preferred_payment_mode": "COD", "order_count": 2})
    assert reason_label("day_since_last_order", raw, pd.Series(dtype=float)) == (9, "Days since last order: 9")
    assert reason_label("complain", raw, pd.Series(dtype=float)) == (1, "Filed a complaint")
    assert reason_label("preferred_payment_mode", raw, pd.Series(dtype=float))[1] == "Preferred payment mode: COD"


def test_top_reasons_shape():
    contrib = np.array([[0.4, 0.0, 0.2], [-0.1, -0.2, -0.3]])
    raw = pd.DataFrame({"tenure_months": [2.0, 30.0], "complain": [1, 0], "cashback_amount": [100.0, 200.0],
                        "order_count": [2.0, 3.0]})
    eng = pd.DataFrame(index=raw.index)
    out = top_reasons(contrib, ["tenure_months", "complain", "cashback_amount"], raw, eng, k=3)
    assert [r["feature"] for r in out[0]] == ["tenure_months", "cashback_amount"] and out[1] == []
    assert set(out[0][0]) == {"feature", "label", "value", "shap"}
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/stage6_batch_scoring/test_loader_reasons.py -v`
Expected: FAIL, `ModuleNotFoundError`.

- [ ] **Step 3: Write `src/churnguard/stages/stage6_batch_scoring/model_loader.py`**

```python
"""Load the production model from models/registry/<version>/ after checking every hash against
model_versions and the registry manifest (STAGE_PIPELINE_PLAN.md 5.6 step 4)."""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import xgboost as xgb

from churnguard.core.hashing import sha256_file
from churnguard.stages.stage3_feature_engineering.bundle import FeatureBundle

CHECKED = {"model.ubj": "model_sha256", "feature_bundle.json": "bundle_sha256",
           "reference_profile.json": "reference_profile_sha256"}


class ModelHashMismatch(RuntimeError):
    pass


@dataclass(frozen=True)
class LoadedModel:
    model_version_id: int
    version: str
    folder: Path
    booster: xgb.Booster
    bundle: FeatureBundle
    threshold: float
    medium_floor: float
    method: str
    hashes: dict[str, str]


def verify_registry(row: Mapping, base: Path) -> dict[str, str]:
    """sha256 of the three files, checked against the DB row and the registry manifest.json."""
    folder = Path(base) / row["artifact_dir"]
    manifest_path = folder / "manifest.json"
    if not manifest_path.exists():
        raise ModelHashMismatch(f"{row['artifact_dir']}/manifest.json is missing")
    listed = json.loads(manifest_path.read_text(encoding="utf-8"))["files"]
    out: dict[str, str] = {}
    for name, column in CHECKED.items():
        path = folder / name
        if not path.exists():
            raise ModelHashMismatch(f"{row['artifact_dir']}/{name} is missing")
        digest = sha256_file(path)
        for label, expected in (("model_versions", row[column]), ("registry manifest", listed.get(name))):
            if digest != expected:
                raise ModelHashMismatch(f"{row['artifact_dir']}/{name} sha256 {digest[:8]} differs from {label} "
                                        f"({str(expected)[:8]})")
        out[name] = digest
    return out


def load_production(row: Mapping, base: Path) -> LoadedModel:
    hashes = verify_registry(row, base)
    folder = Path(base) / row["artifact_dir"]
    booster = xgb.Booster()
    booster.load_model(str(folder / "model.ubj"))
    return LoadedModel(row["model_version_id"], row["version"], folder, booster,
                       FeatureBundle.load(folder / "feature_bundle.json"), float(row["decision_threshold"]),
                       float(row["medium_floor"]), row["threshold_method"], hashes)
```

- [ ] **Step 4: Write `src/churnguard/stages/stage6_batch_scoring/reasons.py`**

Port `AGENTIC/explain/reasons.py` as follows, English only: `LABELS` lines 17-46 keeping only the English string of each pair (so `LABELS = {"gender": "Gender", ...}`), `INPUTS` lines 47-56 verbatim, `INPUT_FORMAT` lines 57-66 English only, `FLAGS` and `PER_ORDER` lines 67-68 verbatim, `SourceColumnShap` lines 71-96 verbatim. Replace `ReasonText` (98-151) with the function below, which is the same logic with the German branch removed. The module docstring:

```python
"""Per-customer reasons (ported from AGENTIC/explain/reasons.py, English only). The SHAP values of every model
input that comes from one source column are summed into one contribution per column; columns are ranked and only
positive ones are kept; each is rendered with the customer's own value."""
```

and these two functions at the end:

```python
def _number(value) -> str:
    if value is None or pd.isna(value):
        return "missing"
    v = float(value)
    return str(int(v)) if v.is_integer() else f"{v:.2f}"


def _plain(value):
    if value is None or pd.isna(value):
        return None
    return int(value) if float(value).is_integer() else round(float(value), 6)


def reason_label(group: str, raw: pd.Series, engineered: pd.Series) -> tuple[object, str]:
    """(value, label): the customer's raw value for a source column, the engineered value for a multi-source
    feature (with its inputs in brackets)."""
    if group == "complain":
        filed = int(raw[group]) == 1
        return int(raw[group]), "Filed a complaint" if filed else "No complaint filed"
    label = LABELS.get(group, group.replace("_", " ").capitalize())
    if group in raw.index:
        value = raw[group]
        if isinstance(value, str):
            return value, f"{label}: {value}"
        return _plain(value), f"{label}: {_number(value)}"
    value = engineered.get(group)
    if group in FLAGS and value is not None and not pd.isna(value):
        shown = ("no", "yes")[int(value)]
    elif group in PER_ORDER and raw.get("order_count") == 0:
        shown = "n/a"
    else:
        shown = _number(value)
    parts = []
    for column in INPUTS.get(group, ()):
        if column == "complain":
            parts.append(("no complaint", "complaint")[int(raw[column])])
        else:
            parts.append(INPUT_FORMAT[column].format(_number(raw[column])))
    return _plain(value), f"{label}: {shown}" + (f" ({', '.join(parts)})" if parts else "")


def top_reasons(contrib: np.ndarray, sources: list[str], raw: pd.DataFrame, engineered: pd.DataFrame,
                k: int = 3) -> list[list[dict]]:
    """For each row: up to k {feature, label, value, shap} objects, the source columns that raise the risk most."""
    grouper = SourceColumnShap(list(dict.fromkeys(sources)), sources)
    per_col = grouper.per_column(contrib)
    out = []
    for i in range(len(contrib)):
        reasons = []
        for j in SourceColumnShap.top_positive(per_col[i], k):
            group = grouper.columns[j]
            eng_row = engineered.iloc[i] if len(engineered.columns) else pd.Series(dtype=float)
            value, label = reason_label(group, raw.iloc[i], eng_row)
            reasons.append({"feature": group, "label": label, "value": value, "shap": round(float(per_col[i, j]), 6)})
        out.append(reasons)
    return out
```

`LABELS["day_since_last_order"]` must read `"Days since last order"` (the AGENTIC English text), which the test asserts.

- [ ] **Step 5: Run**

Run: `uv run pytest tests/stage6_batch_scoring/test_loader_reasons.py -v`
Expected: `5 passed`.

- [ ] **Step 6: Commit**

```bash
git add src/churnguard/stages/stage6_batch_scoring tests/stage6_batch_scoring/test_loader_reasons.py
git commit -q -m "feat(stage6): hash-verified model loader and per-customer SHAP reasons
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task D11: stage 6 `scorer.py` (live frame, chunks, snapshot) with the parity test

**Files:**
- Create: `src/churnguard/stages/stage6_batch_scoring/scorer.py`, `tests/stage6_batch_scoring/test_scorer.py`
- Modify: `src/churnguard/core/training_rows.py` (`dataset_in_use`)

- [ ] **Step 1: Write the failing test `tests/stage6_batch_scoring/test_scorer.py`**

```python
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from churnguard.core.contract.customers import INPUT_COLUMNS
from churnguard.stages.stage3_feature_engineering.bundle import FeatureBundle
from churnguard.stages.stage6_batch_scoring.scorer import live_frame, score_frame, score_in_chunks, snapshot


def test_live_frame_uses_the_training_dtypes():
    rows = pd.DataFrame([{"customer_id": "C-1", "gender": "Male", "city_tier": 1, "marital_status": "Single",
                          "preferred_payment_mode": "UPI", "preferred_login_device": "Computer",
                          "preferred_order_cat": "Fashion", "tenure_months": Decimal("4.0"), "order_count": 2,
                          "day_since_last_order": None, "hour_spend_on_app": Decimal("3.0"), "number_of_address": 2,
                          "number_of_device_registered": 3, "coupon_used": 1, "cashback_amount": Decimal("150.25"),
                          "order_amount_hike_from_last_year": Decimal("12.00"), "warehouse_to_home": Decimal("9.0"),
                          "satisfaction_score": 3, "complain": True}])
    frame = live_frame(rows)
    assert list(frame.columns) == ["customer_id", *INPUT_COLUMNS]
    assert frame["complain"].dtype == np.int64 and frame["city_tier"].dtype == np.int64
    assert frame["tenure_months"].dtype == np.float64 and np.isnan(frame.loc[0, "day_since_last_order"])
    snap = snapshot(frame.iloc[0])
    assert set(snap) == {*INPUT_COLUMNS, "imputed"} and snap["imputed"] == ["day_since_last_order"]
    assert snap["cashback_amount"] == 150.25 and snap["complain"] == 1


@pytest.mark.db
@pytest.mark.data
def test_live_scores_equal_the_stage5_test_predictions(training_run_factory):
    """The batch scorer reproduces the training-time test probabilities (same bundle, same booster)."""
    result, _ = training_run_factory(5)
    stage3 = result.run_dir / "stage3-feature_engineering"
    stage4 = result.run_dir / "stage4-training"
    stage5 = result.run_dir / "stage5-evaluation_registry"
    bundle = FeatureBundle.load(stage3 / "feature_bundle.json")
    booster = xgb.Booster()
    booster.load_model(str(stage4 / "model.ubj"))
    expected = pd.read_parquet(stage5 / "test_predictions.parquet")   # customer_id, churn, probability, ...
    from churnguard.core.config import load_settings
    from churnguard.core.db import connect
    from churnguard.core.training_rows import dataset_in_use, load_frame
    s = load_settings()
    with connect(s, "app", s.test_db) as conn:
        frame = load_frame(conn, dataset_in_use(conn))
    test = frame[frame["split"] == "test"].drop(columns=["churn", "split"]).reset_index(drop=True)
    scored = score_frame(bundle, booster, live_frame(test), k=3)
    got = pd.Series(scored.probability, index=[int(c) for c in scored.customer_ids])
    want = expected.set_index("customer_id")["probability"]
    np.testing.assert_allclose(got.loc[want.index].to_numpy(), want.to_numpy(), rtol=0, atol=1e-7)
    assert all(len(r) <= 3 for r in scored.reasons) and len(scored.snapshots) == 312
    chunks = list(score_in_chunks(bundle, booster, live_frame(test), chunk_size=100, k=3))
    assert [len(c.customer_ids) for c in chunks] == [100, 100, 100, 12]
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/stage6_batch_scoring/test_scorer.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'churnguard.stages.stage6_batch_scoring.scorer'`.

- [ ] **Step 3: Add `dataset_in_use` to `src/churnguard/core/training_rows.py`** (the simulator, the test helpers and the parity test need the dataset key outside a stage, where `ctx.dataset_sha256()` does not exist)

```python
def dataset_in_use(conn) -> str:
    """dataset_sha256 of the production model (model_versions.data_source_sha256), else the only dataset in
    training_rows. Refuses to guess between several."""
    row = conn.execute("SELECT data_source_sha256 FROM model_versions WHERE stage = 'production'").fetchone()
    if row is not None:
        return row[0]
    found = [r[0] for r in conn.execute("SELECT DISTINCT dataset_sha256 FROM training_rows")]
    if len(found) != 1:
        raise TrainingRowsMismatch(f"expected one dataset in training_rows, found {len(found)}")
    return found[0]
```

- [ ] **Step 3b: Write `src/churnguard/stages/stage6_batch_scoring/scorer.py`**

```python
"""Batch scoring (STAGE_PIPELINE_PLAN.md 5.6 step 6): bundle (raw imputer, engineer, preprocessor), booster,
probability; SHAP per input summed per source column; top 3 positive reasons; the snapshot of the 18 validated
raw inputs plus the list of imputed fields. The frame dtypes equal core.training_rows.coerce_frame's, which is
what makes live probabilities equal the training-time ones (test_scorer.py)."""
from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd
import xgboost as xgb

from churnguard.core.contract.customers import INPUT_COLUMNS, TEXT_ALLOWED
from churnguard.stages.stage3_feature_engineering.bundle import FeatureBundle
from churnguard.stages.stage6_batch_scoring.reasons import top_reasons

INT_INPUTS = ("city_tier", "number_of_address", "number_of_device_registered", "satisfaction_score", "complain")


@dataclass
class ScoredChunk:
    customer_ids: list[str]
    probability: np.ndarray
    reasons: list[list[dict]]
    snapshots: list[dict]
    duration_ms: int


def live_frame(rows: pd.DataFrame) -> pd.DataFrame:
    """customer_id + the 18 inputs with training dtypes: ints int64, text object, other numerics float64
    (Decimal from Postgres to float, NULL to NaN, complain bool to 0/1)."""
    out = pd.DataFrame({"customer_id": rows["customer_id"].astype(str).tolist()})
    for col in INPUT_COLUMNS:
        values = rows[col]
        if col in TEXT_ALLOWED:
            out[col] = values.astype(object).tolist()
        elif col in INT_INPUTS:
            out[col] = pd.Series([int(v) for v in values], dtype=np.int64)
        else:
            out[col] = pd.to_numeric(pd.Series([None if v is None else float(v) for v in values], dtype=object),
                                     errors="coerce").astype(np.float64)
    return out


def snapshot(row: pd.Series) -> dict:
    snap: dict = {}
    imputed = []
    for col in INPUT_COLUMNS:
        value = row[col]
        if isinstance(value, str):
            snap[col] = value
        elif pd.isna(value):
            snap[col] = None
            imputed.append(col)
        else:
            v = float(value)
            snap[col] = int(v) if v.is_integer() else v
    snap["imputed"] = imputed
    return snap


def score_frame(bundle: FeatureBundle, booster: xgb.Booster, frame: pd.DataFrame, *, k: int = 3) -> ScoredChunk:
    t0 = time.perf_counter()
    x = bundle.transform(frame)
    dmatrix = xgb.DMatrix(x, feature_names=list(bundle.feature_names))
    probability = booster.predict(dmatrix).astype(np.float64)
    contrib = booster.predict(dmatrix, pred_contribs=True)[:, :-1]
    engineered = bundle.engineered(frame).reset_index(drop=True)
    raw = frame[list(INPUT_COLUMNS)].reset_index(drop=True)
    reasons = top_reasons(contrib, list(bundle.feature_sources), raw, engineered, k=k)
    snapshots = [snapshot(frame.iloc[i]) for i in range(len(frame))]
    return ScoredChunk(frame["customer_id"].astype(str).tolist(), probability, reasons, snapshots,
                       int((time.perf_counter() - t0) * 1000))


def score_in_chunks(bundle: FeatureBundle, booster: xgb.Booster, frame: pd.DataFrame, *, chunk_size: int,
                    k: int = 3) -> Iterator[ScoredChunk]:
    for start in range(0, len(frame), chunk_size):
        yield score_frame(bundle, booster, frame.iloc[start:start + chunk_size].reset_index(drop=True), k=k)
```

- [ ] **Step 4: Run**

Run: `uv run pytest tests/stage6_batch_scoring/test_scorer.py -v`
Expected: `2 passed` (with `make up` and the xlsx; the parity test trains through stage 5 once per session).

- [ ] **Step 5: Commit**

```bash
git add src/churnguard/stages/stage6_batch_scoring/scorer.py tests/stage6_batch_scoring/test_scorer.py \
  src/churnguard/core/training_rows.py
git commit -q -m "feat(stage6): chunked batch scorer with snapshot and reasons, parity with stage 5
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task D12: stage 6 `store.py` (quarantine, upsert, eligibility SQL, predictions, counts)

**Files:**
- Create: `src/churnguard/stages/stage6_batch_scoring/store.py`, `tests/stage6_batch_scoring/test_store.py`

- [ ] **Step 1: Write the failing test `tests/stage6_batch_scoring/test_store.py`**

```python
from datetime import date

import numpy as np
import pandas as pd
import pytest
from fakes import CUSTOMER_ROW
from ops_helpers import insert_model_version, insert_run

from churnguard.core.db import connect
from churnguard.stages.stage6_batch_scoring.scorer import ScoredChunk
from churnguard.stages.stage6_batch_scoring.store import (
    ELIGIBILITY_SQL,
    close_counts,
    eligible_customers,
    insert_predictions,
    insert_quarantine,
    tier_counts,
    upsert_customers,
)

pytestmark = pytest.mark.db
JAN, FEB = date(2027, 1, 19), date(2027, 2, 18)


def _valid(ids, tenure=4.0):
    return pd.DataFrame([{"customer_id": i, **CUSTOMER_ROW, "tenure_months": tenure} for i in ids])


def test_upsert_counts_new_and_updated_then_eligibility(settings, test_db):
    with connect(settings, "app", test_db) as conn:
        mv = insert_model_version(conn)
        jan = insert_run(conn)
        assert upsert_customers(conn, jan, JAN, _valid(["S-1", "S-2"])) == (2, 0)
        assert upsert_customers(conn, jan, JAN, _valid(["S-0"], tenure=0.0)) == (1, 0)
        frame, counts = eligible_customers(conn, jan, JAN, cooldown_days=30)
        assert frame["customer_id"].tolist() == ["S-1", "S-2"]
        assert counts == {"eligible": 2, "onboarding_count": 1, "cooldown_skipped": 0}
        chunk = ScoredChunk(["S-1", "S-2"], np.array([0.4, 0.2]), [[], []], [{"imputed": []}, {"imputed": []}], 1)
        assert insert_predictions(conn, jan, mv, JAN, 0.3, 0.15, chunk) == 2
        assert tier_counts(conn, jan) == {"HIGH": 1, "MEDIUM": 1, "LOW": 0}
        close_counts(conn, jan, {"rows_received": 4, "rows_quarantined": 1, "rows_loaded": 3, "customers_eligible": 2,
                                 "customers_scored": 2, "onboarding_count": 1, "cooldown_skipped": 0}, mv)
        mid = insert_run(conn)
        assert upsert_customers(conn, mid, date(2027, 2, 1), _valid(["S-1"])) == (0, 1)
        _, counts = eligible_customers(conn, mid, date(2027, 2, 1), cooldown_days=30)
        assert counts == {"eligible": 0, "onboarding_count": 0, "cooldown_skipped": 1}
        feb = insert_run(conn)
        upsert_customers(conn, feb, FEB, _valid(["S-1"]))
        frame, _ = eligible_customers(conn, feb, FEB, cooldown_days=30)
        assert frame["customer_id"].tolist() == ["S-1"]
        conn.rollback()


def test_quarantine_rows_keep_their_checks(settings, test_db):
    with connect(settings, "app", test_db) as conn:
        run = insert_run(conn)
        q = pd.DataFrame({"row_number": [5], "customer_id": ["BAD-1"], "raw_record": [{"city_tier": 4}],
                          "failed_checks": [[{"column": "city_tier", "check": "range", "value": "4"}]]})
        assert insert_quarantine(conn, run, q) == 1
        row = conn.execute("SELECT failed_checks FROM quarantine_rows WHERE batch_run_id = %s", (run,)).fetchone()[0]
        assert row == [{"column": "city_tier", "check": "range", "value": "4"}]
        conn.rollback()


def test_eligibility_sql_names_its_parameters():
    for name in ("%(batch_run_id)s", "%(as_of_date)s", "%(cooldown_days)s", "v_customer_ml_features"):
        assert name in ELIGIBILITY_SQL
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/stage6_batch_scoring/test_store.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'churnguard.stages.stage6_batch_scoring.store'`.

- [ ] **Step 3: Write `src/churnguard/stages/stage6_batch_scoring/store.py`**

```python
"""Stage 6 database writes and reads. Every write runs on the stage's one data transaction (the caller
commits), so a failed run leaves nothing half written (STAGE_PIPELINE_PLAN.md 7.5)."""
from __future__ import annotations

from collections.abc import Mapping
from datetime import date

import pandas as pd
from psycopg.types.json import Jsonb

from churnguard.core.contract.customers import INPUT_COLUMNS
from churnguard.core.manifest import to_jsonable
from churnguard.stages.stage6_batch_scoring.scorer import ScoredChunk

ENUM_CAST = {"gender": "gender", "marital_status": "marital_status", "preferred_payment_mode": "payment_mode",
             "preferred_login_device": "login_device", "preferred_order_cat": "order_category"}
INPUT_LIST = ", ".join(INPUT_COLUMNS)

ELIGIBILITY_SQL = f"""SELECT customer_id, {INPUT_LIST}
FROM v_customer_ml_features
WHERE last_seen_run_id = %(batch_run_id)s
  AND is_scoreable
  AND (last_scored_as_of IS NULL OR %(as_of_date)s::date - last_scored_as_of >= %(cooldown_days)s)
ORDER BY customer_id"""

COUNTS_SQL = """SELECT count(*) FILTER (WHERE NOT is_scoreable) AS onboarding_count,
       count(*) FILTER (WHERE is_scoreable AND last_scored_as_of IS NOT NULL
                        AND %(as_of_date)s::date - last_scored_as_of < %(cooldown_days)s) AS cooldown_skipped
FROM v_customer_ml_features WHERE last_seen_run_id = %(batch_run_id)s"""


def insert_quarantine(conn, batch_run_id: str, quarantined: pd.DataFrame) -> int:
    rows = [(batch_run_id, int(r.row_number), r.customer_id, Jsonb(to_jsonable(r.raw_record)),
             Jsonb(to_jsonable(r.failed_checks))) for r in quarantined.itertuples(index=False)]
    with conn.cursor() as cur:
        cur.executemany("INSERT INTO quarantine_rows (batch_run_id, row_number, customer_id, raw_record, "
                        "failed_checks) VALUES (%s, %s, %s, %s, %s)", rows)
    return len(rows)


def _param(col: str, value):
    if value is None or (isinstance(value, float) and value != value):
        return None
    if col == "complain":
        return bool(int(value))
    if col in ENUM_CAST:
        return str(value)
    if col in ("city_tier", "number_of_address", "number_of_device_registered", "satisfaction_score",
               "order_count", "day_since_last_order", "coupon_used"):
        return int(value)
    return float(value)


def upsert_customers(conn, batch_run_id: str, as_of: date, valid: pd.DataFrame) -> tuple[int, int]:
    """(new, updated). New rows get first_seen_run_id; every row gets last_seen_run_id and features_as_of."""
    ids = valid["customer_id"].astype(str).tolist()
    existing = {r[0] for r in conn.execute("SELECT customer_id FROM customers WHERE customer_id = ANY(%s)", (ids,))}
    values = ", ".join(f"%s::{ENUM_CAST[c]}" if c in ENUM_CAST else "%s" for c in INPUT_COLUMNS)
    updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in (*INPUT_COLUMNS, "features_as_of", "last_seen_run_id"))
    sql = (f"INSERT INTO customers (customer_id, {INPUT_LIST}, features_as_of, first_seen_run_id, last_seen_run_id) "
           f"VALUES (%s, {values}, %s, %s, %s) ON CONFLICT (customer_id) DO UPDATE SET {updates}")
    rows = [(str(r["customer_id"]), *(_param(c, r[c]) for c in INPUT_COLUMNS), as_of, batch_run_id, batch_run_id)
            for _, r in valid.iterrows()]
    with conn.cursor() as cur:
        cur.executemany(sql, rows)
    new = sum(1 for i in ids if i not in existing)
    return new, len(ids) - new


def eligible_customers(conn, batch_run_id: str, as_of: date, cooldown_days: int) -> tuple[pd.DataFrame, dict]:
    params = {"batch_run_id": batch_run_id, "as_of_date": as_of, "cooldown_days": cooldown_days}
    cur = conn.execute(ELIGIBILITY_SQL, params)
    frame = pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])
    onboarding, cooldown = conn.execute(COUNTS_SQL, params).fetchone()
    return frame, {"eligible": len(frame), "onboarding_count": int(onboarding), "cooldown_skipped": int(cooldown)}


def insert_predictions(conn, batch_run_id: str, model_version_id: int, as_of: date, threshold: float,
                       medium_floor: float, chunk: ScoredChunk) -> int:
    rows = [(batch_run_id, cid, model_version_id, as_of, float(p), threshold, medium_floor, Jsonb(to_jsonable(r)),
             Jsonb(to_jsonable(s)))
            for cid, p, r, s in zip(chunk.customer_ids, chunk.probability, chunk.reasons, chunk.snapshots, strict=True)]
    with conn.cursor() as cur:
        cur.executemany("INSERT INTO predictions (batch_run_id, customer_id, model_version_id, as_of_date, "
                        "churn_probability, threshold_used, medium_floor_used, shap_top_reasons, features_snapshot) "
                        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)", rows)
    return len(rows)


def tier_counts(conn, batch_run_id: str) -> dict[str, int]:
    """Tier counts by SQL (tiers exist only in Postgres)."""
    rows = dict(conn.execute("SELECT risk_tier::text, count(*) FROM predictions WHERE batch_run_id = %s "
                             "GROUP BY 1", (batch_run_id,)).fetchall())
    return {t: int(rows.get(t, 0)) for t in ("HIGH", "MEDIUM", "LOW")}


def close_counts(conn, batch_run_id: str, counts: Mapping[str, int], model_version_id: int) -> None:
    conn.execute(
        "UPDATE batch_runs SET rows_received = %(rows_received)s, rows_quarantined = %(rows_quarantined)s, "
        "rows_loaded = %(rows_loaded)s, customers_eligible = %(customers_eligible)s, "
        "customers_scored = %(customers_scored)s, onboarding_count = %(onboarding_count)s, "
        "cooldown_skipped = %(cooldown_skipped)s, model_version_id = %(mv)s, "
        "high_count = (SELECT count(*) FROM predictions WHERE batch_run_id = %(id)s AND risk_tier = 'HIGH'), "
        "medium_count = (SELECT count(*) FROM predictions WHERE batch_run_id = %(id)s AND risk_tier = 'MEDIUM'), "
        "low_count = (SELECT count(*) FROM predictions WHERE batch_run_id = %(id)s AND risk_tier = 'LOW') "
        "WHERE batch_run_id = %(id)s", {**counts, "mv": model_version_id, "id": batch_run_id})


def export_predictions(conn, batch_run_id: str) -> pd.DataFrame:
    cur = conn.execute("SELECT customer_id, churn_probability AS probability, churn_label AS label, "
                       "risk_tier::text AS tier, shap_top_reasons, features_snapshot->'imputed' AS imputed_fields "
                       "FROM predictions WHERE batch_run_id = %s ORDER BY churn_probability DESC, customer_id",
                       (batch_run_id,))
    frame = pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])
    for i in range(3):
        frame[f"reason_{i + 1}"] = [r[i]["label"] if len(r) > i else "" for r in frame["shap_top_reasons"]]
    return frame.drop(columns=["shap_top_reasons"])


def export_quarantine(conn, batch_run_id: str) -> pd.DataFrame:
    cur = conn.execute("SELECT row_number, customer_id, failed_checks FROM quarantine_rows WHERE batch_run_id = %s "
                       "ORDER BY row_number", (batch_run_id,))
    return pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])
```

- [ ] **Step 4: Run**

Run: `uv run pytest tests/stage6_batch_scoring/test_store.py -v`
Expected: `3 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/churnguard/stages/stage6_batch_scoring/store.py tests/stage6_batch_scoring/test_store.py
git commit -q -m "feat(stage6): quarantine, customer upsert, eligibility SQL and prediction writes
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task D13: stage 6 `stage.py`, the `promoted_model` fixture and the landed-file helper

**Files:**
- Create: `src/churnguard/stages/stage6_batch_scoring/stage.py`, `tests/stage6_batch_scoring/test_stage6.py`
- Modify: `tests/ops_helpers.py` (landed files), `tests/conftest.py` (`promoted_model`)

- [ ] **Step 1: Append the landed-file helpers to `tests/ops_helpers.py`**

```python
def split_rows(settings, database: str = "test"):
    """The 312 test-split rows of the pinned dataset (training_rows must be loaded), ordered by customer_id."""
    from churnguard.core.db import connect
    from churnguard.core.training_rows import dataset_in_use, load_frame
    with connect(settings, "app", settings.database(database)) as conn:
        frame = load_frame(conn, dataset_in_use(conn))
    train = frame[frame["split"] == "train"]
    medians = {"tenure_months": float(train["tenure_months"].median()),
               "order_count": float(train["order_count"].median())}
    return frame[frame["split"] == "test"].reset_index(drop=True), medians


def landed_customers_file(settings, paths, *, as_of: str, prefix: str, bad_rows: int = 6,
                          drop_column: str | None = None):
    """A customers file in raw source names from the 312 test rows (ids <prefix>-<source id>), null gate fields
    filled with the train medians (8 and 1), plus bad rows cycling city_tier 4, tenure -1, gender Unknown."""
    import pandas as pd

    from churnguard.core.config import load_model_config
    mapping = load_model_config().mapping
    rows, medians = split_rows(settings)
    rows = rows.fillna(medians)
    raw = pd.DataFrame({mapping["id"]: [f"{prefix}-{int(c)}" for c in rows["customer_id"]]})
    for raw_name, canonical in mapping["columns"].items():
        raw[raw_name] = rows[canonical].tolist()
    kinds = [("CityTier", 4), ("Tenure", -1.0), ("Gender", "Unknown")]
    bad = []
    for j in range(bad_rows):
        row = raw.iloc[j].to_dict()
        row[mapping["id"]] = f"{prefix}-BAD{j:03d}"
        row[kinds[j % 3][0]] = kinds[j % 3][1]
        bad.append(row)
    raw = pd.concat([raw, pd.DataFrame(bad)], ignore_index=True)
    if drop_column:
        raw = raw.rename(columns={drop_column: drop_column.replace("Count", "_Count")})
    paths.incoming_dir.mkdir(parents=True, exist_ok=True)
    path = paths.incoming_dir / f"customers_{as_of}.csv"
    raw.to_csv(path, index=False)
    return path
```

- [ ] **Step 2: Append the `promoted_model` fixture to `tests/conftest.py`**

```python
@pytest.fixture(scope="session")
def promoted_model(training_run_factory, settings, test_db):
    """v2.0.0 trained (stages 0-5, cached) and in production in the test database. The first stage-5 run of a
    session registers v2.0.0 and copies models/registry/v2.0.0/ into its work folder; scoring runs use that
    work folder (work = run_dir.parent.parent)."""
    from types import SimpleNamespace

    from churnguard.core.db import connect
    from churnguard.core.registry import production_row, promote

    result, _ = training_run_factory(5)
    work = result.run_dir.parent.parent
    assert (work / "models" / "registry" / "v2.0.0" / "model.ubj").exists(), (
        "models/registry/v2.0.0 is not in the cached stage-5 work folder; run the session from a fresh test DB")
    with connect(settings, "app", test_db) as conn:
        row = production_row(conn)
        if row is None or row["version"] != "v2.0.0":
            promote(conn, "v2.0.0", "pytest", "promoted_model fixture")
            row = production_row(conn)
    return SimpleNamespace(work=work, version="v2.0.0", model_version_id=row["model_version_id"], training=result)
```

- [ ] **Step 3: Write the failing test `tests/stage6_batch_scoring/test_stage6.py`**

```python
import io
import json

import pandas as pd
import pytest
from ops_helpers import landed_customers_file, split_rows

from churnguard.core.db import connect
from churnguard.core.manifest import read_manifest
from churnguard.core.paths import Paths
from churnguard.core.runner import RunOptions, run_scoring

pytestmark = [pytest.mark.db, pytest.mark.data]
STAGE = "stage6-batch_scoring"


@pytest.fixture(scope="session")
def scored(promoted_model, settings):
    paths = Paths(work=promoted_model.work)
    path = landed_customers_file(settings, paths, as_of="2027-01-19", prefix="D13", bad_rows=6)
    out = io.StringIO()
    result = run_scoring(path, RunOptions(database="test", to_stage=6), settings=settings, paths=paths, out=out)
    return result, out.getvalue(), paths, path


def test_the_funnel(scored, settings, test_db):
    result, text, _, _ = scored
    assert result.status == "completed", text
    m = read_manifest(result.run_dir / STAGE / "manifest.json")["metrics"]
    assert (m["rows_received"], m["rows_quarantined"], m["rows_loaded"]) == (318, 6, 312)
    assert (m["onboarding"], m["cooldown_skipped"], m["eligible"], m["scored"]) == (50, 0, 262, 262)
    assert m["high"] + m["medium"] + m["low"] == 262
    with connect(settings, "read", test_db) as conn:
        row = conn.execute("SELECT rows_received, rows_quarantined, rows_loaded, customers_scored, high_count, "
                           "source_sha256 IS NOT NULL, as_of_date::text FROM batch_runs WHERE batch_run_id = %s",
                           (result.batch_run_id,)).fetchone()
    assert row[:4] == (318, 6, 312, 262) and row[4] == m["high"] and row[5] and row[6] == "2027-01-19"


def test_every_prediction_has_a_snapshot_reasons_and_an_sql_tier(scored, settings, test_db):
    result = scored[0]
    with connect(settings, "read", test_db) as conn:
        rows = conn.execute("SELECT features_snapshot, shap_top_reasons, churn_probability >= threshold_used, "
                            "risk_tier::text FROM predictions WHERE batch_run_id = %s", (result.batch_run_id,)).fetchall()
    assert len(rows) == 262
    for snap, reasons, over, tier in rows:
        assert len(snap) == 19 and "imputed" in snap and 0 <= len(reasons) <= 3
        assert (tier == "HIGH") == over


def test_live_scores_match_the_training_test_probabilities(scored, promoted_model, settings, test_db):
    """Rows whose gate fields were not null in the source go through the CSV, the contract and Postgres unchanged,
    so their live probability equals stage 5's (the median-filled rows are covered by test_scorer.py)."""
    result = scored[0]
    want = pd.read_parquet(promoted_model.training.run_dir / "stage5-evaluation_registry" / "test_predictions.parquet")
    want = want.set_index("customer_id")["probability"]
    rows, _ = split_rows(settings)
    clean = set(rows.loc[rows[["tenure_months", "order_count"]].notna().all(axis=1), "customer_id"].astype(int))
    with connect(settings, "read", test_db) as conn:
        got = dict(conn.execute("SELECT customer_id, churn_probability FROM predictions WHERE batch_run_id = %s",
                                (result.batch_run_id,)).fetchall())
    compared = 0
    for cid, p in got.items():
        source = int(cid.split("-")[1])
        if source in clean:
            assert abs(p - float(want.loc[source])) < 1e-7, cid
            compared += 1
    assert compared > 200


def test_files_quarantine_and_the_moved_file(scored):
    result, text, paths, path = scored
    folder = result.run_dir / STAGE
    for name in ("landing_receipt.json", "contract_report.json", "quarantine_rows.csv", "load_summary.json",
                 "eligibility.json", "model_used.json", "predictions.csv", "score_summary.json"):
        assert (folder / name).exists(), name
    report = json.loads((folder / "contract_report.json").read_text())
    assert report["failures_per_check"] == {"city_tier:range": 2, "tenure_months:range": 2, "gender:allowed": 2}
    assert report["unseen_levels"] == {"gender": {"Unknown": 2}}
    assert "v_customer_ml_features" in json.loads((folder / "eligibility.json").read_text())["sql"]
    assert not path.exists() and (paths.processed_dir(result.run_id) / path.name).exists()
    assert "--- stage6-batch_scoring" in text and "predictions +262" in text
    m = read_manifest(folder / "manifest.json")
    assert m["next"] == [{"stage": "stage7-monitoring", "reads": [
        "predictions (this run)", "stage6-batch_scoring/contract_report.json",
        "stage6-batch_scoring/model_used.json", "models/registry/v2.0.0/reference_profile.json"]}]


def test_a_missing_column_rejects_the_file_and_fails_the_run(promoted_model, settings, test_db):
    paths = Paths(work=promoted_model.work)
    path = landed_customers_file(settings, paths, as_of="2027-01-20", prefix="D13M", bad_rows=0,
                                 drop_column="OrderCount")
    out = io.StringIO()
    result = run_scoring(path, RunOptions(database="test", to_stage=6), settings=settings, paths=paths, out=out)
    assert result.status == "failed" and result.failed_stage == STAGE and result.exit_code == 1
    assert (paths.rejected_dir / path.name).exists()
    assert "missing column OrderCount" in (paths.rejected_dir / f"{path.name}.reason.txt").read_text()
    with connect(settings, "read", test_db) as conn:
        alert = conn.execute("SELECT level::text, message FROM pipeline_events WHERE batch_run_id = %s AND "
                             "step = 'validate' AND level = 'critical'", (result.batch_run_id,)).fetchone()
        assert alert is not None and alert[1].startswith("A2 critical")
        assert conn.execute("SELECT failed_step FROM batch_runs WHERE batch_run_id = %s",
                            (result.batch_run_id,)).fetchone()[0] == "validate"


def test_a_tampered_model_file_stops_the_run(promoted_model, settings, tmp_path):
    import shutil
    work = tmp_path / "work"
    shutil.copytree(promoted_model.work / "models", work / "models")
    (work / "models" / "registry" / "v2.0.0" / "model.ubj").write_bytes(b"tampered")
    paths = Paths(work=work)
    path = landed_customers_file(settings, paths, as_of="2027-01-21", prefix="D13T", bad_rows=0)
    result = run_scoring(path, RunOptions(database="test", to_stage=6), settings=settings, paths=paths,
                         out=io.StringIO())
    m = read_manifest(result.run_dir / STAGE / "manifest.json")
    assert result.status == "failed" and m["error"]["failed_step"] == "select_model"
    assert "model.ubj" in m["error"]["message"] and path.exists()
```

- [ ] **Step 4: Run it to see it fail**

Run: `uv run pytest tests/stage6_batch_scoring/test_stage6.py -v`
Expected: FAIL, the runs end FAILED with `stage6-batch_scoring is not built yet: src/churnguard/stages/stage6_batch_scoring/stage.py is missing`.

- [ ] **Step 5: Write `src/churnguard/stages/stage6_batch_scoring/stage.py`** following this skeleton and step table exactly

```python
"""stage6-batch_scoring (STAGE_PIPELINE_PLAN.md 5.6): land, validate, quarantine, load, select_model,
eligibility, score, write. One data transaction from quarantine to write; the file moves only after commit."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from churnguard.core.contract.customers_schema import REQUIRED_RAW, to_canonical, unseen_levels, validate_customers
from churnguard.core.hashing import sha256_file
from churnguard.core.landing import move_processed, move_rejected, parse_name
from churnguard.core.manifest import db_entry, to_jsonable
from churnguard.core.registry import production_row
from churnguard.core.runner import StageContext, StageFailed
from churnguard.stages.stage6_batch_scoring import store
from churnguard.stages.stage6_batch_scoring.model_loader import ModelHashMismatch, load_production
from churnguard.stages.stage6_batch_scoring.scorer import live_frame, score_in_chunks

STAGE = "stage6-batch_scoring"


def _write_json(ctx: StageContext, name: str, data: dict) -> None:
    ctx.out(name).write_text(json.dumps(to_jsonable(data), indent=2) + "\n", encoding="utf-8")


def run(ctx: StageContext) -> None:
    ctx.folder.mkdir(parents=True, exist_ok=True)
    conn = None
    try:
        ...   # the steps below, in order; `conn = ctx.connect()` is opened in `quarantine`
    finally:
        if conn is not None:
            conn.rollback()      # no-op after the commit in `write`
            conn.close()
```

| Step | Does | `s.detail` (exact form) |
|---|---|---|
| `land` | `path = Path(ctx.options.source_file)`; missing -> `StageFailed("landed file ... not found")`. `prefix, as_of = parse_name(path)`; `prefix != "customers"` -> StageFailed. `sha = sha256_file(path)`; `raw = pd.read_csv(path, dtype={mapping["id"]: str})` where `mapping = ctx.model_config.mapping`; empty -> StageFailed("... is empty"). On `ctx.connect(autocommit=True)`: `UPDATE batch_runs SET source_file = %s, source_sha256 = %s, as_of_date = %s WHERE batch_run_id = %s` (`source_file = ctx.paths.rel(path)`); a `UniqueViolation` -> StageFailed("already processed by a completed run"). Write `landing_receipt.json` `{file, bytes, sha256, rows, as_of_date}`; `ctx.record_input({"kind": "file", "path": ctx.paths.rel(path), "sha256": sha, "rows": len(raw), "columns": raw.shape[1]})` | `customers_2027-01-19.csv   318 rows   sha256 8e03...` |
| `validate` | `frame, missing, extra = to_canonical(raw, mapping, ctx.model_config.section("stage1-data_cleaning")["aliases"])`. Missing -> `move_rejected(path, ctx.paths.rejected_dir, f"missing column {', '.join(missing)}")`; `ctx.events.step(STAGE, "validate", "critical", f"A2 critical: file rejected, missing column {', '.join(missing)}", {"rule": "A2", "missing": missing})`; `ctx.add_output_external(rejected, role="moved")`; raise `StageFailed(f"missing column {...}: file moved to landing/rejected/", error_type="ContractRejected")`. Else `result = validate_customers(frame)`, `unseen = unseen_levels(frame)`; write `contract_report.json` `{expected_columns: REQUIRED_RAW(mapping), found_columns, extra_columns: extra, rows_received, rows_valid, rows_quarantined, failures_per_check, unseen_levels}`; unseen non-empty -> `s.warn()` and `ctx.warn("unseen categories: ...")` | `19 columns present, 0 extra; 6 rows fail the contract` |
| `quarantine` | `conn = ctx.connect()`; `store.insert_quarantine(conn, batch_run_id, result.quarantined)`; quarantine rate = quarantined / received; rate >= `ctx.config.section("stage7-monitoring")["quarantine_rate"]["warning"]` -> `s.warn()` + `ctx.warn(...)` (the A3 alert itself is raised by stage 7) | `6 rows quarantined: city_tier range 2, gender allowed 2, tenure_months range 2` (or `0 rows quarantined`) |
| `load` | `new, updated = store.upsert_customers(conn, batch_run_id, as_of, result.valid)`; count onboarding with `SELECT count(*) FILTER (WHERE NOT is_scoreable), count(*) FILTER (WHERE is_scoreable) FROM customers WHERE last_seen_run_id = %s`; write `load_summary.json` `{new, updated, scoreable, onboarding}` | `312 customers upserted (312 new, 0 updated); 50 onboarding` |
| `select_model` | `row = production_row(conn)`; none -> `StageFailed("no production model: run make promote VERSION=v2.0.0 (the file stays in landing/incoming/)")`. `model = load_production(row, ctx.paths.base)`; `ModelHashMismatch` -> `StageFailed(str(exc))`. Staging versions (`registry.staging_versions(conn)`) are named in the detail. Write `model_used.json` `{version, model_version_id, hashes, threshold, medium_floor, method, promoted_at, artifact_dir}`; record inputs `db_entry("model_versions", where="stage = production", rows=1)` and one file entry per checked registry file `{"kind": "file", "path": f"{artifact_dir}/{name}", "sha256": digest, "verified": True}`; `ctx.manifest.model_version = model.version` | `production v2.0.0, 3 file hashes verified` (plus `; v2.1.0 is staging, not promoted` when one exists) |
| `eligibility` | `frame, counts = store.eligible_customers(conn, batch_run_id, as_of, section["cooldown_days"])`; write `eligibility.json` `{sql: store.ELIGIBILITY_SQL, params: {batch_run_id, as_of_date, cooldown_days}, **counts}`; 0 eligible -> `s.warn()` + `ctx.warn("0 eligible customers")` | `262 eligible; 50 onboarding; 0 cooldown` |
| `score` | for each chunk of `score_in_chunks(model.bundle, model.booster, live_frame(frame), chunk_size=section["chunk_size"], k=section["top_reasons"])`: `store.insert_predictions(conn, batch_run_id, model.model_version_id, as_of, model.threshold, model.medium_floor, chunk)`; keep probabilities for the mean; `s.payload = {"chunks": [{"rows": n, "duration_ms": ms}, ...]}` | `262 scored in 1 chunk, top-3 SHAP reasons each` |
| `write` | `tiers = store.tier_counts(conn, batch_run_id)`; `store.close_counts(conn, batch_run_id, {...}, model.model_version_id)`; `conn.commit()`; `moved = move_processed(path, ctx.paths.processed_dir(ctx.run.run_id))`; exports from the committed rows: `predictions.csv` (`store.export_predictions`), `quarantine_rows.csv` (`store.export_quarantine`); `score_summary.json` `{scored, tiers, mean_probability, flagged_share}` with `flagged_share = tiers["HIGH"] / scored`. Outputs: own files (`predictions.csv` and `quarantine_rows.csv` role `export`, the JSON files role `report`, `predictions.csv` primary), `ctx.add_output_db("predictions", role="truth", rows_written=scored)`, `("quarantine_rows", rows_written=q)`, `("customers", rows_written=new + updated)`, `ctx.add_output_external(moved, role="moved")` | `predictions +262, quarantine_rows +6; file moved to landing/processed/<run_id>/` |

After the steps: `ctx.metrics(rows_received=..., rows_quarantined=..., rows_loaded=..., quarantine_rate=..., customers_new=new, customers_updated=updated, eligible=..., onboarding=..., cooldown_skipped=..., scored=..., high=..., medium=..., low=..., mean_probability=..., flagged_share=...)`; `ctx.decision("tiers", "computed by tier_of() in SQL", "RESTRUCTURE_PLAN.md 5.1", f"threshold {model.threshold}, medium floor {model.medium_floor}")`; `ctx.set_next("stage7-monitoring", ["predictions (this run)", "stage6-batch_scoring/contract_report.json", "stage6-batch_scoring/model_used.json", f"{row['artifact_dir']}/reference_profile.json"])`.

- [ ] **Step 6: Run the stage 6 tests**

Run: `uv run pytest tests/stage6_batch_scoring -v`
Expected: all pass (`5` loader/reasons, `2` scorer, `3` store, `6` stage).

- [ ] **Step 7: Run the kill-and-restart test from Task D9**

Run: `uv run pytest tests/watch/test_reaper_kill.py -v`
Expected: `1 passed` in about 30 s. (The retried run's stage 6 commits its 262 predictions; until Chunk E the run itself ends FAILED at `stage7-monitoring is not built yet`, which this test does not assert.)

- [ ] **Step 8: Commit**

```bash
git add src/churnguard/stages/stage6_batch_scoring/stage.py tests/stage6_batch_scoring/test_stage6.py \
  tests/ops_helpers.py tests/conftest.py
git commit -q -m "feat(stage6): batch scoring stage with contract, quarantine, cooldown, SHAP and SQL tiers
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task D14: Chunk D verification (P2 and P3 acceptance)

- [ ] **Step 1: Lint and the full suite**

Run:
```bash
uv run ruff check . && uv run ruff format --check .
uv run pytest
```
Expected: ruff prints `All checks passed!` and `N files already formatted`; pytest ends with `passed` and no failures (only `golden`, `scenario`, `e2e` deselected).

- [ ] **Step 2: The P2 and P3 acceptance checks, one command each**

| Check (RESTRUCTURE_PLAN.md 10.1) | Command | Expected |
|---|---|---|
| second production refused | `uv run pytest tests/db/test_operations_schema.py::test_a_second_production_model_is_refused -v` | `1 passed` |
| second running run refused | `uv run pytest tests/db/test_migrations.py::test_one_running_run_at_a_time -v` | `1 passed` |
| UPDATE and DELETE on predictions refused | `uv run pytest tests/db/test_operations_schema.py -k insert_only -v` | `2 passed` |
| overlapping window refused | `uv run pytest tests/db/test_operations_schema.py -k overlapping -v` | `1 passed` |
| failed file can be retried, completed one cannot | `uv run pytest tests/watch -v` | `9 passed` (duplicate refused, kill/retry) |
| 20 planted bad rows give 20 quarantine rows | `uv run pytest tests/core/test_customers_schema.py -k twenty -v` | `1 passed` |
| file without OrderCount fails, lands in rejected/, A2 | `uv run pytest tests/stage6_batch_scoring/test_stage6.py -k missing_column -v` | `1 passed` |
| 18-key snapshot, 0 to 3 reasons, HIGH iff p >= threshold | `uv run pytest tests/stage6_batch_scoring/test_stage6.py -k snapshot -v` | `1 passed` |
| tampered model file stops the run | `uv run pytest tests/stage6_batch_scoring/test_stage6.py -k tampered -v` | `1 passed` |

- [ ] **Step 3: Real stack smoke**

Run:
```bash
make up && uv run python -m churnguard promote v2.0.0
uv run python -m churnguard status
```
Expected: `v2.0.0 is now in production` (or `v2.0.0 is already in production`); `status` prints the last training run's stage table.

- [ ] **Step 4: Commit** (only if Step 1 needed formatting fixes)

```bash
git add -A src tests
git commit -q -m "chore: chunk D verification fixes
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---
## Chunk E: stage7-monitoring, stage8-reporting, the simulator, the API

Precondition: Chunk D is green. A full scoring run now stops at `stage7-monitoring is not built yet`; this chunk builds stages 7 and 8, so runs end COMPLETED.

### Task E1: stage 7 `bands.py` and `drift.py` (PSI per raw input against the reference)

**Files:**
- Create: `src/churnguard/stages/stage7_monitoring/__init__.py` (empty), `bands.py`, `drift.py`, `tests/stage7_monitoring/test_bands_drift.py`

- [ ] **Step 1: Write the failing test `tests/stage7_monitoring/test_bands_drift.py`**

```python
import math

import numpy as np
import pandas as pd
import pytest

from churnguard.core.config import load_pipeline_config
from churnguard.stages.stage7_monitoring.bands import (
    drop_band,
    missing_band,
    psi_band,
    rate_band,
    ratio_band,
    unseen_band,
    worst,
)
from churnguard.stages.stage7_monitoring.drift import data_drift, psi, shares

CFG = load_pipeline_config().section("stage7-monitoring")


@pytest.mark.parametrize("value,n,status", [(0.0999, 400, "none"), (0.10, 400, "warning"), (0.20, 400, "warning"),
                                            (0.2001, 400, "critical"), (0.9, 299, "insufficient_data")])
def test_psi_band_edges(value, n, status):
    assert psi_band(value, n, CFG) == status


def test_the_other_bands():
    q = CFG["quarantine_rate"]
    assert [rate_band(v, q["warning"], q["critical"]) for v in (0.0199, 0.02, 0.10, 0.1001)] == [
        "none", "warning", "warning", "critical"]
    assert [unseen_band(v, CFG["unseen_share"]["critical"]) for v in (0.0, 0.03, 0.05, 0.051)] == [
        "none", "warning", "warning", "critical"]
    m = CFG["missing_rate_increase"]
    assert [missing_band(v, m["warning"], m["critical"]) for v in (0.05, 0.0501, 0.20, 0.2001)] == [
        "none", "warning", "warning", "critical"]
    f = CFG["flagged_share_ratio"]
    assert [ratio_band(v, f["none"], f["warning"]) for v in (1.0, 1.6, 0.45, 2.1)] == [
        "none", "warning", "critical", "critical"]
    p = CFG["performance"]
    assert drop_band(0.70, 0.72, 40, p) == "none"
    assert drop_band(0.60, 0.72, 40, p) == "warning"
    assert drop_band(0.50, 0.72, 40, p) == "critical"
    assert drop_band(0.10, 0.72, 29, p) == "insufficient_data"
    assert worst(["none", "insufficient_data", "warning"]) == "warning"


def test_psi_numeric_and_categorical_by_hand():
    num = {"kind": "numeric", "edges": [5.0], "shares": [0.5, 0.5], "null_share": 0.0}
    labels, expected, actual = shares(num, pd.Series([1.0, 1.0, 1.0, 9.0, np.nan]))
    assert labels == ["(-inf, 5]", "(5, inf)"] and actual.tolist() == [0.75, 0.25]
    want = (0.75 - 0.5) * math.log(0.75 / 0.5) + (0.25 - 0.5) * math.log(0.25 / 0.5)
    assert psi(expected, actual, 1e-4) == pytest.approx(want, abs=1e-12)
    cat = {"kind": "categorical", "shares": {"COD": 0.5, "UPI": 0.5}, "null_share": 0.0}
    labels, expected, actual = shares(cat, pd.Series(["COD", "BNPL", "UPI", "UPI"]))
    assert labels == ["COD", "UPI", "__other__"] and actual.tolist() == [0.25, 0.5, 0.25]
    want = (0.25 - 0.5) * math.log(0.25 / 0.5) + (0.25 - 1e-4) * math.log(0.25 / 1e-4)
    assert psi(expected, actual, 1e-4) == pytest.approx(want, abs=1e-12)


def test_identical_data_gives_zero_and_rows_per_feature():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"tenure_months": rng.integers(0, 30, 500).astype(float),
                          "gender": rng.choice(["Male", "Female"], 500)})
    edges = np.unique(np.quantile(frame["tenure_months"], np.linspace(0, 1, 11)[1:-1])).tolist()
    idx = np.searchsorted(edges, frame["tenure_months"], side="right")
    profile = {"columns": {
        "tenure_months": {"kind": "numeric", "edges": edges,
                          "shares": (np.bincount(idx, minlength=len(edges) + 1) / 500).tolist(), "null_share": 0.0},
        "gender": {"kind": "categorical", "shares": frame["gender"].value_counts(normalize=True).to_dict(),
                   "null_share": 0.0}}}
    rows = data_drift(profile, frame, ["tenure_months", "gender"], CFG)
    assert rows["feature"].tolist() == ["tenure_months", "gender"]
    assert rows["psi"].abs().max() < 1e-12 and set(rows["status"]) == {"none"}
    assert list(rows.columns) == ["feature", "kind", "psi", "status", "n_rows", "expected_shares", "actual_shares"]
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/stage7_monitoring/test_bands_drift.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'churnguard.stages.stage7_monitoring'`.

- [ ] **Step 3: Write `src/churnguard/stages/stage7_monitoring/bands.py`**

```python
"""Status bands. Every number comes from pipeline.yaml: stage7-monitoring (RESTRUCTURE_PLAN.md 6.2 to 6.5).
Edges follow the design text: 'none < 0.10, warning 0.10 to 0.20, critical > 0.20'."""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

STATUS_ORDER = ("none", "insufficient_data", "warning", "critical")


def worst(statuses: Iterable[str]) -> str:
    return max(statuses, key=STATUS_ORDER.index, default="none")


def psi_band(value: float, n_rows: int, cfg: Mapping) -> str:
    if n_rows < cfg["min_rows_psi"]:
        return "insufficient_data"
    if value > cfg["psi"]["critical"]:
        return "critical"
    return "warning" if value >= cfg["psi"]["warning"] else "none"


def rate_band(value: float, warning: float, critical: float) -> str:
    if value > critical:
        return "critical"
    return "warning" if value >= warning else "none"


def unseen_band(share: float, critical: float) -> str:
    if share <= 0:
        return "none"
    return "warning" if share <= critical else "critical"


def missing_band(increase: float, warning: float, critical: float) -> str:
    if increase > critical:
        return "critical"
    return "warning" if increase > warning else "none"


def ratio_band(ratio: float, none_range: Sequence[float], warning_range: Sequence[float]) -> str:
    if none_range[0] <= ratio <= none_range[1]:
        return "none"
    return "warning" if warning_range[0] <= ratio <= warning_range[1] else "critical"


def drop_band(value: float | None, reference: float, n_churned: int, perf: Mapping) -> str:
    if n_churned < perf["min_churners"] or value is None:
        return "insufficient_data"
    drop = reference - value
    if drop > perf["critical_drop"]:
        return "critical"
    return "warning" if drop > perf["warning_drop"] else "none"
```

- [ ] **Step 4: Write `src/churnguard/stages/stage7_monitoring/drift.py`**

```python
"""PSI per raw input against models/registry/<version>/reference_profile.json (built by stage 4 from the train
split: numeric quantile inner edges and bin shares on non-null values, categorical level shares, null_share).
PSI = sum((a - e) * ln(a / e)), shares floored (ported from AGENTIC/drift/psi.py lines 94-97). Unseen levels
go to an '__other__' bucket whose expected share is 0 (floored)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from churnguard.stages.stage7_monitoring.bands import psi_band

OTHER = "__other__"


def psi(expected: np.ndarray, actual: np.ndarray, floor: float) -> float:
    e = np.clip(np.asarray(expected, dtype=float), floor, None)
    a = np.clip(np.asarray(actual, dtype=float), floor, None)
    return float(np.sum((a - e) * np.log(a / e)))


def _bin_labels(edges: Sequence[float]) -> list[str]:
    bounds = ["-inf", *[f"{e:g}" for e in edges], "inf"]
    return [f"({lo}, {hi}]" if hi != "inf" else f"({lo}, {hi})" for lo, hi in zip(bounds, bounds[1:], strict=False)]


def shares(spec: Mapping, values: pd.Series) -> tuple[list[str], np.ndarray, np.ndarray]:
    """(bin labels, expected shares, actual shares) on the non-null values."""
    present = values.dropna()
    n = max(len(present), 1)
    if spec["kind"] == "numeric":
        edges = np.asarray(spec["edges"], dtype=float)
        idx = np.searchsorted(edges, present.astype(float).to_numpy(), side="right")
        actual = np.bincount(idx, minlength=len(edges) + 1) / n
        return _bin_labels(spec["edges"]), np.asarray(spec["shares"], dtype=float), actual
    levels = list(spec["shares"])
    as_text = present.astype(str)
    counts = as_text.where(as_text.isin(levels), OTHER).value_counts()
    actual = np.array([counts.get(level, 0) for level in levels] + [counts.get(OTHER, 0)], dtype=float) / n
    expected = np.array([spec["shares"][level] for level in levels] + [0.0])
    return [*levels, OTHER], expected, actual


def data_drift(profile: Mapping, frame: pd.DataFrame, columns: Sequence[str], cfg: Mapping) -> pd.DataFrame:
    """One row per input: feature, kind, psi, status, n_rows, expected_shares, actual_shares (label: share)."""
    rows = []
    for col in columns:
        spec = profile["columns"][col]
        labels, expected, actual = shares(spec, frame[col])
        value = psi(expected, actual, cfg["share_floor"])
        n_rows = int(frame[col].notna().sum())
        rows.append({"feature": col, "kind": spec["kind"], "psi": value, "status": psi_band(value, n_rows, cfg),
                     "n_rows": n_rows,
                     "expected_shares": dict(zip(labels, np.round(expected, 6).tolist(), strict=True)),
                     "actual_shares": dict(zip(labels, np.round(actual, 6).tolist(), strict=True))})
    return pd.DataFrame(rows, columns=["feature", "kind", "psi", "status", "n_rows", "expected_shares",
                                       "actual_shares"])
```

If P1's `reference_profile.json` names a key differently (`kind`, `edges`, `shares`, `null_share`), change only `shares()` and the test's hand-built profiles to the P1 names.

- [ ] **Step 5: Run**

Run: `uv run pytest tests/stage7_monitoring/test_bands_drift.py -v`
Expected: `9 passed`.

- [ ] **Step 6: Commit**

```bash
git add src/churnguard/stages/stage7_monitoring tests/stage7_monitoring/test_bands_drift.py
git commit -q -m "feat(stage7): monitoring bands from pipeline.yaml and PSI per raw input
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task E2: stage 7 `schema_drift.py` and `prediction_drift.py`

**Files:**
- Create: `src/churnguard/stages/stage7_monitoring/schema_drift.py`, `prediction_drift.py`, `tests/stage7_monitoring/test_schema_prediction.py`

- [ ] **Step 1: Write the failing test `tests/stage7_monitoring/test_schema_prediction.py`**

```python
import numpy as np
import pandas as pd
import pytest

from churnguard.core.config import load_pipeline_config
from churnguard.stages.stage7_monitoring.prediction_drift import prediction_drift, reference_flagged_share
from churnguard.stages.stage7_monitoring.schema_drift import schema_drift

CFG = load_pipeline_config().section("stage7-monitoring")
METRICS = {"val_scoreable": {"n_samples": 263, "flagged": 35}}


def test_schema_rows():
    report = {"rows_received": 1000, "rows_quarantined": 45, "extra_columns": ["Order_Count"],
              "unseen_levels": {"preferred_payment_mode": {"BNPL": 30}}}
    profile = {"columns": {"warehouse_to_home": {"null_share": 0.05}, "coupon_used": {"null_share": 0.0}}}
    frame = pd.DataFrame({"warehouse_to_home": [np.nan] * 30 + [1.0] * 70, "coupon_used": [1.0] * 100})
    rows = {(r["subject"], r["metric"]): r for r in schema_drift(report, profile, frame,
                                                                 ["warehouse_to_home", "coupon_used"], CFG)}
    assert rows[("file", "quarantine_rate")]["value"] == 0.045 and rows[("file", "quarantine_rate")]["status"] == "warning"
    assert rows[("file", "column_added")]["value"] == 1 and rows[("file", "column_added")]["status"] == "warning"
    assert rows[("file", "column_missing")]["value"] == 0 and rows[("file", "column_missing")]["status"] == "none"
    assert rows[("preferred_payment_mode", "unseen_share")]["value"] == 0.03
    assert rows[("preferred_payment_mode", "unseen_share")]["status"] == "warning"
    assert rows[("gender", "unseen_share")]["status"] == "none"
    w = rows[("warehouse_to_home", "missing_rate")]
    assert (w["value"], w["reference_value"], w["status"]) == (0.3, 0.05, "critical")
    assert rows[("coupon_used", "missing_rate")]["status"] == "none"


def test_prediction_drift_reads_the_reference_from_the_model_metrics():
    assert reference_flagged_share(METRICS) == pytest.approx(35 / 263)
    profile = {"columns": {"__score__": {"kind": "numeric", "edges": [0.1, 0.26], "shares": [0.6, 0.27, 0.13],
                                         "null_share": 0.0}}}
    probs = np.array([0.05] * 300 + [0.5] * 100)
    out = prediction_drift(profile, probs, high_count=100, scored=400, metrics=METRICS, cfg=CFG)
    assert out["flagged_share"]["value"] == 0.25 and out["flagged_share"]["status"] == "warning"
    assert out["flagged_share"]["ratio"] == pytest.approx(0.25 / (35 / 263))
    assert out["score_psi"]["status"] == "critical" and out["score_psi"]["n_rows"] == 400
    assert out["mean_probability"] == {"value": pytest.approx(0.1625), "reference": None, "status": "none"}
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/stage7_monitoring/test_schema_prediction.py -v`
Expected: FAIL, `ModuleNotFoundError`.

- [ ] **Step 3: Write `src/churnguard/stages/stage7_monitoring/schema_drift.py`**

```python
"""Schema drift (RESTRUCTURE_PLAN.md 6.3): quarantine rate, added and missing columns, unseen category share per
text column (counted by stage 6 on every received row, before quarantine), missing rate per nullable input
against the training null share. Rows are monitor_results-shaped dicts."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from churnguard.core.contract.customers import TEXT_ALLOWED
from churnguard.stages.stage7_monitoring.bands import missing_band, rate_band, unseen_band


def _row(subject: str, metric: str, value: float, reference: float | None, n_rows: int, status: str, **details) -> dict:
    return {"monitor": "schema_drift", "subject": subject, "metric": metric, "value": float(value),
            "reference_value": reference, "n_rows": n_rows, "status": status, "details": details}


def schema_drift(report: Mapping, profile: Mapping, frame: pd.DataFrame, nullable: Sequence[str],
                 cfg: Mapping) -> list[dict]:
    received = int(report["rows_received"])
    q = cfg["quarantine_rate"]
    rate = report["rows_quarantined"] / received if received else 0.0
    rows = [_row("file", "quarantine_rate", round(rate, 6), None, received, rate_band(rate, q["warning"], q["critical"])),
            _row("file", "column_added", len(report["extra_columns"]), 0, received,
                 "warning" if report["extra_columns"] else "none", columns=list(report["extra_columns"])),
            _row("file", "column_missing", 0, 0, received, "none")]
    for col in TEXT_ALLOWED:
        counts = report["unseen_levels"].get(col, {})
        share = sum(counts.values()) / received if received else 0.0
        rows.append(_row(col, "unseen_share", round(share, 6), 0.0, received,
                         unseen_band(share, cfg["unseen_share"]["critical"]), levels=counts))
    m = cfg["missing_rate_increase"]
    for col in nullable:
        value = float(frame[col].isna().mean()) if len(frame) else 0.0
        reference = float(profile["columns"][col]["null_share"])
        rows.append(_row(col, "missing_rate", round(value, 6), reference, len(frame),
                         missing_band(value - reference, m["warning"], m["critical"])))
    return rows
```

- [ ] **Step 4: Write `src/churnguard/stages/stage7_monitoring/prediction_drift.py`**

```python
"""Prediction drift (RESTRUCTURE_PLAN.md 6.4): PSI of this run's scores against the reference '__score__'
column (val scoreable probabilities), flagged share against the production model's val_scoreable flagged share
(model_versions.metrics; no copy in pipeline.yaml), and the mean probability (recorded, no band)."""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from churnguard.stages.stage7_monitoring.bands import psi_band, ratio_band
from churnguard.stages.stage7_monitoring.drift import psi, shares


def reference_flagged_share(metrics: Mapping) -> float:
    block = metrics["val_scoreable"]
    return block["flagged"] / block["n_samples"]


def prediction_drift(profile: Mapping, probabilities: np.ndarray, *, high_count: int, scored: int,
                     metrics: Mapping, cfg: Mapping) -> dict:
    labels, expected, actual = shares(profile["columns"]["__score__"], pd.Series(probabilities, dtype=float))
    value = psi(expected, actual, cfg["share_floor"])
    reference = reference_flagged_share(metrics)
    flagged = high_count / scored if scored else 0.0
    ratio = flagged / reference if reference else 0.0
    f = cfg["flagged_share_ratio"]
    return {
        "score_psi": {"psi": value, "status": psi_band(value, scored, cfg), "n_rows": scored,
                      "expected_shares": dict(zip(labels, np.round(expected, 6).tolist(), strict=True)),
                      "actual_shares": dict(zip(labels, np.round(actual, 6).tolist(), strict=True))},
        "flagged_share": {"value": flagged, "reference": reference, "ratio": ratio,
                          "status": ratio_band(ratio, f["none"], f["warning"]) if scored else "insufficient_data"},
        "mean_probability": {"value": float(np.mean(probabilities)) if scored else None, "reference": None,
                             "status": "none"},
    }
```

- [ ] **Step 5: Run**

Run: `uv run pytest tests/stage7_monitoring/test_schema_prediction.py -v`
Expected: `2 passed`.

- [ ] **Step 6: Commit**

```bash
git add src/churnguard/stages/stage7_monitoring/schema_drift.py src/churnguard/stages/stage7_monitoring/prediction_drift.py \
  tests/stage7_monitoring/test_schema_prediction.py
git commit -q -m "feat(stage7): schema drift and prediction drift
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task E3: stage 7 `alerts.py` (rules A3 to A7)

**Files:**
- Create: `src/churnguard/stages/stage7_monitoring/alerts.py`, `tests/stage7_monitoring/test_alerts.py`

- [ ] **Step 1: Write the failing test `tests/stage7_monitoring/test_alerts.py`**

```python
import pandas as pd

from churnguard.core.config import load_pipeline_config
from churnguard.stages.stage7_monitoring.alerts import drift_alerts, performance_alerts

CFG = load_pipeline_config().section("stage7-monitoring")


def _data(statuses):
    return pd.DataFrame({"feature": [f"f{i}" for i in range(len(statuses))], "psi": [0.15] * len(statuses),
                         "status": statuses})


def _schema(q="none", unseen="none"):
    return [{"subject": "file", "metric": "quarantine_rate", "value": 0.045, "status": q},
            {"subject": "preferred_payment_mode", "metric": "unseen_share", "value": 0.03, "status": unseen}]


PRED_OK = {"score_psi": {"psi": 0.01, "status": "none"}, "flagged_share": {"value": 0.13, "ratio": 1.0, "status": "none"}}


def test_a_quiet_run_raises_nothing():
    assert drift_alerts(_data(["none"] * 18), _schema(), PRED_OK, CFG) == []


def test_each_rule_fires_with_its_level():
    data = _data(["critical", "warning", "warning", "warning"] + ["none"] * 14)
    pred = {"score_psi": {"psi": 0.3, "status": "critical"}, "flagged_share": {"value": 0.3, "ratio": 2.25,
                                                                              "status": "critical"}}
    alerts = drift_alerts(data, _schema("warning", "warning"), pred, CFG)
    got = {(a.rule, a.level, a.subject) for a in alerts}
    assert got == {("A3", "warn", "file"), ("A4", "critical", "f0"), ("A4", "warn", "3 features"),
                   ("A5", "warn", "preferred_payment_mode"), ("A6", "critical", "score"),
                   ("A6", "critical", "flagged_share")}
    a4 = next(a for a in alerts if a.rule == "A4" and a.level == "critical")
    assert a4.message == "A4 critical: f0 PSI 0.150 > 0.2"


def test_a7_only_with_enough_churners_and_says_retrain():
    rows = [{"cohort": "runs/a/", "metric": "recall", "value": 0.45, "reference_value": 0.72, "status": "critical"},
            {"cohort": "runs/a/", "metric": "precision", "value": 0.48, "reference_value": 0.5, "status": "none"},
            {"cohort": "runs/b/", "metric": "recall", "value": 0.1, "reference_value": 0.72,
             "status": "insufficient_data"}]
    alerts = performance_alerts(rows)
    assert len(alerts) == 1 and alerts[0].rule == "A7" and alerts[0].level == "critical"
    assert alerts[0].message.endswith("retrain suggested")
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/stage7_monitoring/test_alerts.py -v`
Expected: FAIL, `ModuleNotFoundError`.

- [ ] **Step 3: Write `src/churnguard/stages/stage7_monitoring/alerts.py`**

```python
"""Alert rules A3 to A7 (RESTRUCTURE_PLAN.md 6.6; A1 and A2 come from the runner and stage 6; A8 and dedupe are
cut). An alert is written as a `step` event (step 'alert', level warn or critical) and into alerts.json."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

import pandas as pd

LEVEL = {"warning": "warn", "critical": "critical"}


@dataclass(frozen=True)
class Alert:
    rule: str
    level: str          # warn | critical (event_level)
    subject: str
    value: float | None
    threshold: str
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


def _alert(rule: str, status: str, subject: str, value: float | None, threshold: str, text: str) -> Alert:
    level = LEVEL[status]
    return Alert(rule, level, subject, value, threshold, f"{rule} {level}: {text}")


def drift_alerts(data: pd.DataFrame, schema: Sequence[Mapping], prediction: Mapping, cfg: Mapping) -> list[Alert]:
    out: list[Alert] = []
    for row in schema:
        if row["metric"] == "quarantine_rate" and row["status"] in LEVEL:
            out.append(_alert("A3", row["status"], "file", row["value"], str(cfg["quarantine_rate"]),
                              f"quarantine rate {row['value']:.1%}"))
    critical = cfg["psi"]["critical"]
    for row in data.itertuples(index=False):
        if row.status == "critical":
            out.append(_alert("A4", "critical", row.feature, row.psi, f"> {critical:g}",
                              f"{row.feature} PSI {row.psi:.3f} > {critical:g}"))
    warned = data[data["status"] == "warning"]
    if len(warned) >= cfg["a4_min_warning_features"]:
        out.append(_alert("A4", "warning", f"{len(warned)} features", float(len(warned)),
                          f">= {cfg['a4_min_warning_features']} features in warning",
                          f"{len(warned)} features in the PSI warning band: {', '.join(warned['feature'])}"))
    for row in schema:
        if row["metric"] == "unseen_share" and row["status"] in LEVEL:
            out.append(_alert("A5", row["status"], row["subject"], row["value"], str(cfg["unseen_share"]),
                              f"unseen categories in {row['subject']}: {row['value']:.1%} of rows"))
    score = prediction["score_psi"]
    if score["status"] == "critical":
        out.append(_alert("A6", "critical", "score", score["psi"], f"> {critical:g}",
                          f"score PSI {score['psi']:.3f} > {critical:g}"))
    flagged = prediction["flagged_share"]
    if flagged["status"] in LEVEL:
        out.append(_alert("A6", flagged["status"], "flagged_share", flagged["value"], str(cfg["flagged_share_ratio"]),
                          f"flagged share {flagged['value']:.1%} is {flagged['ratio']:.2f}x its reference"))
    return out


def performance_alerts(rows: Sequence[Mapping]) -> list[Alert]:
    out = []
    for row in rows:
        if row["metric"] in ("recall", "precision") and row["status"] in LEVEL:
            out.append(_alert("A7", row["status"], row["cohort"], row["value"], f"test_scoreable {row['reference_value']}",
                              f"cohort {row['cohort']} {row['metric']} {row['value']:.3f} vs test_scoreable "
                              f"{row['reference_value']:.3f}: retrain suggested"))
    return out
```

- [ ] **Step 4: Run**

Run: `uv run pytest tests/stage7_monitoring/test_alerts.py -v`
Expected: `3 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/churnguard/stages/stage7_monitoring/alerts.py tests/stage7_monitoring/test_alerts.py
git commit -q -m "feat(stage7): alert rules A3 to A7
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task E4: outcomes contract, label windows and cohort performance

**Files:**
- Create: `src/churnguard/core/contract/outcomes.py`, `src/churnguard/stages/stage7_monitoring/labels.py`, `src/churnguard/stages/stage7_monitoring/performance.py`, `tests/stage7_monitoring/test_labels_performance.py`

- [ ] **Step 1: Write the failing test `tests/stage7_monitoring/test_labels_performance.py`**

```python
from datetime import date

import numpy as np
import pandas as pd
import pytest

from churnguard.core.config import load_pipeline_config
from churnguard.core.contract.outcomes import OUTCOME_COLUMNS, validate_outcomes
from churnguard.stages.stage7_monitoring.labels import window_for
from churnguard.stages.stage7_monitoring.performance import cohort_metrics, grade

PERF = load_pipeline_config().section("stage7-monitoring")["performance"]


def test_outcome_contract():
    raw = pd.DataFrame({"customer_id": ["A-1", "A-2", "bad id", "A-4"],
                        "churn_date": ["2027-01-30", "", "", "not a date"],
                        "observed_through": ["2027-02-18"] * 4})
    result = validate_outcomes(raw)
    assert OUTCOME_COLUMNS == ("customer_id", "churn_date", "observed_through")
    assert result.valid["customer_id"].tolist() == ["A-1", "A-2"]
    assert result.valid["churn_date"].tolist() == [date(2027, 1, 30), None]
    assert result.quarantined["row_number"].tolist() == [4, 5]
    assert result.missing == [] and validate_outcomes(raw.drop(columns=["observed_through"])).missing == [
        "observed_through"]


def test_window_rules():
    linked = window_for(prediction_as_of=date(2027, 1, 19), observed_through=date(2027, 2, 18), window_days=30,
                        churn_date=date(2027, 1, 30))
    assert linked == (date(2027, 1, 19), date(2027, 2, 18), True, date(2027, 1, 30))
    later = window_for(prediction_as_of=date(2027, 1, 19), observed_through=date(2027, 2, 18), window_days=30,
                       churn_date=date(2027, 3, 1))
    assert later == (date(2027, 1, 19), date(2027, 2, 18), False, None)
    unlinked = window_for(prediction_as_of=None, observed_through=date(2027, 2, 18), window_days=30, churn_date=None)
    assert unlinked == (date(2027, 1, 19), date(2027, 2, 18), False, None)


def test_cohort_metrics_and_grades():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.1, 0.7, 0.2, 0.1, 0.1, 0.1])
    m = cohort_metrics(y, p, threshold=0.5, cost_fn=150.0, cost_fp=15.0)
    assert (m["n_labelled"], m["n_churned"], m["tp"], m["fp"], m["fn"], m["tn"]) == (8, 3, 2, 1, 1, 4)
    assert m["recall"] == pytest.approx(2 / 3) and m["precision"] == pytest.approx(2 / 3)
    assert m["business_cost_eur"] == 165.0 and 0 < m["auc_roc"] <= 1 and m["brier"] > 0
    assert cohort_metrics(np.zeros(4), np.full(4, 0.1), 0.5, 150.0, 15.0)["auc_roc"] is None
    grades = grade(m, {"recall": 0.72, "precision": 0.5}, PERF)
    assert grades == {"recall": "insufficient_data", "precision": "insufficient_data"}
    big = {**m, "n_churned": 40, "recall": 0.45, "precision": 0.55}
    assert grade(big, {"recall": 0.72, "precision": 0.5}, PERF) == {"recall": "critical", "precision": "none"}
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/stage7_monitoring/test_labels_performance.py -v`
Expected: FAIL, `ModuleNotFoundError`.

- [ ] **Step 3: Write `src/churnguard/core/contract/outcomes.py`**

```python
"""The outcomes file contract (STAGE_PIPELINE_PLAN.md 5.7): customer_id, churn_date (date or empty),
observed_through (date). A missing column rejects the file; a failing row goes to quarantine_rows."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from churnguard.core.contract.customers_schema import ID_PATTERN

OUTCOME_COLUMNS = ("customer_id", "churn_date", "observed_through")


@dataclass
class OutcomeContract:
    valid: pd.DataFrame
    quarantined: pd.DataFrame
    missing: list[str] = field(default_factory=list)
    extra: list[str] = field(default_factory=list)


def _date(value) -> date | None | str:
    if value is None or (isinstance(value, float) and pd.isna(value)) or str(value).strip() == "":
        return None
    try:
        return date.fromisoformat(str(value).strip())
    except ValueError:
        return "invalid"


def validate_outcomes(raw: pd.DataFrame) -> OutcomeContract:
    missing = [c for c in OUTCOME_COLUMNS if c not in raw.columns]
    extra = [c for c in raw.columns if c not in OUTCOME_COLUMNS]
    empty = pd.DataFrame(columns=["row_number", "customer_id", "raw_record", "failed_checks"])
    if missing:
        return OutcomeContract(pd.DataFrame(columns=list(OUTCOME_COLUMNS)), empty, missing, extra)
    good, bad = [], []
    for i, row in raw.reset_index(drop=True).iterrows():
        cid = None if pd.isna(row["customer_id"]) else str(row["customer_id"])
        churn, through = _date(row["churn_date"]), _date(row["observed_through"])
        checks = []
        if cid is None or not pd.Series([cid]).str.match(ID_PATTERN).iloc[0]:
            checks.append({"column": "customer_id", "check": "id_pattern", "value": cid})
        if churn == "invalid":
            checks.append({"column": "churn_date", "check": "date", "value": str(row["churn_date"])})
        if through in (None, "invalid"):
            checks.append({"column": "observed_through", "check": "date", "value": str(row["observed_through"])})
        if checks:
            bad.append({"row_number": i + 2, "customer_id": cid,
                        "raw_record": {k: (None if pd.isna(v) else str(v)) for k, v in row.items()},
                        "failed_checks": checks})
        else:
            good.append({"customer_id": cid, "churn_date": churn, "observed_through": through})
    return OutcomeContract(pd.DataFrame(good, columns=list(OUTCOME_COLUMNS)),
                           pd.DataFrame(bad, columns=list(empty.columns)) if bad else empty, missing, extra)
```

- [ ] **Step 4: Write `src/churnguard/stages/stage7_monitoring/labels.py`**

```python
"""One closed 30-day window per outcome row (RESTRUCTURE_PLAN.md 6.5). Linked: the customer's latest prediction
whose window has closed (as_of + 30 <= observed_through) and has no outcome yet; the window is
[as_of, as_of + 30). Unlinked (ONBOARDING, never scored): [observed_through - 30, observed_through)."""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

LINK_SQL = """SELECT DISTINCT ON (p.customer_id) p.customer_id, p.prediction_id, p.as_of_date
FROM predictions p
LEFT JOIN customer_outcomes o ON o.prediction_id = p.prediction_id
WHERE p.customer_id = ANY(%(ids)s) AND o.outcome_id IS NULL
  AND p.as_of_date + %(window_days)s <= %(observed_through)s
ORDER BY p.customer_id, p.as_of_date DESC"""


def window_for(*, prediction_as_of: date | None, observed_through: date, window_days: int,
               churn_date: date | None) -> tuple[date, date, bool, date | None]:
    start = prediction_as_of if prediction_as_of is not None else observed_through - timedelta(days=window_days)
    end = start + timedelta(days=window_days)
    churned = churn_date is not None and start <= churn_date < end
    return start, end, churned, churn_date if churned else None


def build_windows(conn, outcomes: pd.DataFrame, window_days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(windows, unknown): windows has customer_id, prediction_id, window_start, window_end, churned, churn_date;
    unknown lists rows whose customer_id is not in `customers` (they go to quarantine)."""
    ids = outcomes["customer_id"].tolist()
    known = {r[0] for r in conn.execute("SELECT customer_id FROM customers WHERE customer_id = ANY(%s)", (ids,))}
    rows, unknown = [], []
    for through, group in outcomes.groupby("observed_through", sort=True):
        links = {r[0]: (r[1], r[2]) for r in conn.execute(
            LINK_SQL, {"ids": group["customer_id"].tolist(), "window_days": window_days, "observed_through": through})}
        for row in group.itertuples(index=False):
            if row.customer_id not in known:
                unknown.append(row.customer_id)
                continue
            prediction_id, as_of = links.get(row.customer_id, (None, None))
            start, end, churned, churn_date = window_for(prediction_as_of=as_of, observed_through=through,
                                                         window_days=window_days, churn_date=row.churn_date)
            rows.append({"customer_id": row.customer_id, "prediction_id": prediction_id, "window_start": start,
                         "window_end": end, "churned": churned, "churn_date": churn_date})
    return pd.DataFrame(rows), pd.DataFrame({"customer_id": unknown})
```

- [ ] **Step 5: Write `src/churnguard/stages/stage7_monitoring/performance.py`**

```python
"""Cohort performance on delayed labels (RESTRUCTURE_PLAN.md 6.5). Stage 7 computes AUC and Brier here and
stores them in monitor_results; the dashboard only reads them (conflict 16)."""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score

from churnguard.stages.stage7_monitoring.bands import drop_band

COHORT_SQL = """SELECT p.batch_run_id::text, r.run_dir, p.churn_probability, p.threshold_used, o.churned,
       mv.cost_fn_eur, mv.cost_fp_eur, p.model_version_id
FROM customer_outcomes o
JOIN predictions p ON p.prediction_id = o.prediction_id
JOIN batch_runs r ON r.batch_run_id = p.batch_run_id
JOIN model_versions mv ON mv.model_version_id = p.model_version_id
WHERE p.batch_run_id IN (SELECT DISTINCT p2.batch_run_id FROM customer_outcomes o2
                         JOIN predictions p2 ON p2.prediction_id = o2.prediction_id
                         WHERE o2.labels_batch_run_id = %s)
ORDER BY p.batch_run_id, p.prediction_id"""


def cohort_metrics(y: np.ndarray, p: np.ndarray, threshold: float, cost_fn: float, cost_fp: float) -> dict:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    flagged = p >= threshold
    tp = int(np.sum(flagged & (y == 1)))
    fp = int(np.sum(flagged & (y == 0)))
    fn = int(np.sum(~flagged & (y == 1)))
    tn = int(np.sum(~flagged & (y == 0)))
    both = len(set(y.tolist())) == 2
    return {"n_labelled": len(y), "n_churned": int(y.sum()), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "recall": tp / (tp + fn) if tp + fn else None, "precision": tp / (tp + fp) if tp + fp else None,
            "auc_roc": float(roc_auc_score(y, p)) if both else None,
            "brier": float(brier_score_loss(y, p)) if len(y) else None,
            "business_cost_eur": float(fn * cost_fn + fp * cost_fp)}


def grade(metrics: Mapping, reference: Mapping, perf: Mapping) -> dict[str, str]:
    return {name: drop_band(metrics[name], reference[name], metrics["n_churned"], perf) for name in perf["metrics"]}


def cohorts_for(conn, labels_batch_run_id: str) -> list[dict]:
    """Every cohort (scoring run) that received outcomes in this labels run, graded on all its outcomes."""
    rows = conn.execute(COHORT_SQL, (labels_batch_run_id,)).fetchall()
    out: dict[str, dict] = {}
    for run_id, run_dir, prob, threshold, churned, cost_fn, cost_fp, mv in rows:
        c = out.setdefault(run_id, {"cohort_batch_run_id": run_id, "cohort": run_dir, "model_version_id": mv,
                                    "threshold": threshold, "cost_fn": float(cost_fn), "cost_fp": float(cost_fp),
                                    "y": [], "p": []})
        c["y"].append(int(churned))
        c["p"].append(prob)
    return list(out.values())
```

- [ ] **Step 6: Run**

Run: `uv run pytest tests/stage7_monitoring/test_labels_performance.py -v`
Expected: `3 passed`.

- [ ] **Step 7: Commit**

```bash
git add src/churnguard/core/contract/outcomes.py src/churnguard/stages/stage7_monitoring/labels.py \
  src/churnguard/stages/stage7_monitoring/performance.py tests/stage7_monitoring/test_labels_performance.py
git commit -q -m "feat(stage7): outcomes contract, label windows and cohort performance
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task E5: stage 7 `store.py` and `stage.py` (scoring and labels runs)

**Files:**
- Create: `src/churnguard/stages/stage7_monitoring/store.py`, `src/churnguard/stages/stage7_monitoring/stage.py`, `tests/stage7_monitoring/test_stage7.py`
- Modify: `tests/ops_helpers.py` (outcomes file helper)

- [ ] **Step 1: Append to `tests/ops_helpers.py`**

```python
def landed_outcomes_file(settings, paths, *, prefix: str, scored_as_of: str, observed_through: str,
                         database: str = "test"):
    """outcomes_<observed_through>.csv for the 312 test-split customers landed under <prefix>: churners (source
    label 1) churn 10 days after scored_as_of, everyone else has an empty churn_date."""
    from datetime import date, timedelta

    import pandas as pd
    rows, _ = split_rows(settings, database)
    churn_day = (date.fromisoformat(scored_as_of) + timedelta(days=10)).isoformat()
    frame = pd.DataFrame({"customer_id": [f"{prefix}-{int(c)}" for c in rows["customer_id"]],
                          "churn_date": [churn_day if y == 1 else "" for y in rows["churn"]],
                          "observed_through": observed_through})
    paths.incoming_dir.mkdir(parents=True, exist_ok=True)
    path = paths.incoming_dir / f"outcomes_{observed_through}.csv"
    frame.to_csv(path, index=False)
    return path
```

- [ ] **Step 2: Write the failing test `tests/stage7_monitoring/test_stage7.py`**

```python
import io
import json

import pytest
from ops_helpers import landed_customers_file, landed_outcomes_file

from churnguard.core.db import connect
from churnguard.core.manifest import read_manifest
from churnguard.core.paths import Paths
from churnguard.core.runner import RunOptions, run_scoring

pytestmark = [pytest.mark.db, pytest.mark.data]
STAGE = "stage7-monitoring"


@pytest.fixture(scope="module")
def runs(promoted_model, settings):
    paths = Paths(work=promoted_model.work)
    scoring = run_scoring(landed_customers_file(settings, paths, as_of="2027-04-01", prefix="E5", bad_rows=6),
                          RunOptions(database="test", to_stage=7), settings=settings, paths=paths, out=io.StringIO())
    labels = run_scoring(landed_outcomes_file(settings, paths, prefix="E5", scored_as_of="2027-04-01",
                                              observed_through="2027-05-01"),
                         RunOptions(database="test", to_stage=7), settings=settings, paths=paths, out=io.StringIO())
    again = run_scoring(landed_outcomes_file(settings, paths, prefix="E5", scored_as_of="2027-04-01",
                                             observed_through="2027-05-02"),
                        RunOptions(database="test", to_stage=7), settings=settings, paths=paths, out=io.StringIO())
    return scoring, labels, again


def test_scoring_run_monitoring(runs, settings, test_db):
    scoring = runs[0]
    assert scoring.status == "completed"
    folder = scoring.run_dir / STAGE
    drift = (folder / "data_drift.csv").read_text().splitlines()
    assert len(drift) == 19 and drift[0].startswith("feature,kind,psi,status,n_rows")
    pred = json.loads((folder / "prediction_drift.json").read_text())
    assert pred["score_psi"]["status"] == "insufficient_data"      # 262 scored < 300
    alerts = json.loads((folder / "alerts.json").read_text())
    assert {a["rule"] for a in alerts} <= {"A3", "A4", "A5", "A6"}
    assert any(a["rule"] == "A5" and a["subject"] == "gender" for a in alerts)   # the planted 'Unknown' gender rows
    with connect(settings, "read", test_db) as conn:
        kinds = dict(conn.execute("SELECT monitor::text, count(*) FROM monitor_results WHERE batch_run_id = %s "
                                  "GROUP BY 1", (scoring.batch_run_id,)).fetchall())
        summary = conn.execute("SELECT max_psi_feature, drift_alert, alerts_raised FROM batch_runs "
                               "WHERE batch_run_id = %s", (scoring.batch_run_id,)).fetchone()
        alert_events = conn.execute("SELECT count(*) FROM pipeline_events WHERE batch_run_id = %s AND step = 'alert' "
                                    "AND level IN ('warn', 'critical')", (scoring.batch_run_id,)).fetchone()[0]
    assert kinds == {"data_drift": 18, "schema_drift": 13, "prediction_drift": 3}
    assert summary[0] is not None and summary[2] == len(alerts) == alert_events
    assert scoring.exit_code == (2 if alerts else 0)


def test_labels_run_links_windows_and_grades_the_cohort(runs, settings, test_db):
    scoring, labels, _ = runs
    assert labels.status == "completed" and list(labels.levels) == [STAGE]
    m = read_manifest(labels.run_dir / STAGE / "manifest.json")
    assert (m["metrics"]["outcomes_loaded"], m["metrics"]["outcomes_skipped"]) == (312, 0)
    assert (m["metrics"]["linked"], m["metrics"]["unlinked"]) == (262, 50)
    with connect(settings, "read", test_db) as conn:
        perf = dict(conn.execute("SELECT metric, status::text FROM monitor_results WHERE batch_run_id = %s AND "
                                 "monitor = 'performance' AND cohort_batch_run_id = %s",
                                 (labels.batch_run_id, scoring.batch_run_id)).fetchall())
        inactive = conn.execute("SELECT count(*) FROM customers WHERE customer_id LIKE 'E5-%%' AND NOT is_active"
                                ).fetchone()[0]
        churned = conn.execute("SELECT count(*) FROM customer_outcomes o JOIN customers c USING (customer_id) "
                               "WHERE c.customer_id LIKE 'E5-%%' AND o.churned").fetchone()[0]
    assert perf["recall"] == "insufficient_data" and perf["n_churned"] == "none"   # 25 churners < 30
    assert inactive == churned > 0
    cohort = (labels.run_dir / STAGE / "cohort_performance.csv").read_text().splitlines()
    assert cohort[0].startswith("cohort_batch_run_id,cohort,n_labelled,n_churned,tp,fp,fn,tn") and len(cohort) == 2


def test_overlapping_windows_are_skipped_not_failed(runs):
    again = runs[2]
    m = read_manifest(again.run_dir / STAGE / "manifest.json")
    assert again.status == "completed"
    assert m["metrics"]["outcomes_loaded"] == 0 and m["metrics"]["outcomes_skipped"] == 312
```

- [ ] **Step 3: Run it to see it fail**

Run: `uv run pytest tests/stage7_monitoring/test_stage7.py -v`
Expected: FAIL, the runs end FAILED with `stage7-monitoring is not built yet`.

- [ ] **Step 4: Write `src/churnguard/stages/stage7_monitoring/store.py`**

```python
"""Stage 7 database writes: monitor_results, the batch_runs drift and outcome summary, customer_outcomes,
deactivation. One transaction per stage; the caller commits."""
from __future__ import annotations

from collections.abc import Iterable, Mapping

import pandas as pd
from psycopg.types.json import Jsonb

from churnguard.core.manifest import to_jsonable


def insert_monitor_rows(conn, batch_run_id: str, model_version_id: int | None, rows: Iterable[Mapping]) -> int:
    params = [(batch_run_id, r.get("cohort_batch_run_id"), model_version_id, r["monitor"], r["subject"], r["metric"],
               r.get("value"), r.get("reference_value"), r.get("n_rows"), r["status"],
               Jsonb(to_jsonable(r.get("details", {})))) for r in rows]
    with conn.cursor() as cur:
        cur.executemany("INSERT INTO monitor_results (batch_run_id, cohort_batch_run_id, model_version_id, monitor, "
                        "subject, metric, value, reference_value, n_rows, status, details) VALUES (%s, %s, %s, "
                        "%s::monitor_kind, %s, %s, %s, %s, %s, %s::monitor_status, %s)", params)
    return len(params)


def close_drift(conn, batch_run_id: str, data: pd.DataFrame, alerts: int, drift_alert: bool) -> None:
    top = data.sort_values("psi", ascending=False).iloc[0]
    conn.execute("UPDATE batch_runs SET max_psi = %s, max_psi_feature = %s, drift_alert = %s, alerts_raised = %s "
                 "WHERE batch_run_id = %s", (float(top["psi"]), top["feature"], drift_alert, alerts, batch_run_id))


def insert_outcomes(conn, labels_batch_run_id: str, windows: pd.DataFrame, source: str) -> tuple[int, int]:
    """(loaded, skipped): ON CONFLICT DO NOTHING turns an overlapping window into a counted skip."""
    loaded = 0
    for w in windows.itertuples(index=False):
        cur = conn.execute(
            "INSERT INTO customer_outcomes (customer_id, prediction_id, window_start, window_end, churned, churn_date, "
            "source, observed_at, labels_batch_run_id) VALUES (%s, %s, %s, %s, %s, %s, %s::outcome_source, now(), %s) "
            "ON CONFLICT DO NOTHING",
            (w.customer_id, None if pd.isna(w.prediction_id) else int(w.prediction_id), w.window_start, w.window_end,
             bool(w.churned), w.churn_date, source, labels_batch_run_id))
        loaded += cur.rowcount
    return loaded, len(windows) - loaded


def deactivate_churned(conn, labels_batch_run_id: str) -> int:
    cur = conn.execute("UPDATE customers SET is_active = false, deactivated_at = now() WHERE is_active AND customer_id "
                       "IN (SELECT customer_id FROM customer_outcomes WHERE labels_batch_run_id = %s AND churned)",
                       (labels_batch_run_id,))
    return cur.rowcount


def close_outcomes(conn, batch_run_id: str, *, received: int, quarantined: int, loaded: int, skipped: int,
                   alerts: int) -> None:
    conn.execute("UPDATE batch_runs SET rows_received = %s, rows_quarantined = %s, rows_loaded = %s, "
                 "outcomes_loaded = %s, outcomes_skipped = %s, alerts_raised = %s WHERE batch_run_id = %s",
                 (received, quarantined, received - quarantined, loaded, skipped, alerts, batch_run_id))
```

- [ ] **Step 5: Write `src/churnguard/stages/stage7_monitoring/stage.py`** with this skeleton and the two step tables

```python
"""stage7-monitoring (STAGE_PIPELINE_PLAN.md 5.7). Scoring runs: drift_data, drift_schema, drift_prediction,
alert. Labels runs: land_outcomes, validate_outcomes, labels, performance, alert."""
from __future__ import annotations

import json

import pandas as pd

from churnguard.core.contract.customers import INPUT_COLUMNS, NULLABLE
from churnguard.core.contract.customers_schema import GATE_COLUMNS
from churnguard.core.contract.outcomes import validate_outcomes
from churnguard.core.hashing import sha256_file
from churnguard.core.landing import move_processed, move_rejected, parse_name
from churnguard.core.manifest import db_entry, to_jsonable
from churnguard.core.registry import production_row
from churnguard.core.runner import StageContext, StageFailed
from churnguard.stages.stage6_batch_scoring.store import insert_quarantine
from churnguard.stages.stage7_monitoring import store
from churnguard.stages.stage7_monitoring.alerts import Alert, drift_alerts, performance_alerts
from churnguard.stages.stage7_monitoring.drift import data_drift
from churnguard.stages.stage7_monitoring.labels import build_windows
from churnguard.stages.stage7_monitoring.performance import cohort_metrics, cohorts_for, grade
from churnguard.stages.stage7_monitoring.prediction_drift import prediction_drift
from churnguard.stages.stage7_monitoring.schema_drift import schema_drift

STAGE = "stage7-monitoring"
LIVE_NULLABLE = [c for c in NULLABLE if c not in GATE_COLUMNS]


def _raise_alerts(ctx: StageContext, alerts: list[Alert]) -> None:
    """Each alert: a step event (step 'alert'), a manifest warning, ctx.alert for exit code 2."""
    for a in alerts:
        ctx.events.step(STAGE, "alert", a.level, a.message, a.to_dict())
        (ctx.critical if a.level == "critical" else ctx.warn)(a.message)
    ctx.alert = ctx.alert or bool(alerts)
    ctx.out("alerts.json").write_text(json.dumps([a.to_dict() for a in alerts], indent=2) + "\n", encoding="utf-8")
    ctx.add_output_file("alerts.json", role="report", rows=len(alerts))


def run(ctx: StageContext) -> None:
    ctx.folder.mkdir(parents=True, exist_ok=True)
    if ctx.run.kind == "scoring":
        _scoring(ctx)
    else:
        _labels(ctx)
```

**Scoring run** (`_scoring(ctx)`; `cfg = ctx.section`; one `conn = ctx.connect()`, committed after `alert`):

| Step | Does | `s.detail` |
|---|---|---|
| `drift_data` | `used = json.loads(ctx.input_file("stage6-batch_scoring", "model_used.json").read_text())`; `report = json.loads(ctx.input_file("stage6-batch_scoring", "contract_report.json").read_text())`; `row = production_row(conn)` and the registry path `ref = ctx.paths.base / used["artifact_dir"] / "reference_profile.json"`; `sha256_file(ref) != used["hashes"]["reference_profile.json"]` -> `StageFailed("reference profile sha256 differs from model_used.json")`; `profile = json.loads(ref.read_text())`; `ctx.record_input({"kind": "file", "path": f"{used['artifact_dir']}/reference_profile.json", "sha256": ..., "verified": True})`; frame = `SELECT customer_id, <18 inputs> FROM customers WHERE last_seen_run_id = %s` (record `db_entry("customers", where="last_seen_run_id = this run", rows=n, from_stage="stage6-batch_scoring")`); `data = data_drift(profile, frame, INPUT_COLUMNS, cfg)` (numeric columns cast to float first); write `data_drift.csv` (shares as JSON strings) | `18 inputs: 0 critical, 1 warning; max PSI tenure_months 0.124` |
| `drift_schema` | `rows = schema_drift(report, profile, frame, LIVE_NULLABLE, cfg)`; write `schema_drift.csv` (subject, metric, value, reference, status) | `quarantine rate 1.9 % (none); unseen share 0 %; 0 columns added` |
| `drift_prediction` | `probs = SELECT churn_probability FROM predictions WHERE batch_run_id = %s` (record `db_entry("predictions", where="batch_run_id = this run", rows=n, from_stage="stage6-batch_scoring")`); `high = SELECT high_count, customers_scored FROM batch_runs`; `pred = prediction_drift(profile, probs, high_count=..., scored=..., metrics=row["metrics"], cfg=cfg)`; write `prediction_drift.json` | `score PSI 0.031 (none); flagged share 13.7 % vs 13.3 % (1.03x, none)` |
| `alert` | `alerts = drift_alerts(data, rows, pred, cfg)`; `store.insert_monitor_rows(conn, run, mv_id, [*data rows as monitor 'data_drift' metric 'psi' with details {expected_shares, actual_shares}, *rows, score_psi (subject 'score', metric 'psi'), flagged_share (subject 'score', metric 'flagged_share', reference_value), mean_probability (subject 'score', metric 'mean_probability')])`; `store.close_drift(conn, run, data, len(alerts), drift_alert=any(a.rule in ("A4", "A6") for a in alerts))`; `conn.commit()`; `_raise_alerts(ctx, alerts)` | `3 alerts: A5 warn, A3 warn, A4 critical` or `no alerts` |

Outputs: `data_drift.csv` (export, primary), `schema_drift.csv` (export), `prediction_drift.json` (report), `alerts.json`, `add_output_db("monitor_results", role="truth", rows_written=n)`. Metrics: `max_psi`, `max_psi_feature`, `features_warning`, `features_critical`, `quarantine_rate`, `unseen_share_max`, `score_psi`, `flagged_share`, `flagged_share_reference`, `mean_probability`, `alerts`. `ctx.decision("bands", "read from config/pipeline.yaml: stage7-monitoring", "RESTRUCTURE_PLAN.md 5.1", f"psi {cfg['psi']}")` so the pane can draw band lines from the manifest. `ctx.set_next("stage8-reporting", ["stage7-monitoring/alerts.json", "stage7-monitoring/prediction_drift.json", "v_top_at_risk", "v_churn_trend"])`.

**Labels run** (`_labels(ctx)`):

| Step | Does | `s.detail` |
|---|---|---|
| `land_outcomes` | as stage 6 `land`, but the prefix must be `outcomes`; `UPDATE batch_runs SET source_file, source_sha256, as_of_date` (autocommit connection; `UniqueViolation` -> StageFailed "already processed"); write `outcomes_receipt.json`; record the file input | `outcomes_2027-05-01.csv   312 rows   sha256 ...` |
| `validate_outcomes` | `result = validate_outcomes(pd.read_csv(path, dtype=str, keep_default_na=False))`; missing -> `move_rejected` + A2 critical step event (step `validate_outcomes`, message `A2 critical: outcomes file rejected, missing column ...`) + `StageFailed(..., error_type="ContractRejected")`; write `outcomes_contract_report.json` `{expected_columns, found_columns, extra_columns, rows_received, rows_valid, rows_quarantined, failures_per_check}` | `3 columns present; 0 rows fail the contract` |
| `labels` | `conn = ctx.connect()`; `windows, unknown = build_windows(conn, result.valid, cfg["label_window_days"])`; unknown customers join `result.quarantined` with check `{"column": "customer_id", "check": "known_customer"}`; `insert_quarantine(conn, run, quarantined)`; `loaded, skipped = store.insert_outcomes(conn, run, windows, cfg["outcome_source"])`; `deactivated = store.deactivate_churned(conn, run)`; write `outcomes_loaded.csv` | `312 windows: 262 linked, 50 unlinked; 312 loaded, 0 skipped; 25 customers deactivated` |
| `performance` | `row = production_row(conn)`; for each `c in cohorts_for(conn, run)`: `m = cohort_metrics(c["y"], c["p"], c["threshold"], c["cost_fn"], c["cost_fp"])`, `g = grade(m, row["metrics"]["test_scoreable"], cfg["performance"])`; monitor rows (monitor `performance`, subject = cohort run_dir, `cohort_batch_run_id`, metrics recall, precision, auc_roc, brier, business_cost_eur, n_labelled, n_churned; recall and precision get `g`, the rest `none`); write `cohort_performance.csv` (cohort_batch_run_id, cohort, n_labelled, n_churned, tp, fp, fn, tn, recall, precision, auc_roc, brier, business_cost_eur, recall_status, precision_status) | `1 cohort graded: recall 0.720, precision 0.500 (insufficient_data: 25 churners < 30)` |
| `alert` | `alerts = performance_alerts([{**r, "cohort": r["subject"]} for r in perf_rows])`; `store.insert_monitor_rows(...)`; `store.close_outcomes(...)`; `conn.commit()`; `move_processed(path, ctx.paths.processed_dir(ctx.run.run_id))`; `_raise_alerts(ctx, alerts)` | `no alerts` or `A7 critical: cohort ... retrain suggested` |

Metrics: `rows_received`, `rows_quarantined`, `linked`, `unlinked`, `outcomes_loaded`, `outcomes_skipped`, `deactivated`, `cohorts_graded`, `alerts`. Outputs: the three JSON/CSV files, `alerts.json`, db `customer_outcomes`, `monitor_results`, `customers` (rows_written = deactivated), `quarantine_rows`, external moved file. `ctx.set_next("stage8-reporting", ["stage7-monitoring/alerts.json", "stage7-monitoring/cohort_performance.csv", "v_cohort_performance", "v_churn_trend"])`.

- [ ] **Step 6: Run**

Run: `uv run pytest tests/stage7_monitoring -v`
Expected: all pass (`9` + `2` + `3` + `3` + `3` = `20 passed`).

- [ ] **Step 7: Commit**

```bash
git add src/churnguard/stages/stage7_monitoring tests/stage7_monitoring/test_stage7.py tests/ops_helpers.py
git commit -q -m "feat(stage7): monitoring stage for scoring and labels runs
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task E6: `config/offers.yaml` and `core/offers.py`

**Files:**
- Create: `config/offers.yaml`, `src/churnguard/core/offers.py`, `tests/core/test_offers.py`

- [ ] **Step 1: Write the failing test `tests/core/test_offers.py`**

```python
import pytest
import yaml

from churnguard.core.config import ConfigError
from churnguard.core.offers import OfferBook

BOOK = OfferBook.load()


def _r(*features):
    return [{"feature": f, "label": f, "value": 1, "shap": 0.1} for f in features]


@pytest.mark.parametrize("tier,reasons,rule", [
    ("HIGH", _r("tenure_months", "complain"), "R01"),
    ("MEDIUM", _r("complaint_satisfaction_interaction"), "R01"),
    ("ONBOARDING", [], "R02"),
    ("HIGH", _r("day_since_last_order", "complain"), "R01"),
    ("HIGH", _r("day_since_last_order"), "R03"),
    ("MEDIUM", _r("warehouse_to_home"), "R04"),
    ("HIGH", _r("discount_dependency_ratio"), "R05"),
    ("HIGH", _r("cashback_per_order"), "R06"),
    ("HIGH", _r("tenure_months"), "R98"),
    ("MEDIUM", _r("tenure_months"), "R99"),
])
def test_first_match_wins(tier, reasons, rule):
    assert BOOK.match(tier, reasons).rule_id == rule


def test_low_has_no_offer():
    assert BOOK.match("LOW", _r("complain")) is None


@pytest.mark.parametrize("field", ["gender", "marital_status"])
def test_a_rule_on_a_protected_field_is_refused(tmp_path, field):
    data = yaml.safe_load(BOOK.path.read_text())
    data["rules"][0]["when"]["first_reason"] = [field]
    path = tmp_path / "offers.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ConfigError, match=field):
        OfferBook.load(path)
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/core/test_offers.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'churnguard.core.offers'`.

- [ ] **Step 3: Write `config/offers.yaml`** (RESTRUCTURE_PLAN.md 7.7; costs and texts are placeholders for Marco)

```yaml
# Retention offers: an ordered rule table, the first match wins. Reason features are the reason groups of
# stage 6 (source columns, or a multi-source engineered feature). Rules never read gender or marital_status;
# OfferBook.load refuses such a rule. Offers are chosen at display time and never stored.
rules:
  - {id: R01, name: complaint_recovery, when: {tiers: [HIGH, MEDIUM], any_reason: [complain, complaint_satisfaction_interaction]},
     action: "Service recovery call within 48 h, before any discount", channel: phone, owner: customer service, cost_eur: 0}
  - {id: R02, name: onboarding, when: {tiers: [ONBOARDING]},
     action: "Welcome call in week 1 plus a first-order guide", channel: phone or email, owner: sales, cost_eur: 0}
  - {id: R03, name: win_back, when: {tiers: [HIGH, MEDIUM], first_reason: [day_since_last_order, recency_risk_score]},
     action: "Win-back email with a 10 % voucher", channel: email, owner: marketing, cost_eur: 15}
  - {id: R04, name: delivery_distance, when: {tiers: [HIGH, MEDIUM], first_reason: [warehouse_to_home]},
     action: "Free express shipping on the next order", channel: email, owner: marketing, cost_eur: 8}
  - {id: R05, name: discount_dependent, when: {tiers: [HIGH, MEDIUM], first_reason: [discount_dependency_ratio]},
     action: "Loyalty points instead of more coupons", channel: app push, owner: marketing, cost_eur: 5}
  - {id: R06, name: low_cashback, when: {tiers: [HIGH, MEDIUM], first_reason: [cashback_per_order]},
     action: "Cashback boost for 30 days", channel: app push, owner: marketing, cost_eur: 10}
  - {id: R98, name: high_default, when: {tiers: [HIGH]},
     action: "Personal call by an account manager", channel: phone, owner: sales, cost_eur: 0}
  - {id: R99, name: medium_default, when: {tiers: [MEDIUM]},
     action: "Nurture email sequence", channel: email, owner: marketing, cost_eur: 2}
```

- [ ] **Step 4: Write `src/churnguard/core/offers.py`**

```python
"""The offer rule engine over config/offers.yaml (RESTRUCTURE_PLAN.md 7.7). Used by stage 8 and the dashboard."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml

from churnguard.core.config import ConfigError
from churnguard.core.paths import REPO_ROOT

PROTECTED = ("gender", "marital_status")
WHEN_KEYS = {"tiers", "any_reason", "first_reason"}


@dataclass(frozen=True)
class Offer:
    rule_id: str
    name: str
    action: str
    channel: str
    owner: str
    cost_eur: float


@dataclass(frozen=True)
class OfferBook:
    path: Path
    rules: tuple[dict, ...]

    @classmethod
    def load(cls, path: Path | None = None) -> OfferBook:
        path = REPO_ROOT / "config" / "offers.yaml" if path is None else Path(path)
        rules = yaml.safe_load(path.read_text(encoding="utf-8"))["rules"]
        for rule in rules:
            when = rule["when"]
            if set(when) - WHEN_KEYS:
                raise ConfigError(f"{path}: rule {rule['id']} has unknown keys {sorted(set(when) - WHEN_KEYS)}")
            for key in ("any_reason", "first_reason"):
                bad = [f for f in when.get(key, []) if f in PROTECTED]
                if bad:
                    raise ConfigError(f"{path}: rule {rule['id']} reads protected field {bad[0]}")
        return cls(path, tuple(rules))

    def match(self, tier: str, reasons: Sequence[Mapping]) -> Offer | None:
        features = [r["feature"] for r in reasons]
        for rule in self.rules:
            when = rule["when"]
            if tier not in when["tiers"]:
                continue
            if "any_reason" in when and not set(when["any_reason"]) & set(features):
                continue
            if "first_reason" in when and (not features or features[0] not in when["first_reason"]):
                continue
            return Offer(rule["id"], rule["name"], rule["action"], rule["channel"], rule["owner"],
                         float(rule["cost_eur"]))
        return None
```

- [ ] **Step 5: Run**

Run: `uv run pytest tests/core/test_offers.py -v`
Expected: `13 passed`.

- [ ] **Step 6: Commit**

```bash
git add config/offers.yaml src/churnguard/core/offers.py tests/core/test_offers.py
git commit -q -m "feat(core): retention offer rules with a protected-field guard
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task E7: stage 8 `lists.py` and `report.py`

**Files:**
- Create: `src/churnguard/stages/stage8_reporting/__init__.py` (empty), `lists.py`, `report.py`, `tests/stage8_reporting/test_lists_report.py`

- [ ] **Step 1: Write the failing test `tests/stage8_reporting/test_lists_report.py`**

```python
import pandas as pd

from churnguard.core.offers import OfferBook
from churnguard.stages.stage8_reporting.lists import TOP20_COLUMNS, campaign_sizes, with_offers
from churnguard.stages.stage8_reporting.report import render_run_report

BOOK = OfferBook.load()


def _risk():
    return pd.DataFrame({
        "rank": [1, 2, 3], "customer_id": ["A", "B", "C"], "churn_probability": [0.9, 0.5, 0.2],
        "risk_tier": ["HIGH", "HIGH", "MEDIUM"],
        "shap_top_reasons": [[{"feature": "complain", "label": "Filed a complaint", "value": 1, "shap": 0.4}],
                             [{"feature": "day_since_last_order", "label": "Days since last order: 9", "value": 9,
                               "shap": 0.2}], []]})


def test_with_offers_adds_reasons_rule_and_expected_loss():
    out = with_offers(_risk(), BOOK, loss_eur=150.0)
    assert list(out[TOP20_COLUMNS].columns) == list(TOP20_COLUMNS)
    assert out["rule_id"].tolist() == ["R01", "R03", "R99"]
    assert out["reason_1"].tolist() == ["Filed a complaint", "Days since last order: 9", ""]
    assert out["expected_loss_eur"].tolist() == [135.0, 75.0, 30.0]


def test_campaign_sizes():
    sizes = campaign_sizes(with_offers(_risk(), BOOK, loss_eur=150.0))
    assert sizes.to_dict("records") == [
        {"rule_id": "R01", "action": "Service recovery call within 48 h, before any discount", "customers": 1,
         "total_offer_cost_eur": 0.0},
        {"rule_id": "R03", "action": "Win-back email with a 10 % voucher", "customers": 1, "total_offer_cost_eur": 15.0},
        {"rule_id": "R99", "action": "Nurture email sequence", "customers": 1, "total_offer_cost_eur": 2.0}]


def test_run_report_renders_each_stage_block_and_the_waiting_note():
    manifests = {"stage6-batch_scoring": {"stage": "stage6-batch_scoring", "status": "completed", "level": "ok",
                                          "duration_ms": 1200, "inputs": [], "outputs": [], "metrics": {"scored": 262},
                                          "warnings": [], "steps": [], "next": []}}
    text = render_run_report("20270119-101500_scoring_51aa0f3c", manifests, alerts=[],
                             waiting_note="waiting for labels: first results after 2027-02-18", cohorts=None)
    assert text.startswith("# Run 20270119-101500_scoring_51aa0f3c")
    assert "## stage6-batch_scoring" in text and "waiting for labels: first results after 2027-02-18" in text
    assert "Alerts: none" in text
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/stage8_reporting/test_lists_report.py -v`
Expected: FAIL, `ModuleNotFoundError`.

- [ ] **Step 3: Write `src/churnguard/stages/stage8_reporting/lists.py`**

```python
"""Who to call, why, and with which offer (STAGE_PIPELINE_PLAN.md 5.8). Reads the views; never writes tables."""
from __future__ import annotations

import pandas as pd

from churnguard.core.offers import OfferBook

TOP20_COLUMNS = ("rank", "customer_id", "probability", "tier", "reason_1", "reason_2", "reason_3", "rule_id",
                 "action", "channel", "owner", "expected_loss_eur")
RISK_COLUMNS = "customer_id, churn_probability, risk_tier::text AS risk_tier, shap_top_reasons, as_of_date"


def _frame(conn, sql: str, params: tuple = ()) -> pd.DataFrame:
    cur = conn.execute(sql, params)
    return pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])


def top20(conn) -> pd.DataFrame:
    return _frame(conn, f"SELECT rank, {RISK_COLUMNS} FROM v_top_at_risk ORDER BY rank")


def call_list(conn) -> pd.DataFrame:
    frame = _frame(conn, f"SELECT {RISK_COLUMNS} FROM v_customer_latest_risk WHERE risk_tier IN ('HIGH', 'MEDIUM') "
                         "ORDER BY churn_probability DESC, customer_id")
    frame.insert(0, "rank", range(1, len(frame) + 1))
    return frame


def onboarding(conn) -> pd.DataFrame:
    return _frame(conn, "SELECT customer_id, tenure_months, features_as_of FROM v_customer_latest_risk "
                        "WHERE risk_tier = 'ONBOARDING' ORDER BY customer_id")


def with_offers(frame: pd.DataFrame, book: OfferBook, loss_eur: float) -> pd.DataFrame:
    out = frame.rename(columns={"churn_probability": "probability", "risk_tier": "tier"}).copy()
    for i in range(3):
        out[f"reason_{i + 1}"] = [r[i]["label"] if len(r) > i else "" for r in out["shap_top_reasons"]]
    offers = [book.match(t, r) for t, r in zip(out["tier"], out["shap_top_reasons"], strict=True)]
    for col in ("rule_id", "action", "channel", "owner", "cost_eur"):
        out[col] = [getattr(o, col) if o else None for o in offers]
    out["expected_loss_eur"] = (out["probability"] * loss_eur).round(2)
    return out


def campaign_sizes(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = frame.groupby(["rule_id", "action"], as_index=False).agg(customers=("customer_id", "size"),
                                                                       total_offer_cost_eur=("cost_eur", "sum"))
    grouped["customers"] = grouped["customers"].astype(int)
    grouped["total_offer_cost_eur"] = grouped["total_offer_cost_eur"].astype(float)
    return grouped.sort_values("rule_id").reset_index(drop=True)


def onboarding_list(frame: pd.DataFrame, book: OfferBook) -> pd.DataFrame:
    offer = book.match("ONBOARDING", [])
    out = frame.copy()
    out["rule_id"], out["action"], out["owner"] = offer.rule_id, offer.action, offer.owner
    return out
```

- [ ] **Step 4: Write `src/churnguard/stages/stage8_reporting/report.py`**

```python
"""run_report.md: the blocks of stages 6 to 8 rendered from their manifests (core/render.py), the alerts, and the
labels note. The same text the terminal prints, so the report never disagrees with the run."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from churnguard.core.render import summary_lines

FENCE = "`" * 3          # a markdown code fence around each stage block


def render_run_report(run_id: str, manifests: Mapping[str, Mapping], *, alerts: Sequence[Mapping],
                      waiting_note: str | None, cohorts: pd.DataFrame | None) -> str:
    lines = [f"# Run {run_id}", ""]
    for name, manifest in manifests.items():
        lines += [f"## {name}", "", FENCE, *summary_lines(manifest), FENCE, ""]
    lines.append("Alerts: none" if not alerts else "Alerts:")
    lines += [f"- {a['message']}" for a in alerts]
    lines.append("")
    if cohorts is not None and len(cohorts):
        lines += ["## Cohort performance", "", cohorts.to_markdown(index=False), ""]
    if waiting_note:
        lines += [waiting_note, ""]
    return "\n".join(lines)
```

`DataFrame.to_markdown` needs `tabulate`; if it is not installed, run `uv add "tabulate==0.9.0"` in this step and commit `pyproject.toml uv.lock` too.

- [ ] **Step 5: Run**

Run: `uv run pytest tests/stage8_reporting/test_lists_report.py -v`
Expected: `3 passed`.

- [ ] **Step 6: Commit**

```bash
git add src/churnguard/stages/stage8_reporting tests/stage8_reporting/test_lists_report.py pyproject.toml uv.lock
git commit -q -m "feat(stage8): call lists with offers, campaign sizes and the run report
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task E8: stage 8 `stage.py`

**Files:**
- Create: `src/churnguard/stages/stage8_reporting/stage.py`, `tests/stage8_reporting/test_stage8.py`

- [ ] **Step 1: Write the failing test `tests/stage8_reporting/test_stage8.py`**

```python
import io

import pandas as pd
import pytest
from ops_helpers import landed_customers_file, landed_outcomes_file

from churnguard.core.manifest import read_manifest
from churnguard.core.paths import Paths
from churnguard.core.runner import RunOptions, run_scoring

pytestmark = [pytest.mark.db, pytest.mark.data]
STAGE = "stage8-reporting"


@pytest.fixture(scope="module")
def full_runs(promoted_model, settings):
    paths = Paths(work=promoted_model.work)
    out = io.StringIO()
    scoring = run_scoring(landed_customers_file(settings, paths, as_of="2027-06-01", prefix="E8", bad_rows=0),
                          RunOptions(database="test"), settings=settings, paths=paths, out=out)
    labels = run_scoring(landed_outcomes_file(settings, paths, prefix="E8", scored_as_of="2027-06-01",
                                              observed_through="2027-07-01"),
                         RunOptions(database="test"), settings=settings, paths=paths, out=out)
    return scoring, labels, out.getvalue()


def test_a_scoring_run_completes_with_stage8_files(full_runs):
    scoring, _, text = full_runs
    assert scoring.status == "completed" and list(scoring.levels)[-1] == STAGE
    folder = scoring.run_dir / STAGE
    top = pd.read_csv(folder / "top20_at_risk.csv")
    assert list(top.columns) == ["rank", "customer_id", "probability", "tier", "reason_1", "reason_2", "reason_3",
                                 "rule_id", "action", "channel", "owner", "expected_loss_eur"]
    assert len(top) <= 20 and set(top["tier"]) <= {"HIGH", "MEDIUM"} and top["rule_id"].notna().all()
    for name in ("call_list.csv", "campaign_sizes.csv", "onboarding_list.csv", "run_report.md"):
        assert (folder / name).exists(), name
    report = (folder / "run_report.md").read_text()
    assert "## stage6-batch_scoring" in report and "## stage7-monitoring" in report
    m = read_manifest(folder / "manifest.json")
    assert m["metrics"]["exit_code"] in (0, 2) and "finished" in text


def test_a_labels_run_writes_only_the_report(full_runs):
    labels = full_runs[1]
    assert labels.status == "completed"
    files = sorted(p.name for p in (labels.run_dir / STAGE).iterdir())
    assert files == ["manifest.json", "run_report.md"]
    assert "## Cohort performance" in (labels.run_dir / STAGE / "run_report.md").read_text()


def test_offers_are_never_stored(full_runs, settings, test_db):
    from churnguard.core.db import connect
    with connect(settings, "read", test_db) as conn:
        cols = {r[0] for r in conn.execute("SELECT column_name FROM information_schema.columns "
                                           "WHERE table_schema = 'public'")}
    assert not {"rule_id", "offer", "action"} & cols
```

The `"finished"` assertion matches `footer_done`'s text; if P1's footer uses another word, assert that word.

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/stage8_reporting/test_stage8.py -v`
Expected: FAIL, runs end FAILED with `stage8-reporting is not built yet`.

- [ ] **Step 3: Write `src/churnguard/stages/stage8_reporting/stage.py`**

Skeleton:
```python
"""stage8-reporting (STAGE_PIPELINE_PLAN.md 5.8). Scoring runs: top20, offers, call_list, campaign_sizes,
onboarding_list, run_report, finish. Labels runs: run_report, finish. The runner closes batch_runs."""
from __future__ import annotations

import json
from datetime import date, timedelta

from churnguard.core.hashing import sha256_file
from churnguard.core.manifest import db_entry
from churnguard.core.offers import OfferBook
from churnguard.core.runner import StageContext
from churnguard.stages.stage8_reporting import lists
from churnguard.stages.stage8_reporting.lists import TOP20_COLUMNS
from churnguard.stages.stage8_reporting.report import render_run_report

STAGE = "stage8-reporting"
EXPORT = {"call_list.csv": None, "campaign_sizes.csv": None, "onboarding_list.csv": None}


def run(ctx: StageContext) -> None:
    ctx.folder.mkdir(parents=True, exist_ok=True)
    conn = ctx.connect(role="read")
    try:
        ...   # the steps below
    finally:
        conn.close()
```

| Step (kind) | Does | `s.detail` |
|---|---|---|
| `top20` (scoring) | `alerts = json.loads(ctx.input_file("stage7-monitoring", "alerts.json").read_text())`; `ctx.input_file("stage7-monitoring", "prediction_drift.json")`; `book = OfferBook.load(ctx.paths.offers_config)`; `ctx.record_input({"kind": "file", "path": "config/offers.yaml", "sha256": sha256_file(ctx.paths.offers_config)})`; `top = lists.with_offers(lists.top20(conn), book, ctx.section["expected_loss_eur"])`; record `db_entry("v_top_at_risk", rows=len(top))`; write `top20_at_risk.csv` with `TOP20_COLUMNS` | `20 customers: 14 HIGH, 6 MEDIUM` |
| `offers` (scoring) | `book.rules` checked (load already refused protected fields); `ctx.check("no rule reads gender or marital_status", "pass")`; count rules used in `top` | `8 rules loaded; R01 3, R98 9, R99 8` |
| `call_list` (scoring) | `calls = lists.with_offers(lists.call_list(conn), book, loss)`; record `db_entry("v_customer_latest_risk", where="risk_tier IN (HIGH, MEDIUM)", rows=len(calls))`; write `call_list.csv`; total expected loss | `51 customers to call; expected loss 3,410 EUR (assumption: probability x 150 EUR)` |
| `campaign_sizes` (scoring) | `lists.campaign_sizes(calls)` to `campaign_sizes.csv` (file kept, no dashboard panel: conflict 1) | `5 actions; total offer cost 312 EUR` |
| `onboarding_list` (scoring) | `lists.onboarding_list(lists.onboarding(conn), book)` to `onboarding_list.csv` | `50 ONBOARDING customers: R02 welcome call` |
| `run_report` (both) | labels runs read `alerts = json.loads(ctx.input_file("stage7-monitoring", "alerts.json").read_text())` here (scoring runs read it in `top20`); manifests of the stages before this one in this run via `ctx.stage_manifest(name)`; cohorts from `v_cohort_performance` (record `db_entry("v_cohort_performance", rows=n)`) and `v_churn_trend` (record, rows=n); labels runs also `ctx.input_file("stage7-monitoring", "cohort_performance.csv")`; `waiting_note = f"waiting for labels: first results after {as_of + 30 days}"` when the view has no row for this run's cohort (scoring runs only); write `run_report.md` | `run_report.md: 2 stage blocks, 3 alerts` |
| `finish` (both) | `exit_code = 2 if alerts else 0`; `ctx.metrics(exit_code=exit_code, ...)` | `exit code 2: alerts raised (the runner closes the run)` |

Metrics (scoring): `top20`, `high`, `medium`, `share_high`, `call_list`, `expected_loss_eur`, `actions`, `total_offer_cost_eur`, `onboarding`, `alerts`, `exit_code`; (labels): `cohorts_graded`, `alerts`, `exit_code`. Outputs: every file above, role `report` for `run_report.md` (primary), `export` for the CSVs. No `set_next` (last stage). `ctx.decision("offers", "chosen at display time; never stored", "STAGE_PIPELINE_PLAN.md 5.8", "the CSVs are labelled snapshots")`.

- [ ] **Step 4: Run stage 8 and every earlier stage test**

Run: `uv run pytest tests/stage6_batch_scoring tests/stage7_monitoring tests/stage8_reporting tests/watch -v`
Expected: all pass. The D9 kill test now also leaves its retried run COMPLETED.

- [ ] **Step 5: Commit**

```bash
git add src/churnguard/stages/stage8_reporting/stage.py tests/stage8_reporting/test_stage8.py
git commit -q -m "feat(stage8): reporting stage, scoring runs end completed
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task E9: simulator `population.py` and `scenarios.py`

**Files:**
- Create: `src/churnguard/simulator/__init__.py` (empty), `population.py`, `scenarios.py`, `tests/simulator/test_population.py`

- [ ] **Step 1: Write the failing test `tests/simulator/test_population.py`**

```python
import numpy as np
import pandas as pd
from fakes import CUSTOMER_ROW

from churnguard.core.config import load_pipeline_config
from churnguard.core.contract.customers import INPUT_COLUMNS
from churnguard.simulator.population import age, draw_churn, joiners, start_population
from churnguard.simulator.scenarios import apply_drop_scenario, hazard

SIM = load_pipeline_config().section("simulator")


def _test_rows(n=10):
    rows = pd.DataFrame([{"customer_id": 50000 + i, **CUSTOMER_ROW, "churn": i % 2} for i in range(n)])
    rows.loc[0, "tenure_months"] = np.nan
    rows.loc[1, "tenure_months"] = 0.0
    rows.loc[2::4, ["city_tier", "tenure_months"]] = [3, 12.0]      # some silent_decay targets
    return rows


def test_start_population_copies_and_fills():
    pop = start_population(_test_rows(), {"tenure_months": 8.0, "order_count": 1.0}, copies=3, tag="t1",
                           rng=np.random.default_rng(1), fill="median")
    assert len(pop) == 30 and pop["customer_id"].is_unique
    assert pop["customer_id"].iloc[0] == "t1-0-50000" and pop["customer_id"].iloc[10] == "t1-1-50000"
    assert pop["tenure_months"].iloc[0] == 8.0 and pop[["tenure_months", "order_count"]].notna().all().all()
    assert set(pop.columns) >= {"source_id", "source_churn", "active", *INPUT_COLUMNS}


def test_age_keeps_values_valid():
    pop = start_population(_test_rows(), {"tenure_months": 8.0, "order_count": 1.0}, copies=1, tag="t",
                           rng=np.random.default_rng(1), fill="median")
    older = age(pop, np.random.default_rng(2), SIM["aging"])
    assert (older["tenure_months"] == pop["tenure_months"] + 1).all()
    assert (older["day_since_last_order"].dropna() >= 0).all() and (older["cashback_amount"] >= 0).all()
    assert (older["hour_spend_on_app"].dropna().between(0, 24)).all()


def test_churn_follows_the_hazard():
    pop = start_population(_test_rows(), {"tenure_months": 8.0, "order_count": 1.0}, copies=1, tag="t",
                           rng=np.random.default_rng(1), fill="median")
    h = hazard("steady", pop, SIM)
    churned = draw_churn(pop, h, np.random.default_rng(3))
    scoreable = (pop["tenure_months"] >= 1) & (pop["order_count"] >= 1)
    assert churned[scoreable & (pop["source_churn"] == 1)].all()
    assert not churned[pop["source_churn"] == 0].any()
    assert not churned[~scoreable].any()


def test_joiners_are_onboarding_with_new_ids():
    pop = start_population(_test_rows(), {"tenure_months": 8.0, "order_count": 1.0}, copies=1, tag="t",
                           rng=np.random.default_rng(1), fill="median")
    new = joiners(pop, 4, tag="t", month=2, rng=np.random.default_rng(4))
    assert new["customer_id"].tolist() == ["t-J2-0", "t-J2-1", "t-J2-2", "t-J2-3"]
    assert (new["tenure_months"] == 0).all() and new["active"].all()


def test_scenarios():
    pop = start_population(_test_rows(100), {"tenure_months": 8.0, "order_count": 1.0}, copies=1, tag="t",
                           rng=np.random.default_rng(1), fill="median")
    drifted = apply_drop_scenario("data_drift", pop, np.random.default_rng(5), SIM)
    assert (drifted["preferred_payment_mode"] == "BNPL").sum() == 3
    assert (drifted["preferred_payment_mode"] == "COD").sum() >= 30
    assert drifted["tenure_months"].mean() < pop["tenure_months"].mean()
    assert apply_drop_scenario("steady", pop, np.random.default_rng(5), SIM).equals(pop)
    decay = hazard("silent_decay", pop, SIM)
    target = (pop["tenure_months"] >= 10) & (pop["complain"] == 0) & (pop["city_tier"] == 3) & (pop["source_churn"] == 0)
    assert target.any() and (decay[target] == SIM["scenarios"]["silent_decay"]["hazard"]).all()
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/simulator/test_population.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'churnguard.simulator'`.

- [ ] **Step 3: Write `src/churnguard/simulator/population.py`**

```python
"""The simulated population (RESTRUCTURE_PLAN.md 6.7, decision: the 312 test customers drawn 3 times under new
ids). It reads only the test split (and the train medians for the fill), never the scoring tables."""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from churnguard.core.contract.customers import INPUT_COLUMNS, RANGES

GATE_FILL = ("tenure_months", "order_count")


def start_population(test_rows: pd.DataFrame, medians: Mapping[str, float], *, copies: int, tag: str,
                     rng: np.random.Generator, fill: str) -> pd.DataFrame:
    """copies x test rows, ids '<tag>-<copy>-<source id>'. Null gate fields (tenure_months, order_count) are filled
    with the train median (fill: median) or a draw from the non-null test values (fill: sample)."""
    frames = []
    for k in range(copies):
        f = test_rows.copy()
        f.insert(0, "source_id", f["customer_id"].astype(int))
        f["customer_id"] = [f"{tag}-{k}-{int(s)}" for s in f["source_id"]]
        frames.append(f)
    pop = pd.concat(frames, ignore_index=True).rename(columns={"churn": "source_churn"})
    for col in GATE_FILL:
        missing = pop[col].isna()
        if fill == "median":
            pop.loc[missing, col] = medians[col]
        else:
            pool = test_rows[col].dropna().to_numpy()
            pop.loc[missing, col] = rng.choice(pool, int(missing.sum()))
    pop["active"] = True
    pop["joined_month"] = 0
    return pop[["customer_id", "source_id", "source_churn", *INPUT_COLUMNS, "active", "joined_month"]]


def _step(series: pd.Series, low: float, high: float, rng: np.random.Generator, col: str, integer: bool) -> pd.Series:
    lo, hi = RANGES.get(col, (0, np.inf))
    moved = series + rng.uniform(low, high, len(series))
    if integer:
        moved = moved.round()
    return moved.clip(lo, hi).where(series.notna())


def age(pop: pd.DataFrame, rng: np.random.Generator, aging: Mapping) -> pd.DataFrame:
    """One month: tenure +1 for everyone; small random steps inside the contract ranges; rare complaint flips."""
    out = pop.copy()
    out["tenure_months"] = out["tenure_months"] + 1
    for col, integer in (("day_since_last_order", True), ("order_count", True), ("coupon_used", True),
                         ("cashback_amount", False), ("hour_spend_on_app", False)):
        low, high = aging[col]
        out[col] = _step(out[col], low, high, rng, col, integer)
    flip = rng.random(len(out)) < aging["complain_flip"]
    out.loc[flip, "complain"] = 1 - out.loc[flip, "complain"]
    return out


def draw_churn(pop: pd.DataFrame, hazard: np.ndarray, rng: np.random.Generator) -> pd.Series:
    """True when the customer churns in the window that starts at this drop."""
    return pd.Series(rng.random(len(pop)) < hazard, index=pop.index)


def joiners(pool: pd.DataFrame, n: int, *, tag: str, month: int, rng: np.random.Generator) -> pd.DataFrame:
    """n new customers sampled from the pool's profiles (with their source label), tenure 0: ONBOARDING for one
    drop, scoreable the next."""
    picks = pool.iloc[rng.integers(0, len(pool), n)].copy().reset_index(drop=True)
    picks["customer_id"] = [f"{tag}-J{month}-{i}" for i in range(n)]
    picks["tenure_months"] = 0.0
    picks["active"] = True
    picks["joined_month"] = month
    return picks
```

- [ ] **Step 4: Write `src/churnguard/simulator/scenarios.py`**

```python
"""Scenarios (RESTRUCTURE_PLAN.md 6.7; resend and overlap are cut). data_drift and broken_file change only the
drop file; silent_decay changes only the hazard of the window that starts at the drop."""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

SCENARIOS = ("steady", "data_drift", "silent_decay", "broken_file")


def hazard(name: str, pop: pd.DataFrame, sim: Mapping) -> np.ndarray:
    h = sim["hazard"]
    scoreable = (pop["tenure_months"] >= 1) & (pop["order_count"] >= 1)
    base = np.where(pop["source_churn"] == 1, h["churner"], h["stayer"])
    out = np.where(scoreable, base, h["onboarding"]).astype(float)
    if name == "silent_decay":
        s = sim["scenarios"]["silent_decay"]
        target = (scoreable & (pop["tenure_months"] >= s["min_tenure"]) & (pop["complain"] == 0)
                  & (pop["city_tier"] == s["city_tier"]) & (pop["source_churn"] == 0))
        out = np.where(target, s["hazard"], out)
    return out


def apply_drop_scenario(name: str, drop: pd.DataFrame, rng: np.random.Generator, sim: Mapping) -> pd.DataFrame:
    if name != "data_drift":
        return drop
    s = sim["scenarios"]["data_drift"]
    out = drop.copy()
    n = len(out)
    halve = rng.random(n) < s["tenure_halved_share"]
    out.loc[halve, "tenure_months"] = np.floor(out.loc[halve, "tenure_months"] / 2)
    order = rng.permutation(n)
    n_bnpl, n_cod = round(n * s["bnpl_share"]), round(n * s["cod_share"])
    out.iloc[order[:n_bnpl], out.columns.get_loc("preferred_payment_mode")] = "BNPL"
    out.iloc[order[n_bnpl:n_bnpl + n_cod], out.columns.get_loc("preferred_payment_mode")] = "COD"
    out["day_since_last_order"] = out["day_since_last_order"] + s["extra_days_since_last_order"]
    return out


def rename_for(name: str, sim: Mapping) -> dict[str, str]:
    """Raw column renames for the drop file (broken_file: OrderCount -> Order_Count)."""
    return dict(sim["scenarios"]["broken_file"]["rename"]) if name == "broken_file" else {}
```

- [ ] **Step 5: Run**

Run: `uv run pytest tests/simulator/test_population.py -v`
Expected: `5 passed`.

- [ ] **Step 6: Commit**

```bash
git add src/churnguard/simulator tests/simulator/test_population.py
git commit -q -m "feat(simulator): aging population, hazard-based churn, joiners and scenarios
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task E10: simulator `drops.py` (state, files), `simulate` command, `run_project` wiring

**Files:**
- Create: `src/churnguard/simulator/drops.py`, `tests/simulator/test_drops.py`
- Modify: `src/churnguard/cli.py`

- [ ] **Step 1: Write the failing test `tests/simulator/test_drops.py`**

```python
import json

import pandas as pd
import pytest

from churnguard.core.config import load_pipeline_config
from churnguard.core.paths import Paths
from churnguard.simulator.drops import reset, simulate_next_month

pytestmark = [pytest.mark.db, pytest.mark.data]


def test_first_drop_then_a_month_with_outcomes(settings, test_db, training_run_factory, tmp_path):
    training_run_factory(5)                         # cached; stage 1 loaded training_rows
    paths = Paths(work=tmp_path)
    first = simulate_next_month("steady", settings=settings, paths=paths, database="test")
    assert [p.name for p in first] == ["customers_2027-01-19.csv"]
    drop = pd.read_csv(first[0], dtype={"CustomerID": str})
    state = json.loads((paths.sim_dir / "state.json").read_text())
    tag = state["tag"]
    bad = drop["CustomerID"].str.contains("-BAD")
    sim = load_pipeline_config().section("simulator")
    assert (~bad).sum() == 936 and bad.sum() == max(1, int(936 * sim["bad_row_share"]))
    assert drop.loc[~bad, "CustomerID"].str.startswith(f"{tag}-").all()
    second = simulate_next_month("steady", settings=settings, paths=paths, database="test")
    assert [p.name for p in second] == ["outcomes_2027-02-18.csv", "customers_2027-02-18.csv"]
    outcomes = pd.read_csv(second[0], dtype=str, keep_default_na=False)
    assert list(outcomes.columns) == ["customer_id", "churn_date", "observed_through"]
    assert (outcomes["observed_through"] == "2027-02-18").all() and len(outcomes) == 936
    churned = set(outcomes.loc[outcomes["churn_date"] != "", "customer_id"])
    nxt = pd.read_csv(second[1], dtype={"CustomerID": str})
    assert not churned & set(nxt["CustomerID"])
    assert nxt["CustomerID"].str.contains(f"{tag}-J1-").sum() == len(churned)
    assert not list(paths.incoming_dir.glob("*.tmp"))
    reset(paths)
    assert not paths.sim_dir.exists()


def test_broken_file_renames_the_column(settings, test_db, training_run_factory, tmp_path):
    training_run_factory(5)
    paths = Paths(work=tmp_path)
    [path] = simulate_next_month("broken_file", settings=settings, paths=paths, database="test")
    header = path.read_text().splitlines()[0].split(",")
    assert "Order_Count" in header and "OrderCount" not in header
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/simulator/test_drops.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'churnguard.simulator.drops'`.

- [ ] **Step 3: Write `src/churnguard/simulator/drops.py`**

```python
"""Monthly drops. State in data/sim/ (state.json + population.parquet), files to landing/incoming/ written as
.tmp then renamed (the watcher skips .tmp). Month 0 writes customers_<start>.csv. Month k >= 1 first draws the
outcomes of the window that began at drop k-1 (outcomes_<as_of_k>.csv, using the scenario recorded at drop k-1),
removes leavers, ages the survivors, adds joiners, then writes customers_<as_of_k>.csv with planted bad rows."""
from __future__ import annotations

import json
import os
import secrets
import shutil
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from churnguard.core.config import Settings, load_model_config, load_pipeline_config, load_settings
from churnguard.core.paths import Paths
from churnguard.simulator.population import age, draw_churn, joiners, start_population
from churnguard.simulator.scenarios import apply_drop_scenario, hazard, rename_for

STATE_FORMAT = "churnguard.sim_state/1"
BAD_KINDS = (("city_tier", 4), ("tenure_months", -1.0), ("gender", "Unknown"))


def _write_atomic(frame: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)
    return path


def _raw(frame: pd.DataFrame, mapping: dict, renames: dict) -> pd.DataFrame:
    out = pd.DataFrame({mapping["id"]: frame["customer_id"].tolist()})
    for raw_name, canonical in mapping["columns"].items():
        out[raw_name] = frame[canonical].tolist()
    return out.rename(columns=renames)


def _bad_rows(active: pd.DataFrame, share: float, tag: str, month: int, rng: np.random.Generator) -> pd.DataFrame:
    n = max(1, int(len(active) * share))
    bad = active.iloc[rng.integers(0, len(active), n)].copy().reset_index(drop=True)
    for j in range(n):
        col, value = BAD_KINDS[j % len(BAD_KINDS)]
        bad.loc[j, col] = value
    bad["customer_id"] = [f"{tag}-BAD{month}-{j}" for j in range(n)]
    return bad


def _test_split(settings: Settings, database: str) -> tuple[pd.DataFrame, dict]:
    from churnguard.core.db import connect
    from churnguard.core.training_rows import dataset_in_use, load_frame
    with connect(settings, "app", settings.database(database)) as conn:
        frame = load_frame(conn, dataset_in_use(conn))
    train = frame[frame["split"] == "train"]
    medians = {c: float(train[c].median()) for c in ("tenure_months", "order_count")}
    return frame[frame["split"] == "test"].drop(columns=["split"]).reset_index(drop=True), medians


def reset(paths: Paths) -> None:
    shutil.rmtree(paths.sim_dir, ignore_errors=True)


def simulate_next_month(scenario: str, *, settings: Settings | None, paths: Paths, database: str = "main") -> list[Path]:
    sim = load_pipeline_config(paths.pipeline_config).section("simulator")
    mapping = load_model_config(paths.model_config).mapping
    state_path, pop_path = paths.sim_dir / "state.json", paths.sim_dir / "population.parquet"
    written: list[Path] = []
    if not state_path.exists():
        settings = settings or load_settings()
        test_rows, medians = _test_split(settings, database)
        tag = secrets.token_hex(2)                     # new ids per reset, so a reset never collides with old rows
        rng = np.random.default_rng(sim["seed"])
        pop = start_population(test_rows, medians, copies=sim["copies"], tag=tag, rng=rng, fill=sim["fill"])
        state = {"format": STATE_FORMAT, "tag": tag, "seed": sim["seed"], "month": 0,
                 "as_of": sim["start_date"], "scenarios": [scenario], "medians": medians}
        paths.sim_dir.mkdir(parents=True, exist_ok=True)
        test_rows.to_parquet(paths.sim_dir / "pool.parquet")          # joiner profiles, with the label column churn
    else:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        pop = pd.read_parquet(pop_path)
        rng = np.random.default_rng([state["seed"], state["month"] + 1])
        prev_as_of = date.fromisoformat(state["as_of"])
        as_of = prev_as_of + timedelta(days=sim["cadence_days"])
        active = pop[pop["active"]]
        churned = draw_churn(active, hazard(state["scenarios"][-1], active, sim), rng)
        churn_day = [prev_as_of + timedelta(days=int(d)) for d in rng.integers(0, sim["cadence_days"], len(active))]
        outcomes = pd.DataFrame({"customer_id": active["customer_id"],
                                 "churn_date": [d.isoformat() if c else "" for d, c in zip(churn_day, churned, strict=True)],
                                 "observed_through": as_of.isoformat()})
        written.append(_write_atomic(outcomes, paths.incoming_dir / f"outcomes_{as_of.isoformat()}.csv"))
        pop.loc[churned[churned].index, "active"] = False
        month = state["month"] + 1
        survivors = age(pop[pop["active"]], rng, sim["aging"])
        pool = pd.read_parquet(paths.sim_dir / "pool.parquet").rename(columns={"churn": "source_churn"})
        pool.insert(1, "source_id", pool["customer_id"].astype(int))
        pool["order_count"] = pool["order_count"].fillna(state["medians"]["order_count"])
        new = joiners(pool, round(sim["joiners_per_leaver"] * int(churned.sum())), tag=state["tag"], month=month, rng=rng)
        pop = pd.concat([pop[~pop["active"]], survivors, new[pop.columns]], ignore_index=True)
        state.update(month=month, as_of=as_of.isoformat(), scenarios=[*state["scenarios"], scenario])
    active = pop[pop["active"]].reset_index(drop=True)
    drop = apply_drop_scenario(scenario, active, rng, sim)
    drop = pd.concat([drop, _bad_rows(active, sim["bad_row_share"], state["tag"], state["month"], rng)],
                     ignore_index=True)
    written.append(_write_atomic(_raw(drop, mapping, rename_for(scenario, sim)),
                                 paths.incoming_dir / f"customers_{state['as_of']}.csv"))
    pop.to_parquet(pop_path.with_name("population.parquet.tmp"))
    os.replace(pop_path.with_name("population.parquet.tmp"), pop_path)
    state_path.with_name("state.json.tmp").write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(state_path.with_name("state.json.tmp"), state_path)
    return written
```

- [ ] **Step 4: Add `simulate` to `src/churnguard/cli.py`**

```python
    sim = sub.add_parser("simulate", help="write the next simulated month to landing/incoming/")
    sim.add_argument("--scenario", choices=["steady", "data_drift", "silent_decay", "broken_file"], default="steady")
    sim.add_argument("--reset", action="store_true", help="delete data/sim/ first (new ids)")
    sim.add_argument("--database", choices=["main", "test"], default="main")
```
```python
def _cmd_simulate(args: argparse.Namespace, out: TextIO, paths: Paths) -> int:
    from churnguard.core.config import load_settings
    from churnguard.simulator.drops import reset, simulate_next_month
    if args.reset:
        reset(paths)
    for path in simulate_next_month(args.scenario, settings=load_settings(), paths=paths, database=args.database):
        print(f"wrote {paths.rel(path)}", file=out)
    return 0
```
Branch: `if args.command == "simulate": return _cmd_simulate(args, out, paths)`. The `run` subcommand gets `--scenario` (same choices, default steady) and `--promote-when-none`; `_cmd_train` for `run` passes them: `run_project(replace(options, scenario=args.scenario), promote_when_none=args.promote_when_none, paths=paths, out=out)`.

- [ ] **Step 5: Run**

Run: `uv run pytest tests/simulator tests/core/test_cli.py tests/core/test_runner_kinds.py -v`
Expected: all pass (`2` drops tests included).

- [ ] **Step 6: Commit**

```bash
git add src/churnguard/simulator/drops.py src/churnguard/cli.py tests/simulator/test_drops.py
git commit -q -m "feat(simulator): monthly drops with outcomes, joiners and bad rows; simulate command
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task E11: Scenario acceptance and hazard tuning (P4)

**Files:**
- Create: `tests/scenarios/test_scenarios.py`
- Modify: `config/pipeline.yaml` (measured values in comments; knobs only if a target misses), `Makefile` (`test-scenarios`)

- [ ] **Step 1: Write the scenario tests `tests/scenarios/test_scenarios.py`**

```python
"""P4 acceptance (RESTRUCTURE_PLAN.md 10.1, STAGE_PIPELINE_PLAN.md 5.7 MEASURES). Each scenario starts from a
fresh simulator state on the promoted v2.0.0 in the test DB. Measured values are printed (-s) and copied into
config/pipeline.yaml comments by hand once, then the README block reads them from runs (Task F10)."""
import io

import pytest

from churnguard.core.db import connect
from churnguard.core.paths import Paths
from churnguard.core.runner import RunOptions, run_next_month
from churnguard.simulator.drops import reset

pytestmark = [pytest.mark.scenario, pytest.mark.db, pytest.mark.data]


def _month(promoted_model, settings, scenario):
    paths = Paths(work=promoted_model.work)
    return run_next_month(RunOptions(database="test", scenario=scenario, mlflow=False), settings=settings,
                          paths=paths, out=io.StringIO())


def _monitor(settings, test_db, run_id):
    with connect(settings, "read", test_db) as conn:
        return {(m, s, k): (v, st, ref) for m, s, k, v, st, ref in conn.execute(
            "SELECT monitor::text, subject, metric, value, status::text, reference_value FROM monitor_results "
            "WHERE batch_run_id = %s", (run_id,))}


@pytest.fixture
def fresh(promoted_model):
    reset(Paths(work=promoted_model.work))
    yield
    reset(Paths(work=promoted_model.work))


def test_steady(fresh, promoted_model, settings, test_db):
    first = _month(promoted_model, settings, "steady")
    rows = _monitor(settings, test_db, first.scoring.batch_run_id)
    print({k: v for k, v in rows.items() if k[0] in ("data_drift", "prediction_drift")})
    assert first.exit_code == 0, [k for k, v in rows.items() if v[1] in ("warning", "critical")]
    second = _month(promoted_model, settings, "steady")
    perf = _monitor(settings, test_db, second.labels.batch_run_id)
    print({k: v for k, v in perf.items() if k[0] == "performance"})
    assert {v[1] for k, v in perf.items() if k[0] == "performance" and k[2] in ("recall", "precision")} == {"none"}
    assert second.exit_code == 0


def test_data_drift(fresh, promoted_model, settings, test_db):
    month = _month(promoted_model, settings, "data_drift")
    rows = _monitor(settings, test_db, month.scoring.batch_run_id)
    print({k: v for k, v in rows.items() if v[1] != "none"})
    assert rows[("data_drift", "tenure_months", "psi")][1] == "critical"
    assert rows[("schema_drift", "preferred_payment_mode", "unseen_share")][1] == "warning"
    flagged, _, reference = rows[("prediction_drift", "score", "flagged_share")]
    assert flagged > reference                                          # flagged share up
    assert month.exit_code == 2


def test_silent_decay(fresh, promoted_model, settings, test_db):
    change = _month(promoted_model, settings, "silent_decay")
    assert change.exit_code == 0                                       # month of change: all green
    later = _month(promoted_model, settings, "steady")
    perf = _monitor(settings, test_db, later.labels.batch_run_id)
    psi = _monitor(settings, test_db, later.scoring.batch_run_id)
    print({k: v for k, v in perf.items() if k[0] == "performance"})
    assert perf[next(k for k in perf if k[0] == "performance" and k[2] == "recall")][1] in ("warning", "critical")
    assert all(v[1] in ("none", "insufficient_data") for k, v in psi.items() if k[0] == "data_drift")
    with connect(settings, "read", test_db) as conn:
        a7 = conn.execute("SELECT message FROM pipeline_events WHERE batch_run_id = %s AND step = 'alert' AND "
                          "message LIKE 'A7%%'", (later.labels.batch_run_id,)).fetchall()
    assert a7 and a7[0][0].endswith("retrain suggested")


def test_broken_file(fresh, promoted_model, settings, test_db):
    month = _month(promoted_model, settings, "broken_file")
    assert month.scoring.status == "failed" and month.scoring.failed_stage == "stage6-batch_scoring"
    assert month.exit_code == 1
    paths = Paths(work=promoted_model.work)
    assert list(paths.rejected_dir.glob("customers_*.csv"))
```

Add to `Makefile`:
```make
test-scenarios: ## P4 scenarios on the test DB (trains and promotes v2.0.0 there)
	$(UV) run pytest -m scenario -s -v tests/scenarios
```

- [ ] **Step 2: Run and read the measured values**

Run: `make test-scenarios`
Expected: 4 tests run; each prints its measured monitor values. Targets: steady exit 0 twice with cohort recall and precision `none`; data_drift tenure PSI `critical`, BNPL unseen `warning`, flagged share up, exit 2; silent_decay exit 0 then A7; broken_file failed at stage 6 with the file in `landing/rejected/`.

- [ ] **Step 3: If a target misses, change only these knobs, in this order, rerunning Step 2 after each**

| Miss | Knob in `config/pipeline.yaml` | Why |
|---|---|---|
| steady month 1 PSI warning on `tenure_months` or `order_count` | `simulator.fill: sample` | the median fill puts every null on 8 (or 1): a spike in one bin |
| steady month 1 quarantine `warning` | `simulator.bad_row_share: 0.015` | 2 % bad rows of 936 lands on the 2 % edge |
| steady month 2 PSI warning on day/cashback/app inputs | narrow `simulator.aging` steps (halve each range) | aging must not drift by itself |
| steady cohort precision `warning` | `simulator.hazard.churner` up toward 1.0 | precision falls with the churner hazard |
| silent_decay recall stays `none` | `scenarios.silent_decay.hazard` up (0.6 to 0.9) or `min_tenure` down (10 to 6) | more silent leavers the model never flags |
| data_drift tenure PSI only `warning` | `scenarios.data_drift.tenure_halved_share` up (0.6 to 0.8) | stronger shift |

Never change a monitoring band, the 30-churner minimum or the 300-row minimum to make a scenario pass (they are design values). If silent_decay cannot reach 30 churners in its cohort, stop and report it; do not lower the minimum.

- [ ] **Step 4: Record the measured values as comments in `config/pipeline.yaml`**

Under `simulator:` add one comment line per scenario with the printed numbers, for example `# measured 2026-12-xx: steady max PSI <value> (<feature>), cohort recall <value> precision <value>, <n> churners`. These comments are documentation; the README reads its numbers from runs (Task F10).

- [ ] **Step 5: Commit**

```bash
git add tests/scenarios/test_scenarios.py config/pipeline.yaml Makefile
git commit -q -m "test(scenarios): P4 acceptance for steady, data_drift, silent_decay, broken_file
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task E12: FastAPI `/predict` and `/health`

**Files:**
- Create: `src/churnguard/api/__init__.py` (empty), `src/churnguard/api/main.py`, `tests/api/test_api.py`
- Modify: `pyproject.toml`, `uv.lock`, `src/churnguard/cli.py`

- [ ] **Step 1: Add the dependencies**

Run: `uv add "fastapi==0.168.0" "uvicorn==0.40.0" && uv add --dev "httpx==0.28.1"`
Expected: `uv.lock` updated; `uv run python -c "import fastapi, uvicorn"` exits 0. (If a pin does not resolve, take the newest version uv offers in the same major line, pin it with `==`, and note it in the commit.)

- [ ] **Step 2: Write the failing test `tests/api/test_api.py`**

```python
import pytest
from fastapi.testclient import TestClient

from churnguard.api.main import create_app
from churnguard.core.paths import Paths

pytestmark = [pytest.mark.db, pytest.mark.data]

GOOD = {"customer_id": "API-1", "gender": "Male", "city_tier": 3, "marital_status": "Single",
        "preferred_payment_mode": "UPI", "preferred_login_device": "Mobile Phone", "preferred_order_cat": "Fashion",
        "tenure_months": 2, "order_count": 1, "day_since_last_order": 9, "hour_spend_on_app": 3,
        "number_of_address": 6, "number_of_device_registered": 4, "coupon_used": 1, "cashback_amount": 140.5,
        "order_amount_hike_from_last_year": 12, "warehouse_to_home": 25, "satisfaction_score": 2, "complain": 1}


@pytest.fixture(scope="module")
def client(promoted_model, settings):
    return TestClient(create_app(settings=settings, paths=Paths(work=promoted_model.work), database="test"))


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_version"] == "v2.0.0" and len(body["model_sha256"]) == 64


def test_predict_scores_and_tiers_in_sql(client):
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["probability"] <= 1 and body["label"] == (body["probability"] >= body["threshold"])
    assert body["tier"] in ("HIGH", "MEDIUM", "LOW") and len(body["reasons"]) <= 3
    assert body["model_version"] == "v2.0.0"


def test_tenure_zero_is_onboarding(client):
    body = client.post("/predict", json={**GOOD, "tenure_months": 0}).json()
    assert body["tier"] == "ONBOARDING" and body["probability"] is None


def test_bad_input_gives_422_with_the_failed_checks(client):
    r = client.post("/predict", json={**GOOD, "city_tier": 4})
    assert r.status_code == 422
    assert r.json()["detail"]["failed_checks"] == [{"column": "city_tier", "check": "range", "value": "4.0"}]


def test_health_is_503_without_a_verified_model(settings, tmp_path):
    r = TestClient(create_app(settings=settings, paths=Paths(work=tmp_path), database="test")).get("/health")
    assert r.status_code == 503 and r.json()["broken"].startswith("model")
```

- [ ] **Step 3: Run it to see it fail**

Run: `uv run pytest tests/api/test_api.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'churnguard.api'`.

- [ ] **Step 4: Write `src/churnguard/api/main.py`**

```python
"""The thin API (RESTRUCTURE_PLAN.md 7.8): stateless, read role, 127.0.0.1 only. The dashboard does not use it.
/predict uses the same Pandera contract and the same scorer as stage 6; the tier comes from SQL tier_of()."""
from __future__ import annotations

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from churnguard.core.config import Settings, load_settings
from churnguard.core.contract.customers_schema import validate_customers
from churnguard.core.paths import Paths
from churnguard.core.registry import production_row
from churnguard.stages.stage6_batch_scoring.model_loader import LoadedModel, ModelHashMismatch, load_production
from churnguard.stages.stage6_batch_scoring.scorer import live_frame, score_frame


class ModelCache:
    """The production model, reloaded when model_versions names another version."""

    def __init__(self, settings: Settings, paths: Paths, database: str) -> None:
        self.settings, self.paths, self.database = settings, paths, database
        self.model: LoadedModel | None = None

    def connect(self):
        from churnguard.core.db import connect
        return connect(self.settings, "read", self.settings.database(self.database))

    def get(self, conn) -> LoadedModel:
        row = production_row(conn)
        if row is None:
            raise ModelHashMismatch("no production model")
        if self.model is None or self.model.model_version_id != row["model_version_id"]:
            self.model = load_production(row, self.paths.base)
        return self.model


def create_app(*, settings: Settings | None = None, paths: Paths | None = None, database: str = "main") -> FastAPI:
    app = FastAPI(title="ChurnGuard", version="2")
    cache = ModelCache(settings or load_settings(), paths or Paths.from_env(), database)

    @app.get("/health")
    def health():
        try:
            conn = cache.connect()
        except Exception as exc:  # noqa: BLE001 (any connection error means the database part is broken)
            return JSONResponse({"status": "unavailable", "broken": f"database: {type(exc).__name__}"}, 503)
        with conn:
            try:
                model = cache.get(conn)
            except (ModelHashMismatch, OSError) as exc:
                return JSONResponse({"status": "unavailable", "broken": f"model: {exc}"}, 503)
        return {"status": "ok", "model_version": model.version, "model_sha256": model.hashes["model.ubj"],
                "threshold": model.threshold, "medium_floor": model.medium_floor}

    @app.post("/predict")
    def predict(record: dict):
        result = validate_customers(pd.DataFrame([record]))
        if len(result.quarantined):
            raise HTTPException(422, {"failed_checks": result.quarantined["failed_checks"].iloc[0]})
        with cache.connect() as conn:
            try:
                model = cache.get(conn)
            except ModelHashMismatch as exc:
                raise HTTPException(503, {"broken": f"model: {exc}"}) from None
            row = result.valid.iloc[0]
            base = {"customer_id": str(row["customer_id"]), "threshold": model.threshold,
                    "medium_floor": model.medium_floor, "model_version": model.version}
            if not (row["tenure_months"] >= 1 and row["order_count"] >= 1):
                return {**base, "probability": None, "label": None, "tier": "ONBOARDING", "reasons": []}
            scored = score_frame(model.bundle, model.booster, live_frame(result.valid), k=3)
            p = float(scored.probability[0])
            tier = conn.execute("SELECT tier_of(%s, %s, %s)::text", (p, model.threshold, model.medium_floor)).fetchone()[0]
        return {**base, "probability": p, "label": p >= model.threshold, "tier": tier, "reasons": scored.reasons[0]}

    return app
```

`validate_customers` expects canonical names, which the request uses. `live_frame` on the validated row keeps training dtypes, so `/predict` and stage 6 give the same probability for the same inputs.

- [ ] **Step 5: Add `serve-api` to `src/churnguard/cli.py`**

```python
    api = sub.add_parser("serve-api", help="FastAPI /predict and /health")
    api.add_argument("--host", default="127.0.0.1")
    api.add_argument("--port", type=int, default=8000)
    api.add_argument("--database", choices=["main", "test"], default="main")
```
```python
def _cmd_serve_api(args: argparse.Namespace, out: TextIO, paths: Paths) -> int:
    import uvicorn

    from churnguard.api.main import create_app
    uvicorn.run(create_app(paths=paths, database=args.database), host=args.host, port=args.port, log_level="info")
    return 0
```
Branch: `if args.command == "serve-api": return _cmd_serve_api(args, out, paths)`.

- [ ] **Step 6: Run**

Run: `uv run pytest tests/api -v`
Expected: `5 passed`.

- [ ] **Step 7: Commit**

```bash
git add src/churnguard/api src/churnguard/cli.py tests/api pyproject.toml uv.lock
git commit -q -m "feat(api): /predict and /health on the read role with hash-verified model
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task E13: Chunk E verification (P3 and P4 acceptance)

- [ ] **Step 1: Lint and the full suite**

Run:
```bash
uv run ruff check . && uv run ruff format --check .
uv run pytest
make test-scenarios
```
Expected: `All checks passed!`; pytest green; scenarios `4 passed`.

- [ ] **Step 2: Real stack, one simulated month end to end**

Run:
```bash
make up
uv run python -m churnguard simulate --reset --scenario steady
uv run python -m churnguard score landing/incoming/customers_2027-01-19.csv --pace 0
uv run python -m churnguard status
```
Expected: `wrote landing/incoming/customers_2027-01-19.csv`; the scoring run prints three stage blocks (6, 7, 8) and `finished ... exit 0` (or exit 2 with the alerts listed); `status` lists it COMPLETED.

- [ ] **Step 3: API smoke**

Run: `uv run python -m churnguard serve-api & sleep 3; curl -s 127.0.0.1:8000/health; kill %1`
Expected: `{"status":"ok","model_version":"v2.0.0",...}`.

- [ ] **Step 4: Commit** (only if Step 1 needed fixes)

```bash
git add -A src tests config
git commit -q -m "chore: chunk E verification fixes
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---
## Chunk F: Streamlit (real outputs only), `make project`, README numbers, end to end

Precondition: Chunk E is green; `make test-scenarios` passes.

### Task F1: Streamlit skeleton and the no-hard-coded-numbers test

**Files:**
- Create: `dashboard/__init__.py` (empty), `dashboard/layout.py`, `dashboard/queries.py`, `dashboard/app.py`, `dashboard/pages/dashboard.py`, `dashboard/pages/pipeline_run.py`, `dashboard/components/__init__.py` (empty), `dashboard/tabs/__init__.py` (empty), `tests/dashboard/literal_check.py`, `tests/dashboard/test_no_literals.py`
- Modify: `pyproject.toml`, `uv.lock`

- [ ] **Step 1: Add Streamlit**

Run: `uv add "streamlit==1.68.0"`
Expected: `uv run python -c "import streamlit; print(streamlit.__version__)"` prints `1.68.0` (any version >= 1.40 works: `st.navigation`, `st.fragment(run_every=...)`, `AppTest`; pin what resolves).

In `pyproject.toml` add:
```toml
[tool.ruff.lint.per-file-ignores]
"dashboard/app.py" = ["E402"]
```

- [ ] **Step 2: Write the checker `tests/dashboard/literal_check.py`**

```python
"""Marco's rule: the dashboard shows only real outputs. Outside dashboard/layout.py no numeric literal other than
0 and 1, no digits inside string literals (SQL limits and formats go through layout.py or query parameters), and
no name or string that smells of invented data. Docstrings and f-string format specs are skipped."""
from __future__ import annotations

import ast
import re
from pathlib import Path

ALLOWED_NUMBERS = {0, 1}
DIGITS = re.compile(r"\b\d+\b")
INVENTED = re.compile(r"(?i)(^|[^a-z])(mock|fake|faker|demo|dummy|lorem|random|placeholder)([^a-z]|$)")


def _docstrings(tree: ast.AST) -> set[int]:
    ids = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                ids.add(id(first.value))
    return ids


def _format_specs(tree: ast.AST) -> set[int]:
    ids = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FormattedValue) and node.format_spec is not None:
            ids.update(id(n) for n in ast.walk(node.format_spec))
    return ids


def violations(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    skip = _docstrings(tree) | _format_specs(tree)
    out = []
    for node in ast.walk(tree):
        line = getattr(node, "lineno", 0)
        if isinstance(node, ast.Constant) and id(node) not in skip:
            value = node.value
            if isinstance(value, bool) or value is None:
                continue
            if isinstance(value, int | float) and value not in ALLOWED_NUMBERS:
                out.append(f"{path}:{line}: numeric literal {value!r}")
            if isinstance(value, str) and (DIGITS.search(value) or INVENTED.search(value)):
                out.append(f"{path}:{line}: string literal {value!r}")
        names = []
        if isinstance(node, ast.Name):
            names.append(node.id)
        elif isinstance(node, ast.Attribute):
            names.append(node.attr)
        elif isinstance(node, ast.alias):
            names.append(node.name)
        elif isinstance(node, ast.FunctionDef | ast.ClassDef):
            names.append(node.name)
        for name in names:
            if INVENTED.search(name.replace("_", " ")):
                out.append(f"{path}:{line}: name {name!r}")
    return out
```

- [ ] **Step 3: Write the failing test `tests/dashboard/test_no_literals.py`**

```python
from pathlib import Path

from literal_check import violations

from churnguard.core.paths import REPO_ROOT

DASHBOARD = REPO_ROOT / "dashboard"


def test_the_dashboard_has_no_hard_coded_numbers_or_invented_data():
    files = [p for p in DASHBOARD.rglob("*.py") if p.name != "layout.py"]
    assert files, "dashboard/ has no Python files"
    problems = [v for p in files for v in violations(p)]
    assert problems == [], "\n".join(problems)


def test_the_checker_catches_what_it_must(tmp_path: Path):
    bad = tmp_path / "bad.py"
    bad.write_text('import random\nTOTAL = 42\nst.metric("Recall", "0.72")\nsql = "SELECT * FROM t LIMIT 20"\n'
                   'demo_rows = []\nx = f"{share:.1%}"\n')
    found = violations(bad)
    assert any("numeric literal 42" in v for v in found)
    assert any("'0.72'" in v for v in found) and any("LIMIT 20" in v for v in found)
    assert any("name 'random'" in v for v in found) and any("name 'demo_rows'" in v for v in found)
    assert not any(".1%" in v for v in found)                  # format specs are allowed
```

- [ ] **Step 4: Run it to see it fail**

Run: `uv run pytest tests/dashboard/test_no_literals.py -v`
Expected: FAIL, `dashboard/ has no Python files` (and the checker test passes once `literal_check.py` exists: `1 failed, 1 passed`).

- [ ] **Step 5: Write `dashboard/layout.py`** (the only dashboard file with numbers: geometry, timers, formats)

```python
"""UI geometry, timers, row limits and display formats. The only dashboard module allowed numeric literals
(tests/dashboard/test_no_literals.py). No metric, count or result lives here."""
PAGE_TITLE = "ChurnGuard"
POLL_SECONDS = 1.5                 # STAGE_PIPELINE_PLAN.md 7.6
WATCHER_TIMEOUT_SECONDS = 10       # 7.4: pending.json older than this means the watcher is not running
PACE_CHOICES = (0.0, 1.0, 2.0, 5.0)
DEFAULT_PACE = 2.0                 # slow mode for Run project (decision 3)
RECENT_RUNS = 50
HEARTBEAT_RUNS = 30
TREND_RUNS = 10
TOP_N = 20
ROW_LIMIT = 1000                   # Database tab default
ROW_LIMIT_MAX = 10000
SHAP_TOP = 10
CHART_HEIGHT = 260
CONTROL_COLUMNS = 3                # Pipeline run controls: run kind, scenario, pace
MODEL_CARDS = 4                    # ML engineer: version, threshold, test-scoreable recall and precision
TENURE_BUCKET = 6                  # EDA: tenure segments of 6 months
RULE_DASH = (4, 4)
PROB_FORMAT = "%.3f"
EUR_FORMAT = "%.0f EUR"
PCT_FORMAT = "%.1f %%"
```

- [ ] **Step 6: Write `dashboard/queries.py`** (read role only; every number on screen comes through here, a manifest or a verified stage file)

```python
"""Read-only data access for the dashboard: the read role on the database named by CHURNGUARD_DATABASE
(main or test), run folders under Paths.from_env() (CHURNGUARD_WORK_DIR). A stage file is read only when its
sha256 matches its manifest entry."""
from __future__ import annotations

import json
import os
from functools import cache
from pathlib import Path

import pandas as pd

from churnguard.core.config import load_settings
from churnguard.core.hashing import sha256_file
from churnguard.core.manifest import read_manifest
from churnguard.core.paths import Paths


class Db:
    def __init__(self, database: str) -> None:
        self.settings = load_settings()
        self.database = database

    def frame(self, sql: str, params: tuple | dict | None = None) -> pd.DataFrame:
        from churnguard.core.db import connect
        with connect(self.settings, "read", self.settings.database(self.database), autocommit=True) as conn:
            cur = conn.execute(sql, params)
            return pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])

    def one(self, sql: str, params: tuple | dict | None = None):
        frame = self.frame(sql, params)
        return None if frame.empty else frame.iloc[0].to_dict()


@cache
def get_db() -> Db:
    return Db(os.environ.get("CHURNGUARD_DATABASE", "main"))


def paths() -> Paths:
    return Paths.from_env()


RUNS_SQL = """SELECT batch_run_id::text, run_dir, run_type::text, triggered_by::text, status::text, started_at, completed_at, failed_stage, failed_step,
       as_of_date, source_file, rows_received, rows_quarantined, customers_scored, onboarding_count, cooldown_skipped,
       alerts_raised, max_psi, max_psi_feature, duration_seconds
FROM batch_runs WHERE run_dir IS NOT NULL ORDER BY started_at DESC LIMIT %s"""
EVENTS_SQL = """SELECT seq, stage, kind, step, level::text, message, payload, duration_ms, created_at
FROM pipeline_events WHERE batch_run_id = %s ORDER BY seq"""


def recent_runs(db: Db, limit: int) -> pd.DataFrame:
    """Recent runs with run_id = the run folder name (runs/<run_id>/)."""
    frame = db.frame(RUNS_SQL, (limit,))
    frame["run_id"] = frame["run_dir"].str.strip("/").str.split("/").str[-1]
    return frame


def events(db: Db, batch_run_id: str) -> list[dict]:
    return db.frame(EVENTS_SQL, (batch_run_id,)).to_dict("records")


def manifests(run_dir: Path) -> dict[str, dict]:
    out = {}
    for path in sorted(run_dir.glob("stage*/manifest.json")):
        out[path.parent.name] = read_manifest(path)
    return out


def verified_file(run_dir: Path, stage: str, filename: str) -> Path | None:
    """The stage file only when its sha256 equals its manifest entry; else None (the UI says why)."""
    manifest = manifests(run_dir).get(stage)
    if manifest is None:
        return None
    entry = next((o for o in manifest["outputs"] if o.get("kind") == "file" and o.get("path") == filename), None)
    path = run_dir / stage / filename
    if entry is None or not path.exists() or sha256_file(path) != entry["sha256"]:
        return None
    return path


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
```

Rule for every SQL string in `dashboard/`: no digits (the literal test reads string constants too); pass limits as parameters. `str[-1]` is a unary minus on the allowed literal 1.

- [ ] **Step 7: Write `dashboard/app.py` and the two page stubs**

`dashboard/app.py`:
```python
"""ChurnGuard dashboard: two pages (STAGE_PIPELINE_PLAN.md 7.1). Run with: streamlit run dashboard/app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from dashboard import layout

st.set_page_config(page_title=layout.PAGE_TITLE, layout="wide")
st.navigation([st.Page("pages/dashboard.py", title="Dashboard", default=True),
               st.Page("pages/pipeline_run.py", title="Pipeline run", url_path="pipeline_run")]).run()
```
`dashboard/pages/dashboard.py`: `import streamlit as st` then `st.title("Dashboard")`. `dashboard/pages/pipeline_run.py`: `import streamlit as st` then `st.title("Pipeline run")`. Tasks F4 and F7 replace both.

- [ ] **Step 8: Run**

Run: `uv run pytest tests/dashboard -v && uv run ruff check dashboard tests/dashboard`
Expected: `2 passed`; `All checks passed!`.

- [ ] **Step 9: Commit**

```bash
git add pyproject.toml uv.lock dashboard tests/dashboard
git commit -q -m "feat(dashboard): skeleton, read-only queries and the no-hard-coded-numbers test
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task F2: `core/stage_view.py` (panes from manifests and events) and `project.json`

**Files:**
- Create: `src/churnguard/core/stage_view.py`, `tests/core/test_stage_view.py`
- Modify: `src/churnguard/core/runner.py` (`run_project` writes `project.json`), `tests/core/test_runner_kinds.py`

- [ ] **Step 1: Write the failing test `tests/core/test_stage_view.py`**

```python
from churnguard.core.stage_view import build_view, handoff_problems, pane_text, path_problems, run_views
from churnguard.core.stages import get_stage

S6, S7 = get_stage(6), get_stage(7)


def _manifest(stage, *, status="completed", level="ok", inputs=(), outputs=(), nxt=(), error=None, steps=()):
    return {"stage": stage, "status": status, "level": level, "duration_ms": 1500, "inputs": list(inputs),
            "outputs": list(outputs), "next": list(nxt), "warnings": ["unseen categories"] if level == "warn" else [],
            "error": error, "metrics": {"scored": 262, "flagged_share": 0.137}, "steps": list(steps)}


M6 = _manifest("stage6-batch_scoring",
               inputs=[{"kind": "file", "path": "landing/incoming/customers_2027-01-19.csv", "sha256": "a" * 64}],
               outputs=[{"kind": "file", "path": "contract_report.json", "sha256": "b" * 64, "role": "report"},
                        {"kind": "file", "path": "predictions.csv", "sha256": "c" * 64, "role": "export", "primary": True},
                        {"kind": "db", "table": "predictions", "role": "truth", "rows_written": 262}],
               nxt=[{"stage": "stage7-monitoring", "reads": ["predictions (this run)",
                                                             "stage6-batch_scoring/contract_report.json"]}],
               steps=[{"name": "land", "status": "ok", "detail": "318 rows", "duration_ms": 5}])
M7 = _manifest("stage7-monitoring",
               inputs=[{"kind": "file", "path": "stage6-batch_scoring/contract_report.json", "sha256": "b" * 64},
                       {"kind": "db", "table": "predictions", "rows": 262}])


def test_finished_pane_has_input_steps_measures_output_and_handoff():
    view = build_view(S6, "scoring", M6, [], run_id="r1")
    text = pane_text(view)
    assert view.state == "OK" and text.startswith("--- stage6-batch_scoring")
    for block in ("INPUT", "STEPS", "MEASURES", "OUTPUT"):
        assert f"\n{block}\n" in text
    assert "landing/incoming/customers_2027-01-19.csv" in text and "predictions +262" in text
    assert "next: stage7-monitoring reads predictions (this run), stage6-batch_scoring/contract_report.json" in text
    assert "scored" in text and "262" in text


def test_running_pane_comes_from_events():
    events = [{"seq": 1, "stage": "stage7-monitoring", "kind": "stage_start", "step": None, "level": "info",
               "message": "started", "duration_ms": None},
              {"seq": 2, "stage": "stage7-monitoring", "kind": "step", "step": "drift_data", "level": "ok",
               "message": "18 inputs: 0 critical", "duration_ms": 40}]
    view = build_view(S7, "scoring", None, events, run_id="r1")
    assert view.state == "RUNNING"
    assert [s["name"] for s in view.steps] == ["drift_data", "drift_schema", "drift_prediction", "alert"]
    assert view.steps[0]["status"] == "ok" and view.steps[1]["status"] == "pending"


def test_a_failed_stage_blocks_the_rest():
    failed = _manifest("stage6-batch_scoring", status="failed", level="error",
                       error={"type": "ContractRejected", "message": "missing column OrderCount",
                              "failed_step": "validate"})
    views = run_views("scoring", {"stage6-batch_scoring": failed}, [], run_id="r1")
    assert [v.state for v in views] == ["FAILED", "BLOCKED", "BLOCKED"]
    assert "BLOCKED (stage6-batch_scoring failed)" in pane_text(views[1]) and "OUTPUT" not in pane_text(views[1])
    assert "missing column OrderCount" in pane_text(views[0])


def test_handoff_and_paths():
    assert handoff_problems({"stage6-batch_scoring": M6, "stage7-monitoring": M7}) == []
    broken = {**M7, "inputs": [{**M7["inputs"][0], "sha256": "d" * 64}, M7["inputs"][1]]}
    assert handoff_problems({"stage6-batch_scoring": M6, "stage7-monitoring": broken}) == [
        "stage7-monitoring: stage6-batch_scoring/contract_report.json sha256 dddd differs from its producer (bbbb)"]
    assert path_problems({"stage6-batch_scoring": M6, "stage7-monitoring": M7}, "r1") == []
    odd = {**M7, "inputs": [{"kind": "file", "path": "/home/someone/file.csv", "sha256": "e" * 64}]}
    assert path_problems({"stage7-monitoring": odd}, "r1") == ["stage7-monitoring input /home/someone/file.csv"]
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/core/test_stage_view.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'churnguard.core.stage_view'`.

- [ ] **Step 3: Write `src/churnguard/core/stage_view.py`**

```python
"""The Pipeline run page's model (STAGE_PIPELINE_PLAN.md 7.3): one StageView per stage, built only from stage
manifests (finished stages) and pipeline_events (the running stage). Pure; dashboard/components only draws it."""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from churnguard.core.render import STATE_LABEL, fmt_duration, header_line, summary_lines
from churnguard.core.stages import StageSpec, get_stage, stages_for, steps_for

RUN_FILE = re.compile(r"^stage[0-8]-[a-z_]+/[^/]+$")
OUTSIDE = ("data/raw/", "landing/", "models/registry/", "config/", "tests/golden/")
TABLE = re.compile(r"^[a-z_]+$")
EVENT_STATUS = {"ok": "ok", "info": "skipped", "warn": "warn", "critical": "critical", "error": "failed"}


@dataclass
class StageView:
    name: str
    number: int
    state: str                                   # WAITING RUNNING OK WARN CRITICAL FAILED BLOCKED
    run_id: str | None
    steps: list[dict] = field(default_factory=list)          # name, status, detail
    inputs: list[str] = field(default_factory=list)
    measures: list[tuple[str, object]] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    handoff: list[str] = field(default_factory=list)
    error: str | None = None
    blocked_by: str | None = None
    duration_ms: int | None = None
    warnings: list[str] = field(default_factory=list)


def _partition(manifest: Mapping) -> tuple[list[str], list[str], list[str], str | None]:
    """Split core.render.summary_lines into INPUT, OUTPUT, handoff and error (same text as the terminal)."""
    groups: dict[str, list[str]] = {"input": [], "output": [], "wrote": [], "next": [], "error": []}
    current = None
    for line in summary_lines(dict(manifest)):
        label, text = line[2:9].strip(), line[10:]
        if label:
            current = label
        if current in groups:
            groups[current].append(("wrote: " if current == "wrote" else "") + text)
    error = groups["error"][0] if groups["error"] else None
    return groups["input"], groups["output"] + groups["wrote"], groups["next"], error


def build_view(spec: StageSpec, kind: str, manifest: Mapping | None, events: Sequence[Mapping], *,
               run_id: str | None, blocked_by: str | None = None) -> StageView:
    planned = steps_for(spec, kind)
    view = StageView(spec.name, spec.number, "WAITING", run_id)
    if manifest is not None:
        view.state = "FAILED" if manifest["status"] == "failed" else STATE_LABEL[manifest["level"]]
        done = {s["name"]: s for s in manifest.get("steps", [])}
        view.steps = [{"name": n, "status": done[n]["status"] if n in done else "not run",
                       "detail": done[n]["detail"] if n in done else ""} for n in planned]
        view.inputs, view.outputs, view.handoff, view.error = _partition(manifest)
        view.measures = list(manifest.get("metrics", {}).items())
        view.duration_ms = manifest.get("duration_ms")
        view.warnings = list(manifest.get("warnings", []))
        return view
    if blocked_by is not None:
        view.state, view.blocked_by = "BLOCKED", blocked_by
        return view
    mine = [e for e in events if e["stage"] == spec.name]
    if any(e["kind"] == "stage_start" for e in mine):
        view.state = "RUNNING"
        done = {e["step"]: e for e in mine if e["kind"] == "step" and e["step"] in planned}
        view.steps = [{"name": n, "status": EVENT_STATUS.get(done[n]["level"], "ok") if n in done else "pending",
                       "detail": done[n]["message"] if n in done else ""} for n in planned]
    else:
        view.steps = [{"name": n, "status": "pending", "detail": ""} for n in planned]
    return view


def run_views(kind: str, manifests: Mapping[str, Mapping], events: Sequence[Mapping], *, run_id: str | None,
              numbers: Sequence[int] | None = None, blocked_by: str | None = None) -> list[StageView]:
    views = []
    for spec in stages_for(kind):
        if numbers is not None and spec.number not in numbers:
            continue
        view = build_view(spec, kind, manifests.get(spec.name), events, run_id=run_id, blocked_by=blocked_by)
        if view.state == "FAILED":
            blocked_by = spec.name
        views.append(view)
    return views


def project_views(training: Mapping, scoring: Mapping | None, project: Mapping | None) -> list[StageView]:
    """Run project = 9 panes: stages 0-5 of the training run, 6-8 of its scoring run. training and scoring are
    {"run_id", "manifests", "events"}; project is runs/<training>/project.json (None while training runs)."""
    views = run_views("training", training["manifests"], training["events"], run_id=training["run_id"])
    failed = next((v.name for v in views if v.state == "FAILED"), None)
    if failed is None and project is not None and project.get("blocked_by"):
        failed = project["blocked_by"]
    if scoring is not None:
        return views + run_views("scoring", scoring["manifests"], scoring["events"], run_id=scoring["run_id"])
    return views + run_views("scoring", {}, [], run_id=None, blocked_by=failed)


def pane_text(view: StageView) -> str:
    if view.state == "BLOCKED":
        return header_line(view.name, f"BLOCKED ({view.blocked_by} failed)")
    right = view.state if view.duration_ms is None else f"{view.state}   {fmt_duration(view.duration_ms)}"
    lines = [header_line(view.name, right)]
    if view.inputs:
        lines += ["INPUT", *view.inputs]
    lines += ["STEPS", *[f"  {s['status']:<9} {s['name']:<20} {s['detail']}" for s in view.steps]]
    if view.measures:
        lines += ["MEASURES", *[f"  {k:<28} {v}" for k, v in view.measures]]
    if view.error:
        lines += ["ERROR", f"  {view.error}"]
    if view.outputs and view.state != "FAILED":
        lines += ["OUTPUT", *view.outputs]
    lines += [f"next: {h}" for h in view.handoff]
    return "\n".join(lines)


def _producer_sha(manifests: Mapping[str, Mapping], path: str) -> str | None:
    stage, _, filename = path.partition("/")
    entry = next((o for o in manifests.get(stage, {}).get("outputs", [])
                  if o.get("kind") == "file" and o.get("path") == filename), None)
    return None if entry is None else entry.get("sha256")


def handoff_problems(manifests: Mapping[str, Mapping], registry_hashes: Mapping[str, str] | None = None) -> list[str]:
    """Acceptance check 5: every read in a stage's next[] appears in the reader's inputs, files with the same
    sha256 as their producer, tables by name; registry files match model_versions when hashes are given."""
    problems = []
    for name, manifest in manifests.items():
        for nxt in manifest.get("next", []):
            reader = manifests.get(nxt["stage"])
            if reader is None:
                continue
            inputs = reader.get("inputs", [])
            for read in nxt["reads"]:
                if "/" not in read:
                    table = read.split()[0]
                    if not any(i.get("kind") == "db" and i.get("table") == table for i in inputs):
                        problems.append(f"{nxt['stage']}: table {table} is not among its inputs")
                    continue
                got = next((i for i in inputs if i.get("kind") == "file" and i.get("path") == read), None)
                if got is None:
                    problems.append(f"{nxt['stage']}: {read} is not among its inputs")
                    continue
                want = (registry_hashes or {}).get(read.rsplit("/", 1)[-1]) if read.startswith("models/registry/") \
                    else _producer_sha(manifests, read)
                if want is not None and got.get("sha256") != want:
                    problems.append(f"{nxt['stage']}: {read} sha256 {got.get('sha256', '')[:4]} differs from its "
                                    f"producer ({want[:4]})")
    return problems


def path_problems(manifests: Mapping[str, Mapping], run_id: str) -> list[str]:
    """Acceptance check 4: run files are stage-relative; anything else lives under an allowed prefix or is a table."""
    problems = []
    for name, manifest in manifests.items():
        for entry in manifest.get("inputs", []):
            if entry.get("kind") == "db":
                if not TABLE.match(entry.get("table", "")):
                    problems.append(f"{name} input table {entry.get('table')}")
                continue
            path = entry["path"]
            if not (RUN_FILE.match(path) or path.startswith(f"runs/{run_id}/stage") or path.startswith(OUTSIDE)):
                problems.append(f"{name} input {path}")
        for entry in manifest.get("outputs", []):
            if entry.get("kind") != "file":
                continue
            path = entry["path"]
            ok = path.startswith(OUTSIDE) if entry.get("role") in ("copy", "moved") else RUN_FILE.match(f"{name}/{path}")
            if not ok:
                problems.append(f"{name} output {path}")
    return problems


def stage_of(name: str) -> StageSpec:
    return get_stage(name)
```

Note on `OUTSIDE`: design check 4 lists `data/raw/`, `landing/`, `models/registry/` and tables. This plan adds `config/` (conflict 3) and `tests/golden/` (stage 5 reads the golden metrics file). Remove `tests/golden/` if P1's stage 5 does not record that file as an input.

- [ ] **Step 4: `run_project` writes `project.json`**

In `src/churnguard/core/runner.py` add:
```python
def _write_project(training: RunResult, **fields: object) -> None:
    path = training.run_dir / "project.json"
    data = {"format": "churnguard.project/1", "training": training.run_id, "labels": None, "scoring": None,
            "status": "running", "blocked_by": None}
    if path.exists():
        data.update(json.loads(path.read_text(encoding="utf-8")))
    data.update(fields)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
```
In `run_project`: after a failed training, `_write_project(training, status="failed", blocked_by=training.failed_stage)`; after a completed training, `_write_project(training)`; after `_score_month`, `_write_project(training, status="completed" if scoring and scoring.status == "completed" else "failed", labels=labels.run_id if labels else None, scoring=scoring.run_id if scoring else None)`.

Append to `tests/core/test_runner_kinds.py`:
```python
def test_project_json_links_the_runs(tmp_path):
    store, paths = StoreStub(), Paths(work=tmp_path)
    result = run_project(RunOptions(mlflow=False), simulate=lambda *a, **k: [_landed(paths)], paths=paths,
                         out=io.StringIO(), run_store=store, event_sink=MemoryEventSink(), stage_loader=_loader())
    project = json.loads((result.training.run_dir / "project.json").read_text())
    assert project["status"] == "completed" and project["scoring"] == result.scoring.run_id
    failed = run_project(RunOptions(mlflow=False), simulate=lambda *a, **k: [], paths=paths, out=io.StringIO(),
                         run_store=store, event_sink=MemoryEventSink(),
                         stage_loader=_loader(fail="stage5-evaluation_registry"))
    project = json.loads((failed.training.run_dir / "project.json").read_text())
    assert project["status"] == "failed" and project["blocked_by"] == "stage5-evaluation_registry"
```

- [ ] **Step 5: Run**

Run: `uv run pytest tests/core/test_stage_view.py tests/core/test_runner_kinds.py -v`
Expected: `4 passed` and `7 passed`.

- [ ] **Step 6: Commit**

```bash
git add src/churnguard/core/stage_view.py src/churnguard/core/runner.py tests/core/test_stage_view.py \
  tests/core/test_runner_kinds.py
git commit -q -m "feat(core): stage views from manifests and events, handoff and path checks, project.json
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task F3: `dashboard/logic.py` (polling, notices, run and stage choice)

**Files:**
- Create: `dashboard/logic.py`, `tests/dashboard/test_logic.py`

- [ ] **Step 1: Write the failing test `tests/dashboard/test_logic.py`**

```python
import pandas as pd

from churnguard.core.stage_view import StageView
from dashboard import layout
from dashboard.logic import follow_stage, pick_run, poll_interval, request_notice

RUNS = pd.DataFrame({"run_id": ["r3", "r2", "r1"], "status": ["completed", "completed", "failed"],
                     "run_type": ["scoring", "training", "training"]})


def test_poll_only_while_running():
    assert poll_interval("running") == layout.POLL_SECONDS
    assert poll_interval("completed") is None and poll_interval(None) is None


def test_request_notices():
    assert request_notice(None, running=False) is None
    assert request_notice(layout.WATCHER_TIMEOUT_SECONDS + 1, running=False) == (
        "Watcher not responding. Start it: make up")
    assert request_notice(layout.WATCHER_TIMEOUT_SECONDS + 1, running=True) == "Request queued behind the running run"
    assert request_notice(0.5, running=False) == "Requested. Waiting for the watcher to start it."


def test_pick_run():
    assert pick_run({"training": "r2"}, RUNS, running=None) == "r2"
    assert pick_run({}, RUNS, running="r9") == "r9"
    assert pick_run({}, RUNS, running=None) == "r3"
    assert pick_run({"run": "nope"}, RUNS, running=None) == "r3"
    assert pick_run({}, RUNS.iloc[0:0], running=None) is None


def test_follow_stage():
    views = [StageView("stage0-ingest", 0, "OK", "r"), StageView("stage1-data_cleaning", 1, "RUNNING", "r"),
             StageView("stage2-eda", 2, "WAITING", "r")]
    assert follow_stage({"stage": "stage2-eda"}, views) == "stage2-eda"
    assert follow_stage({}, views) == "stage1-data_cleaning"
    views[1].state = "FAILED"
    assert follow_stage({}, views) == "stage1-data_cleaning"
    views[1].state = "OK"
    assert follow_stage({}, views) == "stage2-eda"
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/dashboard/test_logic.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'dashboard.logic'`.

- [ ] **Step 3: Write `dashboard/logic.py`**

```python
"""Pure page logic for the Pipeline run page (STAGE_PIPELINE_PLAN.md 7.4 to 7.6). No Streamlit import."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from churnguard.core.stage_view import StageView
from dashboard import layout

RUN_KEYS = ("training", "scoring", "labels", "run")


def poll_interval(status: str | None) -> float | None:
    return layout.POLL_SECONDS if status == "running" else None


def request_notice(pending_age: float | None, *, running: bool) -> str | None:
    if pending_age is None:
        return None
    if pending_age <= layout.WATCHER_TIMEOUT_SECONDS:
        return "Requested. Waiting for the watcher to start it."
    return "Request queued behind the running run" if running else "Watcher not responding. Start it: make up"


def pick_run(query: Mapping[str, str], runs: pd.DataFrame, *, running: str | None) -> str | None:
    known = set(runs["run_id"]) if len(runs) else set()
    for key in RUN_KEYS:
        if query.get(key) in known or (query.get(key) and query.get(key) == running):
            return query[key]
    if running is not None:
        return running
    return None if runs.empty else runs.iloc[0]["run_id"]


def follow_stage(query: Mapping[str, str], views: Sequence[StageView]) -> str | None:
    names = [v.name for v in views]
    if query.get("stage") in names:
        return query["stage"]
    for state in ("RUNNING", "FAILED"):
        hit = next((v.name for v in views if v.state == state), None)
        if hit:
            return hit
    done = [v.name for v in views if v.state in ("OK", "WARN", "CRITICAL")]
    waiting = [v.name for v in views if v.state == "WAITING"]
    return waiting[0] if waiting and done else (done[-1] if done else (names[0] if names else None))
```

- [ ] **Step 4: Run**

Run: `uv run pytest tests/dashboard -v`
Expected: `6 passed` (2 literal tests, 4 logic tests). The literal test still passes on `logic.py`.

- [ ] **Step 5: Commit**

```bash
git add dashboard/logic.py tests/dashboard/test_logic.py
git commit -q -m "feat(dashboard): polling, request notices, run and stage selection
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task F4: the Pipeline run page (`components/stage_view.py`, `pages/pipeline_run.py`)

**Files:**
- Create: `dashboard/components/stage_view.py`
- Modify: `dashboard/pages/pipeline_run.py`

- [ ] **Step 1: Write `dashboard/components/stage_view.py`**

```python
"""Draws one StageView as a terminal pane, and the drawer for the selected stage (charts only for finished stages,
from verified stage files; band lines from the manifest)."""
from __future__ import annotations

import json

import altair as alt
import pandas as pd
import streamlit as st

from churnguard.core.stage_view import StageView, pane_text
from dashboard import layout, queries


def render_pane(view: StageView) -> None:
    with st.container(border=True):
        st.code(pane_text(view), language=None)


def render_drawer(view: StageView, run_dir) -> None:
    st.subheader(f"{view.name} details")
    if view.state in ("WAITING", "RUNNING", "BLOCKED"):
        st.caption(f"{view.name} is {view.state.lower()}; details appear when it finishes.")
        return
    manifest = queries.manifests(run_dir).get(view.name, {})
    if view.warnings:
        for warning in view.warnings:
            st.warning(warning)
    if view.name == "stage7-monitoring":
        path = queries.verified_file(run_dir, view.name, "data_drift.csv")
        if path is not None:
            bands = next((d for d in manifest.get("decisions", []) if d["subject"] == "bands"), None)
            drift = pd.read_csv(path).sort_values("psi", ascending=False)
            chart = alt.Chart(drift).mark_bar().encode(x=alt.X("psi:Q"), y=alt.Y("feature:N", sort="-x"),
                                                       color="status:N").properties(height=layout.CHART_HEIGHT)
            st.altair_chart(chart, use_container_width=True)
            if bands:
                st.caption(f"Bands from the manifest: {bands['evidence']}")
    primary = next((o for o in manifest.get("outputs", []) if o.get("primary")), None)
    if primary is not None:
        path = queries.verified_file(run_dir, view.name, primary["path"])
        if path is None:
            st.error(f"{primary['path']} does not match its manifest sha256; not shown.")
        elif path.suffix == ".csv":
            st.dataframe(pd.read_csv(path).head(layout.ROW_LIMIT), use_container_width=True)
        elif path.suffix == ".json":
            st.json(json.loads(path.read_text(encoding="utf-8")))
        elif path.suffix == ".md":
            st.markdown(path.read_text(encoding="utf-8"))
```

- [ ] **Step 2: Write `dashboard/pages/pipeline_run.py`**

```python
"""Pipeline run page (STAGE_PIPELINE_PLAN.md 7): Run project through a request file, one terminal pane per stage
from manifests and pipeline_events, a polling fragment while a run is running, replay of any past run."""
import streamlit as st

from churnguard.core import requests as reqs
from churnguard.core.stage_view import project_views, run_views
from dashboard import layout, logic, queries
from dashboard.components.stage_view import render_drawer, render_pane

paths = queries.paths()
db = queries.get_db()
st.title("Pipeline run")

runs = queries.recent_runs(db, layout.RECENT_RUNS)
running_rows = runs[runs["status"] == "running"]
running = None if running_rows.empty else running_rows.iloc[0]["run_id"]

with st.container(border=True):
    left, middle, right = st.columns(layout.CONTROL_COLUMNS)
    kind = left.selectbox("Run", list(reqs.REQUEST_KINDS), key="kind")
    scenario = middle.selectbox("Scenario for the simulated month", list(reqs.SCENARIOS), key="scenario")
    pace = right.select_slider("Pace (seconds per step)", options=list(layout.PACE_CHOICES),
                               value=layout.DEFAULT_PACE, key="pace")
    tune = st.checkbox("Re-tune with Optuna", key="tune")
    clicked = st.button("Run project", key="run_project", type="primary", disabled=running is not None)
    if running is not None:
        st.markdown(f"Run `{running}` is running. [Open it](?run={running})")
    if clicked:
        try:
            reqs.submit_request(paths.requests_dir, {"kind": kind, "tune": tune, "scenario": scenario,
                                                     "pace_seconds": pace})
        except reqs.RequestExists:
            st.warning("a run is already requested")
    notice = logic.request_notice(reqs.pending_age_seconds(paths.requests_dir), running=running is not None)
    if notice:
        st.info(notice)

if runs.empty:
    st.info("No run yet. Press Run project to start the first one.")
    st.stop()

query = dict(st.query_params)
selected = logic.pick_run(query, runs, running=running)
choice = st.selectbox("Run to show", list(runs["run_id"]), index=list(runs["run_id"]).index(selected)
                      if selected in set(runs["run_id"]) else 0, key="run_choice")
row = runs[runs["run_id"] == choice].iloc[0]
run_dir = paths.base / row["run_dir"]


def _ref(run_row) -> dict:
    folder = paths.base / run_row["run_dir"]
    return {"run_id": run_row["run_id"], "manifests": queries.manifests(folder),
            "events": queries.events(db, run_row["batch_run_id"])}


def _views(run_row):
    folder = paths.base / run_row["run_dir"]
    request = folder / "request.json"
    project_file = folder / "project.json"
    is_project = run_row["run_type"] == "training" and (
        project_file.exists() or (request.exists() and queries.read_json(request).get("kind") == "project"))
    if not is_project:
        ref = _ref(run_row)
        return run_views(run_row["run_type"], ref["manifests"], ref["events"], run_id=ref["run_id"])
    project = queries.read_json(project_file) if project_file.exists() else None
    scoring = None
    if project and project.get("scoring"):
        hit = runs[runs["run_id"] == project["scoring"]]
        scoring = None if hit.empty else _ref(hit.iloc[0])
    elif project and project.get("status") == "running":
        live = runs[(runs["status"] == "running") & (runs["run_type"] == "scoring")]
        scoring = None if live.empty else _ref(live.iloc[0])
    return project_views(_ref(run_row), scoring, project)


interval = logic.poll_interval(row["status"])


@st.fragment(run_every=interval)
def live_panes():
    fresh = queries.recent_runs(db, layout.RECENT_RUNS)
    current = fresh[fresh["run_id"] == choice].iloc[0]
    if current["status"] != row["status"]:
        st.rerun()
    st.markdown(f"**{current['run_type']}** run `{current['run_id']}`: {current['status'].upper()}")
    views = _views(current)
    for view in views:
        render_pane(view)
    stage = logic.follow_stage(query, views)
    picked = next((v for v in views if v.name == stage), None)
    if picked is not None:
        folder = paths.base / (fresh[fresh["run_id"] == picked.run_id].iloc[0]["run_dir"]
                               if picked.run_id in set(fresh["run_id"]) else current["run_dir"])
        render_drawer(picked, folder)


live_panes()
```

`index=...` and `.iloc[0]` use only the literal 0, which the literal rule allows.

- [ ] **Step 3: Run the literal test and ruff**

Run: `uv run pytest tests/dashboard -v && uv run ruff check dashboard`
Expected: `6 passed`; `All checks passed!`.

- [ ] **Step 4: Look at it once on the real stack**

Run: `make up && uv run streamlit run dashboard/app.py --server.headless true` and open `http://127.0.0.1:8501/pipeline_run`.
Expected: the last runs are listed; the last scoring run from Chunk E shows three panes (6, 7, 8) with INPUT, STEPS, MEASURES, OUTPUT and the `next:` lines. Stop Streamlit with Ctrl+C.

- [ ] **Step 5: Commit**

```bash
git add dashboard/components/stage_view.py dashboard/pages/pipeline_run.py
git commit -q -m "feat(dashboard): Pipeline run page with terminal panes, request button and polling fragment
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task F5: Pipeline run page acceptance checks 1 to 7 (AppTest on real fixture runs)

**Files:**
- Create: `tests/dashboard/test_pipeline_run_page.py`
- Modify: `tests/conftest.py` (`project_runs`, `page_env`)

- [ ] **Step 1: Add the fixtures to `tests/conftest.py`**

```python
@pytest.fixture(scope="session")
def project_runs(promoted_model, settings):
    """Real runs in the test DB: one completed Run project (training + simulated month scored) and one Run project
    whose training fails at the stage 5 golden check (tolerance -1 always fails). Nothing is invented."""
    import io
    from types import SimpleNamespace

    from churnguard.core.paths import Paths
    from churnguard.core.runner import RunOptions, run_project
    from churnguard.simulator.drops import reset

    paths = Paths(work=promoted_model.work)
    reset(paths)
    done = run_project(RunOptions(database="test", mlflow=False, scenario="steady"), settings=settings, paths=paths,
                       out=io.StringIO())
    failed = run_project(RunOptions(database="test", mlflow=False,
                                    config_overrides={"stage5-evaluation_registry": {"golden_abs_tol": -1.0}}),
                         settings=settings, paths=paths, out=io.StringIO())
    assert done.training.status == "completed" and done.scoring is not None
    assert failed.training.failed_stage == "stage5-evaluation_registry"
    return SimpleNamespace(paths=paths, done=done, failed=failed)


@pytest.fixture
def page_env(project_runs, monkeypatch):
    monkeypatch.setenv("CHURNGUARD_DATABASE", "test")
    monkeypatch.setenv("CHURNGUARD_WORK_DIR", str(project_runs.paths.base))
    from dashboard import queries
    queries.get_db.cache_clear()
    yield project_runs
    pending = project_runs.paths.requests_dir / "pending.json"
    pending.unlink(missing_ok=True)
```

- [ ] **Step 2: Write `tests/dashboard/test_pipeline_run_page.py`**

```python
import json

import pytest
from streamlit.testing.v1 import AppTest

from churnguard.core.db import PgRunStore, connect
from churnguard.core.events import EventWriter, PgEventSink
from churnguard.core.paths import make_run_id
from churnguard.core.requests import RequestExists, submit_request
from churnguard.core.stage_view import handoff_problems, path_problems
from churnguard.core.stages import get_stage
from dashboard import queries
from dashboard.logic import poll_interval

pytestmark = [pytest.mark.db, pytest.mark.data]
PAGE = "dashboard/pages/pipeline_run.py"


def _page(params=None):
    at = AppTest.from_file(PAGE, default_timeout=60)
    for k, v in (params or {}).items():
        at.query_params[k] = v
    return at.run()


def _panes(at):
    return [c.value for c in at.code if c.value.startswith("--- stage")]


@pytest.fixture
def running_run(page_env, settings, test_db):
    """A real open run (runner store and event writer), closed at teardown."""
    conn = connect(settings, "app", test_db, autocommit=True)
    store = PgRunStore(conn)
    batch_run_id, started = store.open_run("training", "manual", "f" * 64, None)
    run_id = make_run_id("training", batch_run_id, started)
    (page_env.paths.run_dir(run_id)).mkdir(parents=True)
    store.set_run_dir(batch_run_id, f"runs/{run_id}/")
    events = EventWriter(PgEventSink(conn), batch_run_id)
    events.stage_start("stage0-ingest", "started")
    yield {"run_id": run_id, "batch_run_id": batch_run_id, "store": store, "events": events}
    store.close_failed(batch_run_id, "stage0-ingest", None, "test fixture closed")
    conn.close()


def test_check1_running_disables_the_button_and_double_request_is_refused(running_run):
    at = _page()
    assert at.button(key="run_project").disabled
    assert any("Open it" in m.value and running_run["run_id"] in m.value for m in at.markdown)
    submit_request(queries.paths().requests_dir, {"kind": "project", "tune": False, "scenario": "steady",
                                                 "pace_seconds": 2})
    with pytest.raises(RequestExists):
        submit_request(queries.paths().requests_dir, {"kind": "project", "tune": False, "scenario": "steady",
                                                     "pace_seconds": 2})


def test_check1b_a_second_click_shows_a_message_not_a_traceback(page_env):
    submit_request(page_env.paths.requests_dir, {"kind": "training", "tune": False, "scenario": "steady",
                                                 "pace_seconds": 0})
    at = _page()
    at.button(key="run_project").click().run()
    assert not at.exception and any(w.value == "a run is already requested" for w in at.warning)


def test_check2_run_project_writes_exactly_one_request(page_env):
    at = _page()
    at.selectbox(key="kind").set_value("project")
    at.selectbox(key="scenario").set_value("data_drift")
    at.checkbox(key="tune").check()
    at.button(key="run_project").click().run()
    files = list(page_env.paths.requests_dir.glob("*.json"))
    assert [f.name for f in files] == ["pending.json"]
    data = json.loads(files[0].read_text())
    assert data == {"kind": "project", "tune": True, "scenario": "data_drift", "pace_seconds": data["pace_seconds"]}
    assert data["pace_seconds"] == at.select_slider(key="pace").value


def test_check3_failed_project_blocks_stages_6_to_8(page_env):
    at = _page({"training": page_env.failed.training.run_id})
    panes = _panes(at)
    assert len(panes) == 9
    stage5 = next(p for p in panes if p.startswith("--- stage5-evaluation_registry"))
    assert "FAILED" in stage5 and "ERROR" in stage5
    for p in panes[6:]:
        assert "BLOCKED (stage5-evaluation_registry failed)" in p and "OUTPUT" not in p
    for p in panes[:5]:
        assert any(state in p.splitlines()[0] for state in ("OK", "WARN")), p.splitlines()[0]


def test_check4_completed_project_panes_and_paths(page_env):
    done = page_env.done
    at = _page({"training": done.training.run_id})
    panes = _panes(at)
    assert len(panes) == 9
    for p in panes:
        assert "\nINPUT\n" in p and "\nOUTPUT\n" in p, p.splitlines()[0]
    for result in (done.training, done.scoring):
        assert path_problems(queries.manifests(result.run_dir), result.run_id) == []


def test_check5_handoff(page_env, settings, test_db):
    done = page_env.done
    assert handoff_problems(queries.manifests(done.training.run_dir)) == []
    with connect(settings, "read", test_db) as conn:
        row = conn.execute("SELECT model_sha256, bundle_sha256, reference_profile_sha256, artifact_dir FROM "
                           "model_versions WHERE stage = 'production'").fetchone()
    hashes = {"model.ubj": row[0], "feature_bundle.json": row[1], "reference_profile.json": row[2]}
    scoring = queries.manifests(done.scoring.run_dir)
    assert handoff_problems(scoring, hashes) == []
    inputs = {i["path"]: i["sha256"] for i in scoring["stage6-batch_scoring"]["inputs"] if i.get("kind") == "file"}
    for name, sha in hashes.items():
        assert inputs[f"{row[3]}/{name}"] == sha


def test_check6_query_parameters_choose_run_and_drawer(page_env, running_run):
    done = page_env.done
    at = _page({"training": done.training.run_id, "stage": "stage2-eda"})
    assert any(s.value == "stage2-eda details" for s in at.subheader)
    assert any(done.training.run_id in m.value for m in at.markdown)
    at = _page()
    assert any(running_run["run_id"] in m.value and "RUNNING" in m.value for m in at.markdown)


def test_check7_new_events_show_then_completion_stops_polling(running_run):
    names = get_stage(0).steps[:3]
    for name in names:
        running_run["events"].step("stage0-ingest", name, "ok", f"fixture step {name}")
    at = _page({"run": running_run["run_id"]})
    pane = next(p for p in _panes(at) if p.startswith("--- stage0-ingest"))
    assert sum(f"fixture step {n}" in pane for n in names) == 3 and "RUNNING" in pane.splitlines()[0]
    running_run["store"].close_completed(running_run["batch_run_id"])
    assert poll_interval("completed") is None
    at = _page({"run": running_run["run_id"]})
    assert any("COMPLETED" in m.value for m in at.markdown)
```

These tests live in `tests/`, so numbers are allowed here.

- [ ] **Step 3: Run**

Run: `uv run pytest tests/dashboard/test_pipeline_run_page.py -v`
Expected: `8 passed` (the session builds `project_runs` first: one training run re-verifying v2.0.0, one simulated month, one failed training; about 2 minutes). Fix the page, not the checks, when one fails.

- [ ] **Step 4: Commit**

```bash
git add tests/conftest.py tests/dashboard/test_pipeline_run_page.py
git commit -q -m "test(dashboard): Pipeline run page acceptance checks 1 to 7 on real runs
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task F6: Dashboard tabs Sales and marketing, ML engineer (`tabs/sales.py`, `tabs/ml.py`, `components/last_training.py`)

**Files:**
- Create: `dashboard/tabs/sales.py`, `dashboard/tabs/ml.py`, `dashboard/components/last_training.py`, `tests/dashboard/test_tabs.py`
- Modify: `dashboard/pages/dashboard.py`

- [ ] **Step 1: Write the failing test `tests/dashboard/test_tabs.py`**

```python
import pytest
from streamlit.testing.v1 import AppTest

from churnguard.core.db import connect

pytestmark = [pytest.mark.db, pytest.mark.data]
PAGE = "dashboard/pages/dashboard.py"


@pytest.fixture
def at(page_env):
    return AppTest.from_file(PAGE, default_timeout=60).run()


def test_page_renders_four_tabs_without_errors(at):
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Sales and marketing", "ML engineer", "EDA and features", "Database"]


def test_sales_numbers_equal_the_views(at, settings, test_db):
    kpi = {m.label: m.value for m in at.metric}
    with connect(settings, "read", test_db) as conn:
        tiers = dict(conn.execute("SELECT risk_tier::text, count(*) FROM v_customer_latest_risk "
                                  "WHERE risk_tier IS NOT NULL GROUP BY 1").fetchall())
        scored = conn.execute("SELECT count(*) FROM v_customer_latest_risk WHERE prediction_id IS NOT NULL").fetchone()[0]
        top = conn.execute("SELECT customer_id FROM v_top_at_risk ORDER BY rank").fetchall()
    assert kpi["Customers scored"] == f"{scored:,}"
    for tier in ("HIGH", "MEDIUM", "LOW", "ONBOARDING"):
        assert kpi[tier] == f"{tiers.get(tier, 0):,}"
    table = next(d.value for d in at.dataframe if "rule_id" in d.value.columns)
    assert table["customer_id"].tolist() == [r[0] for r in top]


def test_ml_tab_shows_the_production_model_from_the_registry(at, settings, test_db):
    with connect(settings, "read", test_db) as conn:
        version, threshold = conn.execute("SELECT version, decision_threshold FROM model_versions "
                                          "WHERE stage = 'production'").fetchone()
    kpi = {m.label: m.value for m in at.metric}
    assert kpi["Production model"] == version and kpi["Threshold"] == f"{threshold:.4f}"
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/dashboard/test_tabs.py -v`
Expected: FAIL, the tab labels assertion fails (the page is still the F1 stub).

- [ ] **Step 3: Write `dashboard/tabs/sales.py`**

```python
"""Sales and marketing tab (RESTRUCTURE_PLAN.md 7.2; the campaign-size and segment panels are cut). Offers are
chosen live from config/offers.yaml; expected loss is labelled an assumption from config."""
import streamlit as st

from churnguard.core.config import load_pipeline_config
from churnguard.core.offers import OfferBook
from churnguard.stages.stage8_reporting.lists import with_offers
from dashboard import layout

TIERS = ("HIGH", "MEDIUM", "LOW", "ONBOARDING")
RISK_SQL = ("SELECT customer_id, churn_probability, risk_tier::text AS risk_tier, shap_top_reasons, as_of_date, "
            "prediction_id FROM v_customer_latest_risk")


def render(db) -> None:
    risk = db.frame(RISK_SQL)
    scored = risk[risk["prediction_id"].notna()]
    if scored.empty:
        st.info("No scoring run yet. Start one from the Pipeline run page.")
        return
    counts = risk["risk_tier"].value_counts()
    cols = st.columns(len(TIERS) + 1)
    cols[0].metric("Customers scored", f"{len(scored):,}")
    for col, tier in zip(cols[1:], TIERS, strict=True):
        col.metric(tier, f"{int(counts.get(tier, 0)):,}")
    st.caption(f"Share HIGH {counts.get('HIGH', 0) / len(scored):.1%}; last scored {scored['as_of_date'].max()}")
    loss = load_pipeline_config().section("stage8-reporting")["expected_loss_eur"]
    book = OfferBook.load()
    st.subheader("Who to call first")
    top = db.frame("SELECT rank, customer_id, churn_probability, risk_tier::text AS risk_tier, shap_top_reasons "
                   "FROM v_top_at_risk ORDER BY rank")
    table = with_offers(top, book, loss)
    st.dataframe(table[["rank", "customer_id", "probability", "tier", "reason_1", "reason_2", "reason_3", "rule_id",
                        "action", "owner", "expected_loss_eur"]], use_container_width=True, hide_index=True,
                 column_config={"probability": st.column_config.NumberColumn(format=layout.PROB_FORMAT),
                                "expected_loss_eur": st.column_config.NumberColumn(format=layout.EUR_FORMAT)})
    st.caption(f"Expected loss = probability x {loss:g} EUR, an assumption from config/pipeline.yaml.")
    st.subheader("New customers")
    onboarding = risk[risk["risk_tier"] == "ONBOARDING"][["customer_id", "as_of_date"]]
    rate = db.one("SELECT avg(churned::int) AS rate, count(*) AS n FROM training_rows WHERE tenure_months = %s", (0,))
    playbook = book.match("ONBOARDING", [])
    st.caption(f"{playbook.rule_id}: {playbook.action}. In the training data, tenure-0 customers churned at "
               f"{rate['rate']:.1%} ({rate['n']:,} rows).")
    st.dataframe(onboarding, use_container_width=True, hide_index=True)
    st.subheader("Trend")
    trend = db.frame("SELECT completed_at, share_high, drift_alert FROM v_churn_trend ORDER BY completed_at")
    st.line_chart(trend, x="completed_at", y="share_high", height=layout.CHART_HEIGHT)
    calls = with_offers(db.frame(RISK_SQL + " WHERE risk_tier IN ('HIGH', 'MEDIUM') ORDER BY churn_probability DESC"),
                        book, loss)
    st.download_button("Download the call list (CSV)", calls.drop(columns=["shap_top_reasons"]).to_csv(index=False),
                       file_name="call_list.csv")
```

- [ ] **Step 4: Write `dashboard/components/last_training.py` and `dashboard/tabs/ml.py`**

`dashboard/components/last_training.py`:
```python
"""Last training panel: the production model's row in model_versions plus its registry files."""
import json

import pandas as pd
import streamlit as st

from dashboard import layout, queries


def render(db) -> None:
    model = db.one("SELECT version, stage::text, trained_at, decision_threshold, threshold_method, medium_floor, "
                   "metrics, gate_results, gates_passed, cost_fn_eur, cost_fp_eur, train_rows, val_rows, test_rows, "
                   "mlflow_run_id, artifact_dir, model_sha256 FROM model_versions WHERE stage = 'production'")
    if model is None:
        st.info("No production model. Promote one: make promote VERSION=<version>.")
        return
    cols = st.columns(layout.MODEL_CARDS)
    cols[0].metric("Production model", model["version"])
    cols[1].metric("Threshold", f"{model['decision_threshold']:.4f}")
    cols[2].metric("Test scoreable recall", f"{model['metrics']['test_scoreable']['recall']:.3f}")
    cols[3].metric("Test scoreable precision", f"{model['metrics']['test_scoreable']['precision']:.3f}")
    st.caption(f"{model['threshold_method']}; medium floor {model['medium_floor']:.4f}; rows "
               f"{model['train_rows']:,} / {model['val_rows']:,} / {model['test_rows']:,}; cost "
               f"{float(model['cost_fn_eur']):g} / {float(model['cost_fp_eur']):g} EUR; trained {model['trained_at']}")
    blocks = {k: v for k, v in model["metrics"].items() if isinstance(v, dict)}
    st.dataframe(pd.DataFrame(blocks).T, use_container_width=True)
    st.json(model["gate_results"], expanded=False)
    shap = queries.paths().base / model["artifact_dir"] / "shap_summary.json"
    if shap.exists():
        top = pd.DataFrame(json.loads(shap.read_text(encoding="utf-8"))["top"]).head(layout.SHAP_TOP)
        st.bar_chart(top, x="feature", y="mean_abs_shap", height=layout.CHART_HEIGHT)
    if model["mlflow_run_id"]:
        st.markdown(f"MLflow run `{model['mlflow_run_id']}`")
```

`dashboard/tabs/ml.py`:
```python
"""ML engineer tab (RESTRUCTURE_PLAN.md 7.3; rollback history is cut)."""
import streamlit as st

from dashboard import layout
from dashboard.components import last_training


def render(db) -> None:
    st.subheader("Last training")
    last_training.render(db)
    st.subheader("Run heartbeat")
    runs = db.frame("SELECT run_dir, run_type::text, status::text, rows_received, rows_quarantined, customers_scored, "
                    "onboarding_count, cooldown_skipped, duration_seconds, started_at FROM batch_runs "
                    "ORDER BY started_at DESC LIMIT %s", (layout.HEARTBEAT_RUNS,))
    st.dataframe(runs, use_container_width=True, hide_index=True)
    st.subheader("Data drift")
    drift = db.frame("SELECT r.run_dir, m.subject, m.value AS psi, m.status::text FROM monitor_results m "
                     "JOIN batch_runs r USING (batch_run_id) WHERE m.monitor = 'data_drift' ORDER BY r.started_at")
    if drift.empty:
        st.info("No monitoring results yet.")
    else:
        st.dataframe(drift.pivot_table(index="subject", columns="run_dir", values="psi"), use_container_width=True)
    st.subheader("Schema and prediction drift")
    st.dataframe(db.frame("SELECT r.run_dir, m.monitor::text, m.subject, m.metric, m.value, m.reference_value, "
                          "m.status::text FROM monitor_results m JOIN batch_runs r USING (batch_run_id) "
                          "WHERE m.monitor IN ('schema_drift', 'prediction_drift') AND m.status <> 'none' "
                          "ORDER BY r.started_at DESC"), use_container_width=True, hide_index=True)
    st.subheader("Performance on delayed labels")
    perf = db.frame('SELECT run_dir, n_labelled, n_churned, recall, "precision", business_cost_eur '
                    "FROM v_cohort_performance ORDER BY as_of_date")
    if perf.empty:
        st.info("Waiting for labels: a cohort is graded 30 days after it is scored.")
    else:
        st.dataframe(perf, use_container_width=True, hide_index=True)
    st.subheader("Registry")
    st.dataframe(db.frame("SELECT version, stage::text, registered_at, promoted_at, archived_at, model_sha256 "
                          "FROM model_versions ORDER BY registered_at"), use_container_width=True, hide_index=True)
    st.dataframe(db.frame("SELECT created_at, message FROM pipeline_events WHERE step = 'registry' "
                          "ORDER BY event_id DESC"), use_container_width=True, hide_index=True)
    st.subheader("Quarantine")
    st.dataframe(db.frame("SELECT batch_run_id::text, row_number, customer_id, failed_checks FROM quarantine_rows "
                          "ORDER BY quarantine_id DESC LIMIT %s", (layout.ROW_LIMIT,)), use_container_width=True)
    st.subheader("Lineage")
    pid = st.text_input("Prediction id", key="lineage_id")
    if pid.strip().isdigit():
        st.json(db.one("SELECT * FROM v_prediction_lineage WHERE prediction_id = %s", (int(pid),)) or {})
```

- [ ] **Step 5: Write `dashboard/pages/dashboard.py`** (tabs EDA and Database arrive in F7; until then their tabs show a caption)

```python
"""Dashboard page: four tabs over the read role (RESTRUCTURE_PLAN.md 7)."""
import streamlit as st

from dashboard import queries
from dashboard.tabs import ml, sales

db = queries.get_db()
st.title("ChurnGuard")
sales_tab, ml_tab, eda_tab, db_tab = st.tabs(["Sales and marketing", "ML engineer", "EDA and features", "Database"])
with sales_tab:
    sales.render(db)
with ml_tab:
    ml.render(db)
with eda_tab:
    st.caption("EDA and features: Task F7.")
with db_tab:
    st.caption("Database: Task F7.")
```

- [ ] **Step 6: Run**

Run: `uv run pytest tests/dashboard -v`
Expected: all pass (`3` tab tests added; the literal test stays green; fix any literal it reports by moving it to `layout.py` or a query parameter).

- [ ] **Step 7: Commit**

```bash
git add dashboard tests/dashboard/test_tabs.py
git commit -q -m "feat(dashboard): Sales and marketing and ML engineer tabs from views and the registry
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task F7: Tabs EDA and features, Database; status strip

**Files:**
- Create: `dashboard/tabs/eda.py`, `dashboard/tabs/database.py`
- Modify: `dashboard/pages/dashboard.py`, `tests/dashboard/test_tabs.py`

- [ ] **Step 1: Append the failing tests to `tests/dashboard/test_tabs.py`**

```python
def test_eda_tab_reads_feature_stats(at, settings, test_db):
    with connect(settings, "read", test_db) as conn:
        n = conn.execute("SELECT count(*) FROM feature_stats").fetchone()[0]
    table = next(d.value for d in at.dataframe if "effect_size" in d.value.columns)
    assert len(table) == n > 0


def test_database_tab_lists_ten_tables_and_six_views(at):
    picker = at.selectbox(key="db_object")
    assert len(picker.options) == 16 and "predictions" in picker.options and "v_top_at_risk" in picker.options
    picker.set_value("batch_runs").run()
    assert not at.exception


def test_status_strip_counts_from_batch_runs(at, settings, test_db):
    with connect(settings, "read", test_db) as conn:
        completed = conn.execute("SELECT count(*) FROM batch_runs WHERE status = 'completed'").fetchone()[0]
    assert any(f"{completed:,} completed runs" in c.value for c in at.caption)
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/dashboard/test_tabs.py -v`
Expected: the three new tests FAIL (no `effect_size` table, no `db_object` picker, no status strip).

- [ ] **Step 3: Write `dashboard/tabs/eda.py`**

```python
"""EDA and features tab (RESTRUCTURE_PLAN.md 7.4) from feature_stats and training_rows of the dataset in use."""
import altair as alt
import streamlit as st

from churnguard.core.config import load_model_config
from dashboard import layout


def render(db) -> None:
    stats = db.frame("SELECT feature, kind, test, statistic, p_value, effect_size_name, effect_size, effect_band, "
                     "decision, decision_reason, narrative FROM feature_stats WHERE dataset_sha256 = "
                     "(SELECT dataset_sha256 FROM feature_stats ORDER BY computed_at DESC LIMIT %s) "
                     "ORDER BY effect_size DESC NULLS LAST", (1,))
    if stats.empty:
        st.info("No EDA yet. Run a training run from the Pipeline run page.")
        return
    st.subheader("Feature decisions")
    st.dataframe(stats, use_container_width=True, hide_index=True)
    rule = load_model_config().section("stage3-feature_engineering")["target_encode_min_cramers_v"]
    st.subheader("Encoding rule")
    cats = stats[stats["effect_size_name"] == "cramers_v"]
    bars = alt.Chart(cats).mark_bar().encode(x="effect_size:Q", y=alt.Y("feature:N", sort="-x"))
    line = alt.Chart(cats.head(1).assign(rule=rule)).mark_rule(strokeDash=list(layout.RULE_DASH)).encode(x="rule:Q")
    st.altair_chart((bars + line).properties(height=layout.CHART_HEIGHT), use_container_width=True)
    st.caption(f"Target-encode when Cramer's V >= {rule:g} (config/model.yaml).")
    st.subheader("Churn rate by tenure segment")
    seg = db.frame("SELECT floor(tenure_months / %s) * %s AS tenure_from, avg(churned::int) AS churn_rate, count(*) AS n "
                   "FROM training_rows WHERE tenure_months IS NOT NULL GROUP BY 1 ORDER BY 1",
                   (layout.TENURE_BUCKET, layout.TENURE_BUCKET))
    st.bar_chart(seg, x="tenure_from", y="churn_rate", height=layout.CHART_HEIGHT)
```

- [ ] **Step 4: Write `dashboard/tabs/database.py`**

```python
"""Database tab (RESTRUCTURE_PLAN.md 7.5): any of the 10 tables or 6 views, read role, row limit, run filter."""
import streamlit as st

from churnguard.core.db import PROJECT_TABLES
from dashboard import layout

VIEWS = ("v_customer_ml_features", "v_customer_latest_risk", "v_top_at_risk", "v_churn_trend",
         "v_cohort_performance", "v_prediction_lineage")


def render(db) -> None:
    objects = sorted(PROJECT_TABLES) + list(VIEWS)
    name = st.selectbox("Table or view", objects, key="db_object")
    limit = st.number_input("Row limit", min_value=1, max_value=layout.ROW_LIMIT_MAX, value=layout.ROW_LIMIT,
                            key="db_limit")
    columns = db.frame("SELECT column_name, data_type FROM information_schema.columns WHERE table_schema = %s "
                       "AND table_name = %s ORDER BY ordinal_position", ("public", name))
    run = None
    if "batch_run_id" in set(columns["column_name"]):
        runs = db.frame("SELECT batch_run_id::text, run_dir FROM batch_runs ORDER BY started_at DESC")
        run = st.selectbox("Run", ["all", *runs["batch_run_id"]], key="db_run")
    where, params = ("", (int(limit),)) if run in (None, "all") else (" WHERE batch_run_id = %s", (run, int(limit)))
    total = db.one(f"SELECT count(*) AS n FROM {name}" + where, params[:-1] or None)["n"]
    st.caption(f"{total:,} rows; showing up to {int(limit):,}")
    st.dataframe(db.frame(f"SELECT * FROM {name}{where} LIMIT %s", params), use_container_width=True)
    st.dataframe(columns, use_container_width=True, hide_index=True)
```

`name` comes only from the fixed `objects` list, so the f-string SQL cannot be injected.

- [ ] **Step 5: Final `dashboard/pages/dashboard.py`** (status strip + four tabs)

```python
"""Dashboard page: status strip and four tabs over the read role (RESTRUCTURE_PLAN.md 7)."""
import streamlit as st

from dashboard import queries
from dashboard.tabs import database, eda, ml, sales

db = queries.get_db()
st.title("ChurnGuard")
strip = db.one("SELECT count(*) FILTER (WHERE status = 'completed') AS completed, "
               "count(*) FILTER (WHERE status = 'failed') AS failed, max(completed_at) AS last FROM batch_runs")
production = db.one("SELECT version FROM model_versions WHERE stage = 'production'")
st.caption(f"{strip['completed']:,} completed runs, {strip['failed']:,} failed; last finished {strip['last']}; "
           f"production model {production['version'] if production else 'none'}")
sales_tab, ml_tab, eda_tab, db_tab = st.tabs(["Sales and marketing", "ML engineer", "EDA and features", "Database"])
with sales_tab:
    sales.render(db)
with ml_tab:
    ml.render(db)
with eda_tab:
    eda.render(db)
with db_tab:
    database.render(db)
```

- [ ] **Step 6: Run**

Run: `uv run pytest tests/dashboard -v && uv run ruff check dashboard`
Expected: all pass; `All checks passed!`.

- [ ] **Step 7: Commit**

```bash
git add dashboard tests/dashboard/test_tabs.py
git commit -q -m "feat(dashboard): EDA and Database tabs and the run status strip
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task F8: App image, compose services, Makefile targets (`make project` end to end)

**Files:**
- Create: `infra/app.Dockerfile`, `.dockerignore`
- Modify: `infra/docker-compose.yml`, `Makefile`, `tests/core/test_infra.py` (new if P1 has none)

- [ ] **Step 1: Write the failing test `tests/core/test_infra.py`**

```python
import re

import yaml

from churnguard.core.paths import REPO_ROOT


def test_compose_services_bind_localhost_only():
    compose = yaml.safe_load((REPO_ROOT / "infra" / "docker-compose.yml").read_text())
    services = compose["services"]
    assert {"watcher", "dashboard", "api"} <= set(services)
    for name, svc in services.items():
        for port in svc.get("ports", []):
            assert str(port).startswith("127.0.0.1:"), (name, port)
    mounts = " ".join(services["watcher"]["volumes"])
    for path in ("./runs:", "./landing:", "./models:", "./data/sim:", "./data/raw:", "./config:", "./tests/golden:"):
        assert path in mounts, path
    assert services["watcher"]["user"] == "${HOST_UID}:${HOST_GID}"


def test_makefile_targets():
    text = (REPO_ROOT / "Makefile").read_text()
    for target in ("up", "watch", "dashboard", "api", "project", "score", "promote", "simulate", "bootstrap",
                   "test-scenarios", "e2e", "readme"):
        assert re.search(rf"^{target}:", text, re.M), target
    assert "--promote-when-none" in text
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/core/test_infra.py -v`
Expected: FAIL, `KeyError: 'services'`-style or missing `watcher`.

- [ ] **Step 3: Write `infra/app.Dockerfile` and `.dockerignore`**

```dockerfile
# One image for the watcher, the dashboard and the API. libgomp1 is needed by xgboost.
FROM python:3.11.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY dashboard ./dashboard
COPY db ./db
RUN uv sync --frozen --no-dev
```

The project installs editable (uv's default), so `core/paths.py` stays at `/app/src/churnguard/core/paths.py` and `REPO_ROOT` is `/app`, where the mounts land. `.dockerignore`:
```
.env
.git
.venv
runs
landing
models
data
mlartifacts
docs
tests
```

- [ ] **Step 4: Append the services to `infra/docker-compose.yml`** (keep P1's `postgres` and `mlflow`; reuse its `x-logging` anchor)

```yaml
  watcher:
    build: {context: ., dockerfile: infra/app.Dockerfile}
    image: churnguard-app:local
    command: ["python", "-m", "churnguard", "watch"]
    user: "${HOST_UID}:${HOST_GID}"
    env_file: [.env]
    environment:
      CHURNGUARD_PG_HOST: postgres
      CHURNGUARD_PG_PORT: "5432"
      MLFLOW_TRACKING_URI: http://mlflow:5000
    volumes:
      - ./runs:/app/runs
      - ./landing:/app/landing
      - ./models:/app/models
      - ./data/sim:/app/data/sim
      - ./data/raw:/app/data/raw:ro
      - ./config:/app/config:ro
      - ./tests/golden:/app/tests/golden:ro
    depends_on:
      postgres: {condition: service_healthy}
    restart: unless-stopped
    logging: *logging
  dashboard:
    image: churnguard-app:local
    command: ["streamlit", "run", "dashboard/app.py", "--server.address", "0.0.0.0", "--server.port", "8501",
              "--server.headless", "true"]
    user: "${HOST_UID}:${HOST_GID}"
    env_file: [.env]
    environment: {CHURNGUARD_PG_HOST: postgres, CHURNGUARD_PG_PORT: "5432"}
    volumes:
      - ./runs:/app/runs:ro
      - ./landing:/app/landing
      - ./models:/app/models:ro
      - ./config:/app/config:ro
    ports: ["127.0.0.1:8501:8501"]
    depends_on: [watcher]
    logging: *logging
  api:
    image: churnguard-app:local
    command: ["python", "-m", "churnguard", "serve-api", "--host", "0.0.0.0", "--port", "8000"]
    user: "${HOST_UID}:${HOST_GID}"
    env_file: [.env]
    environment: {CHURNGUARD_PG_HOST: postgres, CHURNGUARD_PG_PORT: "5432"}
    volumes:
      - ./models:/app/models:ro
      - ./config:/app/config:ro
    ports: ["127.0.0.1:8000:8000"]
    depends_on: [watcher]
    logging: *logging
```

The dashboard mounts `landing/` read-write because it writes `landing/requests/pending.json`. If P1 named the logging anchor differently, use that name. `env_file` lets compose read `.env` itself; no command in this plan opens it.

- [ ] **Step 5: Makefile targets** (add to P1's Makefile; `make help` lists them)

```make
SCENARIO ?= steady

up: ## start postgres, mlflow, watcher, dashboard, api (127.0.0.1 only)
	mkdir -p runs landing/incoming landing/requests landing/rejected landing/processed models/registry data/sim mlartifacts
	$(COMPOSE) up -d --build

watch: ## run the watcher in this terminal (instead of the container)
	$(CG) watch

dashboard: ## Streamlit on 127.0.0.1:8501 from this checkout
	$(UV) run streamlit run dashboard/app.py --server.address 127.0.0.1

api: ## FastAPI on 127.0.0.1:8000 from this checkout
	$(CG) serve-api

project: ## train, promote if none in production, simulate a month, score, monitor, report
	$(CG) run --promote-when-none --scenario $(SCENARIO)

score: ## score one landed file: make score FILE=landing/incoming/customers_2027-01-19.csv
	$(CG) score $(FILE)

promote: ## make promote VERSION=v2.0.0
	$(CG) promote $(VERSION)

simulate: ## next simulated month into landing/incoming: make simulate SCENARIO=data_drift
	$(CG) simulate --scenario $(SCENARIO)

bootstrap: ## first start: stack, migrations, data, Run project
	$(MAKE) up migrate data project

e2e: ## end-to-end test on the running stack (main DB)
	$(UV) run pytest -m e2e -s -v tests/e2e

readme: ## regenerate docs/results/latest.json and the README numbers block from real runs
	$(CG) report-numbers --write
```

Replace P1's `project:` and `up:` recipes with these (P1's `project` ran training only). Keep `test-scenarios` from Task E11.

- [ ] **Step 6: Build and start the stack**

Run:
```bash
uv run pytest tests/core/test_infra.py -v
make up && docker compose --project-directory . --env-file .env -f infra/docker-compose.yml ps
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8501/
curl -s http://127.0.0.1:8000/health
```
Expected: `2 passed`; five services `running` (`postgres` healthy); `200` from Streamlit; `/health` returns 200 JSON with `v2.0.0` (or 503 naming `model` before any promotion).

- [ ] **Step 7: Commit**

```bash
git add infra/app.Dockerfile .dockerignore infra/docker-compose.yml Makefile tests/core/test_infra.py
git commit -q -m "feat(infra): app image with watcher, dashboard and api services; make project end to end
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task F9: End-to-end test on the running stack (acceptance check 8, RESTRUCTURE_PLAN.md 10.3)

**Files:**
- Create: `tests/e2e/test_e2e.py`

- [ ] **Step 1: Write `tests/e2e/test_e2e.py`**

```python
"""The real stack from `make up` on the main database. Run with `make e2e` after `make bootstrap` (a production
model must exist). It presses Run project the way the page does (a request file) and follows the events."""
import time
from datetime import UTC, datetime

import pytest

from churnguard.core.config import load_settings
from churnguard.core.db import connect
from churnguard.core.paths import Paths
from churnguard.core.requests import submit_request

pytestmark = pytest.mark.e2e
REQUEST = {"kind": "project", "tune": False, "scenario": "steady", "pace_seconds": 1}


def _poll(conn, sql, params, timeout, every=0.2):
    end = time.time() + timeout
    while time.time() < end:
        row = conn.execute(sql, params).fetchone()
        if row and row[0] is not None:
            return row
        time.sleep(every)
    raise AssertionError(f"timed out after {timeout} s: {sql}")


def test_run_project_through_the_watcher():
    settings, paths = load_settings(), Paths()
    with connect(settings, "read", settings.pg_db, autocommit=True) as conn:
        assert conn.execute("SELECT count(*) FROM model_versions WHERE stage = 'production'").fetchone()[0] == 1, (
            "run make bootstrap first")
        assert conn.execute("SELECT count(*) FROM batch_runs WHERE status = 'running'").fetchone()[0] == 0
        pressed = datetime.now(UTC)
        submit_request(paths.requests_dir, REQUEST)
        run = _poll(conn, "SELECT batch_run_id::text FROM batch_runs WHERE run_type = 'training' AND started_at >= %s",
                    (pressed,), timeout=10)[0]
        first = _poll(conn, "SELECT created_at FROM pipeline_events WHERE batch_run_id = %s AND kind = 'stage_start' "
                            "AND stage = 'stage0-ingest'", (run,), timeout=10)[0]
        assert (first - pressed).total_seconds() <= 3.0, "stage0 RUNNING must show within 3 s"
        seen, last = 0, 0
        end = time.time() + 900
        while time.time() < end:
            rows = conn.execute("SELECT seq, created_at FROM pipeline_events WHERE batch_run_id = %s AND seq > %s "
                                "ORDER BY seq", (run, last)).fetchall()
            now = datetime.now(UTC)
            for seq, created in rows:
                assert (now - created).total_seconds() <= 2.0 + 1.5, f"event {seq} reached the reader late"
                last, seen = seq, seen + 1
            status = conn.execute("SELECT status::text FROM batch_runs WHERE batch_run_id = %s", (run,)).fetchone()[0]
            if status != "running":
                break
            time.sleep(1.5)
        assert status == "completed" and seen > 9
        scoring = _poll(conn, "SELECT batch_run_id::text, status::text FROM batch_runs WHERE run_type = 'scoring' "
                              "AND started_at > %s AND status <> 'running' ORDER BY started_at LIMIT 1", (pressed,),
                        timeout=300)
        assert scoring[1] == "completed"
        scored = conn.execute("SELECT count(*) FROM predictions WHERE batch_run_id = %s", (scoring[0],)).fetchone()[0]
        drift = conn.execute("SELECT count(*) FROM monitor_results WHERE batch_run_id = %s AND monitor = 'data_drift'",
                             (scoring[0],)).fetchone()[0]
        run_dir = conn.execute("SELECT run_dir FROM batch_runs WHERE batch_run_id = %s", (scoring[0],)).fetchone()[0]
    assert scored > 0 and drift == 18
    for stage in ("stage6-batch_scoring", "stage7-monitoring", "stage8-reporting"):
        assert (paths.base / run_dir / stage / "manifest.json").exists(), stage
    assert not (paths.requests_dir / "pending.json").exists()
```

The latency bound is the design's 2 s plus one poll interval (1.5 s), because this reader polls like the page does. The 3 s start bound needs the watcher's 1 s interval.

- [ ] **Step 2: Run it on the real stack**

Run:
```bash
make bootstrap        # first time only: stack, migrations, data, Run project (promotes v2.0.0 when none)
make e2e
```
Expected: `1 passed` in about 3 to 8 minutes (slow mode, pace 1 s per step). Then open `http://127.0.0.1:8501/pipeline_run`: the run appears with nine panes.

- [ ] **Step 3: Commit**

```bash
git add tests/e2e/test_e2e.py
git commit -q -m "test(e2e): Run project through the watcher on the real stack
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task F10: README numbers generated from real runs

**Files:**
- Create: `src/churnguard/core/results.py`, `tests/core/test_results.py`, `docs/results/latest.json` (generated), `README.md` (rewritten)
- Modify: `src/churnguard/cli.py`

- [ ] **Step 1: Write the failing test `tests/core/test_results.py`**

```python
import json

import pytest

from churnguard.core.paths import REPO_ROOT
from churnguard.core.results import BEGIN, END, collect, render, replace_block


def test_replace_block_is_idempotent():
    text = f"intro\n{BEGIN}\nold\n{END}\noutro\n"
    once = replace_block(text, "new")
    assert once == f"intro\n{BEGIN}\nnew\n{END}\noutro\n" and replace_block(once, "new") == once


def test_readme_block_equals_the_committed_results():
    results = json.loads((REPO_ROOT / "docs" / "results" / "latest.json").read_text())
    readme = (REPO_ROOT / "README.md").read_text()
    block = readme.split(BEGIN, 1)[1].split(END, 1)[0].strip("\n")
    assert block == render(results), "run make readme after a new run"


@pytest.mark.db
@pytest.mark.data
def test_collect_reads_runs_not_literals(project_runs, settings, test_db):
    from churnguard.core.db import connect
    with connect(settings, "read", test_db) as conn:
        results = collect(conn)
        scored = conn.execute("SELECT customers_scored FROM batch_runs WHERE run_type = 'scoring' AND "
                              "status = 'completed' ORDER BY completed_at DESC LIMIT 1").fetchone()[0]
        recall = conn.execute("SELECT metrics->'test_scoreable'->>'recall' FROM model_versions "
                              "WHERE stage = 'production'").fetchone()[0]
    assert results["last_scoring"]["customers_scored"] == scored
    assert results["model"]["test_scoreable"]["recall"] == float(recall)
    assert render(results).count("|") > 0
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/core/test_results.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'churnguard.core.results'`.

- [ ] **Step 3: Write `src/churnguard/core/results.py`**

```python
"""README numbers from real runs only: collect() reads the production model, the dataset, the last scoring run
and the last graded cohort; render() turns that into the README block; `report-numbers --write` saves
docs/results/latest.json and replaces the block between the markers."""
from __future__ import annotations

from collections.abc import Mapping

BEGIN, END = "<!-- results:begin -->", "<!-- results:end -->"


def _one(conn, sql: str) -> dict | None:
    cur = conn.execute(sql)
    row = cur.fetchone()
    return None if row is None else dict(zip([d.name for d in cur.description], row, strict=True))


def collect(conn) -> dict:
    model = _one(conn, "SELECT version, decision_threshold, medium_floor, threshold_method, metrics, train_rows, "
                       "val_rows, test_rows, trained_by_run_id::text FROM model_versions WHERE stage = 'production'")
    if model is None:
        raise RuntimeError("no production model: nothing to report")
    scoring = _one(conn, "SELECT run_dir, as_of_date::text, rows_received, rows_quarantined, customers_scored, "
                         "onboarding_count, high_count, medium_count, low_count, max_psi, max_psi_feature, "
                         "alerts_raised FROM batch_runs WHERE run_type = 'scoring' AND status = 'completed' "
                         "ORDER BY completed_at DESC LIMIT 1")
    cohort = _one(conn, 'SELECT run_dir, n_labelled, n_churned, recall, "precision", business_cost_eur '
                        "FROM v_cohort_performance ORDER BY as_of_date DESC LIMIT 1")
    keep = ("auc_roc", "recall", "precision", "n_samples", "n_churned", "flagged")
    metrics = model["metrics"]
    return {
        "format": "churnguard.results/1",
        "model": {"version": model["version"], "threshold": model["decision_threshold"],
                  "medium_floor": model["medium_floor"], "threshold_method": model["threshold_method"],
                  "rows": {"train": model["train_rows"], "val": model["val_rows"], "test": model["test_rows"]},
                  **{block: {k: metrics[block][k] for k in keep if k in metrics[block]}
                     for block in ("val_scoreable", "test", "test_scoreable") if block in metrics}},
        "last_scoring": None if scoring is None else {k: (float(v) if k == "max_psi" and v is not None else v)
                                                      for k, v in scoring.items()},
        "last_cohort": None if cohort is None else {k: (float(v) if k == "business_cost_eur" else v)
                                                    for k, v in cohort.items()},
    }


def _fmt(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return f"{value:,}" if isinstance(value, int) else str(value)


def render(results: Mapping) -> str:
    m = results["model"]
    lines = ["| Model | Value |", "|---|---|",
             f"| Production version | {m['version']} |", f"| Decision threshold | {_fmt(m['threshold'])} |",
             f"| Rows train / val / test | {_fmt(m['rows']['train'])} / {_fmt(m['rows']['val'])} / "
             f"{_fmt(m['rows']['test'])} |"]
    for block in ("test", "test_scoreable"):
        if block in m:
            b = m[block]
            lines.append(f"| {block} AUC / recall / precision | {_fmt(b.get('auc_roc'))} / {_fmt(b.get('recall'))} / "
                         f"{_fmt(b.get('precision'))} |")
    s = results["last_scoring"]
    if s:
        lines += ["", "| Last scoring run | Value |", "|---|---|", f"| Run | `{s['run_dir']}` (as of {s['as_of_date']}) |",
                  f"| Rows received / quarantined | {_fmt(s['rows_received'])} / {_fmt(s['rows_quarantined'])} |",
                  f"| Scored / onboarding | {_fmt(s['customers_scored'])} / {_fmt(s['onboarding_count'])} |",
                  f"| HIGH / MEDIUM / LOW | {_fmt(s['high_count'])} / {_fmt(s['medium_count'])} / {_fmt(s['low_count'])} |",
                  f"| Max PSI | {_fmt(s['max_psi'])} ({s['max_psi_feature']}) |", f"| Alerts | {_fmt(s['alerts_raised'])} |"]
    c = results["last_cohort"]
    if c:
        lines += ["", "| Last graded cohort (simulated) | Value |", "|---|---|", f"| Cohort | `{c['run_dir']}` |",
                  f"| Labelled / churned | {_fmt(c['n_labelled'])} / {_fmt(c['n_churned'])} |",
                  f"| Recall / precision | {_fmt(c['recall'])} / {_fmt(c['precision'])} |"]
    return "\n".join(lines)


def replace_block(text: str, block: str) -> str:
    head, _, rest = text.partition(BEGIN)
    _, _, tail = rest.partition(END)
    return f"{head}{BEGIN}\n{block}\n{END}{tail}"
```

- [ ] **Step 4: Add `report-numbers` to `src/churnguard/cli.py`**

```python
    rep = sub.add_parser("report-numbers", help="README numbers from real runs")
    rep.add_argument("--write", action="store_true", help="write docs/results/latest.json and the README block")
    rep.add_argument("--database", choices=["main", "test"], default="main")
```
```python
def _cmd_report_numbers(args: argparse.Namespace, out: TextIO, paths: Paths) -> int:
    import json

    from churnguard.core.config import load_settings
    from churnguard.core.db import connect
    from churnguard.core.manifest import to_jsonable
    from churnguard.core.results import collect, render, replace_block
    s = load_settings()
    with connect(s, "read", s.database(args.database)) as conn:
        results = to_jsonable(collect(conn))
    block = render(results)
    print(block, file=out)
    if args.write:
        target = paths.repo / "docs" / "results" / "latest.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        readme = paths.repo / "README.md"
        readme.write_text(replace_block(readme.read_text(encoding="utf-8"), block), encoding="utf-8")
    return 0
```
Branch: `if args.command == "report-numbers": return _cmd_report_numbers(args, out, paths)`.

- [ ] **Step 5: Rewrite `README.md`** (structure below; every number sits between the markers and is generated)

```markdown
# ChurnGuard

Churn prediction with the full MLOps loop, running locally: Postgres, MLflow, a file watcher, Streamlit and a
small FastAPI, all on 127.0.0.1. No cloud, no LLM code.

## What it does
A training run (stages 0 to 5) ingests the e-commerce dataset (deduplicated to one row per customer), cleans it,
explains each feature, engineers features, trains XGBoost, picks a threshold and registers the model. A scoring
run (stages 6 to 8) validates a landed customers file with a Pandera contract, quarantines bad rows, scores the
eligible customers with top-3 SHAP reasons, monitors drift (PSI 0.10 / 0.20), and writes who to call with which
offer. A labels run grades earlier predictions on their 30-day outcome windows.

## Run it
    make bootstrap          # first start: stack, migrations, data, Run project
    open http://127.0.0.1:8501   # Dashboard and Pipeline run pages
    make simulate SCENARIO=data_drift && make score FILE=landing/incoming/<file>
    make test && make test-scenarios && make e2e

## Results (generated by `make readme` from the last real runs; do not edit by hand)
<!-- results:begin -->
<!-- results:end -->

## Honesty notes
- The monitoring months are simulated: the 312 test customers are drawn 3 times under new ids and age month by
  month. Simulated performance shows detection, not real-world accuracy.
- Expected loss is probability x 150 EUR, an assumption from config.
```

- [ ] **Step 6: Generate the numbers from the real stack and run the tests**

Run:
```bash
make readme
uv run pytest tests/core/test_results.py -v
```
Expected: the block prints (production `v2.0.0`, the last scoring run from Task F9); `docs/results/latest.json` and the README block are written; `3 passed`.

- [ ] **Step 7: Commit**

```bash
git add src/churnguard/core/results.py src/churnguard/cli.py tests/core/test_results.py docs/results/latest.json README.md
git commit -q -m "docs: README numbers generated from real runs (make readme)
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task F11: Chunk F verification (P5 and P6 acceptance)

- [ ] **Step 1: Lint, every suite**

Run:
```bash
uv run ruff check . && uv run ruff format --check .
uv run pytest
make test-scenarios
make e2e
```
Expected: `All checks passed!`; pytest green (dashboard literal test included); scenarios `4 passed`; e2e `1 passed`.

- [ ] **Step 2: The real-outputs-only rule, by hand once**

Run: `grep -rnE "random|mock|fake|demo|dummy" dashboard/ ; uv run pytest tests/dashboard/test_no_literals.py -v`
Expected: grep prints nothing; `2 passed`.

- [ ] **Step 3: Nothing row-level is committed**

Run: `git ls-files | grep -E "^(landing|runs|data/sim|data/raw)/|predictions\.csv|\.parquet$" ; git status --short`
Expected: the grep prints nothing; `git status` is clean after the last commit.

- [ ] **Step 4: Dashboard walk-through on the real stack**

Open `http://127.0.0.1:8501`. Expected: the status strip names the real run counts and `v2.0.0`; Sales shows the top 20 with offers; ML engineer shows the registry and drift; EDA shows the feature decisions; Database lists 16 objects. Open `Pipeline run`, press Run project with scenario `data_drift`: stage0 shows RUNNING within 3 s, panes fill step by step, stage 7 ends CRITICAL with the tenure PSI alert.

- [ ] **Step 5: Commit** (only if fixes were needed)

```bash
git add -A src tests dashboard docs README.md
git commit -q -m "chore: chunk F verification fixes
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
