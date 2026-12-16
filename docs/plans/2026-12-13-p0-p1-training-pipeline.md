# ChurnGuard P0 + P1 (skeleton and training stages 0 to 5) Implementation Plan

> **Historical plan (2026-12-13).** Its numbers (2,077 customers, 1,453 / 312 / 312 split, v2.0.0) predate v3.0.0. Since 2026-12-16 the stage 1 family rule keeps 1,471 customers (1,029 / 221 / 221); current numbers are in README.md and docs/results/latest.json.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the v1 tree on branch `restructure-local` with the local ChurnGuard skeleton (uv project, Docker Postgres 16 + MLflow, migrations, the stage runner core, CLI, CI) and the six training stages `stage0-ingest` to `stage5-evaluation_registry`. `make train` must build v2.0.0 on the 2,077 deduplicated customers, and `make test-golden` must reproduce v1.0.0 bit for bit on all 5,630 rows.

**Architecture:** One package `src/churnguard/`. `core/` holds the stage list, runner, manifest, renderer, hashing, config, DB and events. Each stage is a package `stages/stageN_name/` with a `stage.py` entry point `run(ctx)` and helper modules. Every run is one `batch_runs` row and one folder `runs/<run_id>/`, with one subfolder per stage holding the stage files plus `manifest.json`. The terminal block is rendered from the manifest. Postgres holds `training_rows`, `feature_stats`, `batch_runs`, `model_versions`, `pipeline_events` and MLflow's own tables in schema `mlflow`.

**Tech Stack:** Python 3.11 (uv 0.13.7, own venv and `uv.lock`), numpy 2.3.5, pandas 2.3.3, scipy 1.16.3, scikit-learn 1.7.2, xgboost 3.2.0, optuna 4.8.0, mlflow-skinny 3.12.0 (client), pyarrow 22.0.0, openpyxl 3.1.5, PyYAML 6.0.3, psycopg 3.3.5, python-dotenv 1.2.4, pytest 9.0.2, ruff 0.17.7. Docker: `postgres:16.6-alpine`, `ghcr.io/mlflow/mlflow:v3.12.0` plus `psycopg2-binary==2.9.11`.

---

## 0. Read this first (every implementer)

### 0.1 Where things are

| What | Path |
|---|---|
| Repo (work here) | `/home/marco-hanna/Desktop/Gmail/KnowledgeBase/project/churnguard/churnguard/` (branch `restructure-local`) |
| Authoritative design | `../STAGE_PIPELINE_PLAN.md` (wins on conflict), `../RESTRUCTURE_PLAN.md` (section 5 database, 10.1 phases) |
| Engine to port (read only) | `../agentic_rebuild/app/engine/ml/churnguard_ml/` (call it `AGENTIC/` below) |
| v1 code (read only) | tag `v1.0-cloud`, read with `git show v1.0-cloud:<path>` |
| Audit scripts (read only) | `../number_audit_scripts/lib/common.py`, `../number_audit_scripts/out/*.json`, `../NUMBER_AUDIT.md` |
| Reference Python env (read only, for comparing numbers) | `/home/marco-hanna/anaconda3/envs/tst/bin/python` |

All `../` paths are relative to the repo root. Never modify anything outside the repo.

### 0.2 Hard rules

1. Never open, print or `cat` a `.env` file or any secret. `make env` writes `.env`; code reads it through `python-dotenv`. Never put a password in a commit, a log line, a manifest or an event.
2. Never port anything from `AGENTIC/audit/` or anything agentic or LLM related. That folder contains vendored private code that must never be published. Copy only the exact line ranges this plan names.
3. Never touch `/home/marco-hanna/Downloads/starting SAAS/`.
4. Never push. Commit after every task with the message given; every commit message ends with the line `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
5. Plain English in code comments, docstrings and docs. No em dashes anywhere (the v1 narrator strings contain them; replace with a colon when porting).
6. The data file `data/raw/E_Commerce_Dataset.xlsx` is git-ignored (licence CC BY-NC-SA 4.0). It is on disk already. Never commit it or any row-level export.
7. Run everything through uv: `uv run pytest`, `uv run python -m churnguard ...`. Never use the conda env for the project; use it only to compare numbers.
8. A stage may import helper modules from an EARLIER stage (the one that produced the artifact it reads), never from a later one. `core/` imports no stage.

### 0.3 The row-order rule (read before Chunk B and C)

Model results depend on the ROW ORDER of the train split, not only on which rows are in it. The split is made with `train_test_split` on the frame sorted by `customer_id`; its shuffled order is what reproduces the audit (v2.0.0 threshold 0.25968611240386963). Training on the same rows sorted by `customer_id` gives a different model (threshold 0.2878, val AUC 0.9337). `training_rows` stores only the `split` label (no order column, by design). Therefore:

- `core/training_rows.py::ordered_splits()` re-derives the split order by running the same two `train_test_split` calls on the rows sorted by `customer_id`, and asserts the derived labels equal the stored `split` column.
- Stages 3 and 4 always work in that order. The `model_inputs_*.parquet` files preserve it. Nobody sorts a split frame, ever.

### 0.4 Pinned numbers (the tests assert these)

**v2.0.0, seed 42, the 2,077 deduplicated customers** (verified 2026-12-13 with the reference env through the exact port path):

| Quantity | Value |
|---|---|
| raw | 5,630 x 20, 1,856 nulls in 7 columns, 948 churned |
| aliases | 2,924 (Phone 1,231, CC 273, Cash on Delivery 149, Mobile Phone 1,271) |
| families | 2,077 (1,339 of size 2, 738 of size 4); links: 2,815 copy links, 1,447 near links |
| removed | 3,553 (2,815 second half via `+2815`, 738 first half via `1470`); 274 removed rows are exact copies of their kept row |
| exact pairs | 557 on all rows (aliases + quantized), 5 remaining among the kept rows |
| kept | 2,077 rows, 336 churners, max kept CustomerID 52776 |
| nulls kept | 886 cells: tenure 188, hour 186, warehouse 183, coupon 131, order_count 82, day_since 64, hike 52 |
| split | 1,453 / 312 / 312; churners 235 / 51 / 50; tenure-0 rows 272 / 49 / 50; scoreable 1,181 / 263 / 262 (scoreable churners 94 / 25 / 25) |
| EDA (train) | churn 0.16173434273916035; ratio 5.182978723404255 heavy; V complain 0.284078789637671, order_cat 0.20202212329904817, marital 0.17927706139927682; tenure d -1.0095135520311216; listwise correlation sample 825; order_count/coupon_used r 0.7428; max VIF order_count 2.535146216731291; 7 drop candidates |
| imputer medians (train) | tenure 8, warehouse 13, hour 2, hike 14, order_count 1, day_since 3; coupon 0 |
| engineer | complain rates {0: 0.09578544061302682, 1: 0.33007334963325186}; warehouse log median 2.6390573296152584; address IQR cap 9.5 |
| X_train | sha256 of `X.tobytes()` starts `81610685f4579b8a`; 38 inputs |
| scale_pos_weight | 5.182978723404255 |
| threshold | 0.25968611240386963 (`recall_target_and_precision_floor`), medium floor 0.10968611240386963 |
| train AUC | 0.9990077909373581 (gap to val 0.0635: a WARN) |
| val | AUC 0.9355420329051161, recall 0.8823529411764706, precision 0.6, PR AUC 0.7980414745875145, Brier 0.0675040136981669, TP 45 FP 30 FN 6 TN 231, flagged 75, cost 1,350 EUR, legacy cost 60 |
| val scoreable | 263 rows / 25 churners, AUC 0.914453781512605, recall 0.76, precision 0.5428571428571428, flagged 35, flagged share 0.13307984790874525, mean probability 0.13002032041549683 |
| test | AUC 0.914351145038168, recall 0.8, precision 0.547945205479452, PR AUC 0.7456866383725225, Brier 0.07099301030835858, TP 40 FP 33 FN 10 TN 229, flagged 73, cost 1,995 EUR vs 7,500, legacy cost 83 |
| test scoreable | 262 / 25, AUC 0.9083544303797468, recall 0.72, precision 0.5, flagged 36 |
| SHAP top 3 | tenure_months 0.897, complain_risk 0.521, address_per_tenure_ratio 0.485 |
| fairness (test) | Female n 128 recall 0.75 precision 0.5172; Male 184, 0.8333, 0.5682; Divorced 64, 0.7692, 0.625; Married 169, 0.8421, 0.4848; Single 79, 0.7778, 0.5833 |
| model.ubj | byte-deterministic across trainings |

**v1.0.0 golden, all 5,630 rows (`dedupe: keep_all`)**: split 3,940 / 845 / 845 (churners 664 / 142 / 142); medians tenure 9, warehouse 14, hour 3, hike 15, order_count 2, day_since 3; threshold 0.20968244969844818; train AUC 0.9989780550774527; X_train sha256 prefix `85236f63b25a6bf4`; val and test blocks exactly as in `tests/golden/v1.0.0/metrics.json` (val AUC 0.9804559934285657, recall 0.971830985915493, precision 0.6026200873362445; test 0.9901027788351732, 0.9929577464788732, 0.597457627118644); cost at 150/15: val 1,965, test 1,575; SHAP top 3 tenure_months 0.903, address_per_tenure_ratio 0.717, complain_risk 0.482; complain rates {0: 0.11224849982350865, 1: 0.31255645889792233}; warehouse log median 2.70805020110221; address cap 12.0.

### 0.5 Where the design docs conflict, and what this plan does

| # | Conflict | This plan |
|---|---|---|
| 1 | Stage 2 step 5 says correlation is "pairwise complete", but every pinned number (r 0.743 on 825 rows, max VIF 2.54) is v1's listwise method (`correlation.py:47` drops incomplete rows) | Listwise, as v1. `correlation.csv` records `sample_size` |
| 2 | Stage 2 pane and table say "5 drop candidates", but the written step 7 rule includes a categorical half that also flags gender and preferred_login_device | The written rule: 7 drop candidates (5 numeric + 2 categorical), pinned in tests |
| 3 | Stage 5 pane, terminal example and finished layout show `OK`, but the train-val gap 0.0635 is a WARN on seed 42 | Stage 5 ends `WARN` on seed 42 and still registers `staging`; section 8.3's "rule set in P1" is settled as WARN |
| 4 | Master plan's migration grouping (0001 tables, 0002 views, 0003 functions, 0004 roles) cannot hold with append-only migrations when P1 ships only 5 tables | P1 ships `0001_types_and_training_tables.sql`, `0002_insert_only_triggers.sql`, `0003_roles.sql`; later phases append `0004+` (their own tables, views, functions and grants) |
| 5 | Master plan says Postgres is "internal only", but the host CLI needs to reach it | Postgres binds `127.0.0.1:54101` only; MLflow binds `127.0.0.1:5000` |
| 6 | Master plan and the manifest example pin scikit-learn 1.9.1 / pandas 3.1.1, but bit-for-bit v1 parity was proven with scikit-learn 1.7.2 / pandas 2.3.3 / numpy 2.3.5 / scipy 1.16.3 / xgboost 3.2.0 | Pin the audited set |
| 7 | Stage 1 names "the shared Pandera contract", but the master plan schedules Pandera for P2 | P1 ships `core/contract/customers.py` as a plain pandas rule table with the same rules; P2 may wrap it in Pandera |
| 8 | Stage 5 step 9 logs test metrics to MLflow, but the stage 5 step vocabulary has no MLflow step | Logged inside the `finish` step |
| 9 | `training_rows` has no order column, yet training is row-order sensitive | `ordered_splits()` (section 0.3) |
| 10 | Section 9.4 puts the golden 5,630 rows "in the test database", where the deduplicated rows of the same dataset sha256 also live (same primary key) | Three databases: `<db>` (main), `<db>_test` (pytest), `<db>_golden` (golden run only) |
| 11 | Master plan mentions a future v1.2.0 and an outdated G9 remedy line | Ignored here (already on the 10.2 checklist); the next model is v2.0.0 |
| 12 | Master plan's `threshold_method` CHECK lists `min_cost_with_precision_floor`, which cut 2 of section 11 removes | CHECK allows `recall_target_and_precision_floor` and `precision_floor_only` only |
| 13 | `schema_migrations` bookkeeping table is not one of the "10 tables" | It is bookkeeping, like MLflow's tables; documented in the migration runner docstring |

### 0.6 Test markers

| Marker | Needs | Auto-skips when |
|---|---|---|
| (none) | nothing | never |
| `db` | Postgres from `make up`, `.env` | settings missing or Postgres unreachable |
| `data` | `data/raw/E_Commerce_Dataset.xlsx` | file missing (always in CI) |
| `mlflow` | MLflow server on 127.0.0.1:5000 | `/health` unreachable |
| `golden` | db + data | deselected by default (`addopts = -m "not golden"`); run with `make test-golden` |

CI runs `ruff check`, `ruff format --check` and `pytest`; `db`, `data` and `mlflow` tests skip there. Locally, with `make up` done, `make test` runs everything except `golden`.

---

## 1. File map

Files created in this plan (D = deleted from the branch, U = untracked but kept on disk).

```
churnguard/
├── .github/workflows/ci.yml                 ruff + pytest (A14)
├── .gitignore                               rewritten (A1)
├── .env.example                             rewritten (A3)
├── .python-version                          3.11 (A2)
├── LICENSE                                  kept
├── Makefile                                 P0/P1 targets (A14)
├── README.md                                rewritten, short (A14)
├── pyproject.toml, uv.lock                  pinned (A2)
├── config/model.yaml                        mapping + stage0..stage5 sections (A6)
├── data/raw/E_Commerce_Dataset.xlsx         U (ignored, stays on disk)
├── data/history/v1/                         U (ignored): v1 report JSONs and the v1 cleaned CSV moved here (A1)
├── db/migrations/0001_types_and_training_tables.sql, 0002_insert_only_triggers.sql, 0003_roles.sql (A8)
├── docs/plans/2026-12-13-p0-p1-training-pipeline.md   this plan (committed in A1)
├── infra/docker-compose.yml                 postgres + mlflow (A7)
├── infra/mlflow/Dockerfile                  mlflow 3.12.0 + psycopg2-binary (A7)
├── infra/make_env.py                        stdlib `.env` writer (A3)
├── src/churnguard/
│   ├── __init__.py                          __version__ = "2.0.0" (A2)
│   ├── __main__.py, cli.py                  CLI (A13, extended in C11 and C12)
│   ├── core/
│   │   ├── __init__.py
│   │   ├── stages.py                        THE list of 9 stages (A4)
│   │   ├── paths.py, hashing.py             (A5)
│   │   ├── config.py                        settings + model config (A6)
│   │   ├── db.py                            connections, migrations, run store (A8)
│   │   ├── manifest.py                      manifest/2 (A9)
│   │   ├── events.py                        pipeline_events writer (A10)
│   │   ├── render.py                        terminal blocks (A11)
│   │   ├── runner.py                        StageContext, run_training, run_golden (A12, C11)
│   │   ├── training_rows.py                 split, content hash, insert-or-verify, ordered_splits (B2)
│   │   └── contract/__init__.py, customers.py   rule table + scoreable rule (B1)
│   └── stages/
│       ├── __init__.py
│       ├── stage0_ingest/__init__.py, profile.py, stage.py                                  (B3)
│       ├── stage1_data_cleaning/__init__.py, cleaning.py, families.py, reports.py, stage.py (B4-B6)
│       ├── stage2_eda/__init__.py, narrator.py, class_balance.py, numeric.py, categorical.py,
│       │              correlation.py, cohorts.py, drops.py, publish.py, stage.py            (B7-B9)
│       ├── stage3_feature_engineering/__init__.py, imputer.py, engineer.py, preprocessor.py, bundle.py,
│       │              decisions.py, dictionary.py, feature_tests.py, stage.py               (C1-C3)
│       ├── stage4_training/__init__.py, policy.py, explain.py, reference.py, tune.py, tracking.py, stage.py (C4-C8)
│       └── stage5_evaluation_registry/__init__.py, gates.py, evaluate.py, golden.py, registry.py,
│                      model_card.py, stage.py                                               (C9-C10)
└── tests/
    ├── conftest.py, fakes.py                (A8, A12; extended B6)
    ├── core/test_*.py                       (A2-A13, B1-B2)
    ├── db/test_migrations.py, test_run_store.py, test_training_rows_db.py   (A8, B2)
    ├── infra/test_make_env.py               (A3)
    ├── stage0_ingest/ ... stage5_evaluation_registry/   one folder per stage (B, C)
    └── golden/
        ├── v1.0.0/metrics.json, feature_names.json, eda_all_rows.json, config_overrides.yaml   (A1, C11)
        ├── v2.0.0/metrics.json              pinned in C12
        └── test_v1_golden.py                (C11)
```

Deleted in A1 (D): `.github/workflows/keep_alive.yml`, `CHURNGUARD_SPEC.md ` (the name ends with a space), `Dockerfile`, `PROJECT_STRUCTURE.md`, `Phase1_Feature_Reference.pdf`, `batch_scoring.yml`, `churnguard_dashboard.html`, `config/`, `database/`, `models/`, `render.yaml`, `requirements.txt`, `scripts/`, `src/` (all v1 code and reports), `tests/` (v1 tests). Untracked (U): `data/raw/E_Commerce_Dataset.xlsx`, `data/cleaned/ecommerce_churn_clean.csv` (moved to `data/history/v1/`).

Test file names are unique across folders (for example `test_stage1.py`, never two `test_stage.py`), because `pytest` runs with `pythonpath = ["tests"]` and no `__init__.py` in test folders.

---
## Chunk A: P0 skeleton, compose, migrations, core, CLI, CI

Chunk A ends with: the v1 tree gone, `uv sync --frozen` working, `make up` giving healthy Postgres and MLflow, migrations applied to three databases, the core modules tested, `python -m churnguard train` running end to end with stage modules that do not exist yet failing cleanly, and CI green.

### Task A1: Clean the branch, rewrite .gitignore, pin the v1 golden files, commit this plan

**Files:**
- Delete: the v1 tree (list in section 1)
- Untrack (keep on disk): `data/raw/E_Commerce_Dataset.xlsx`, `data/cleaned/ecommerce_churn_clean.csv`
- Create: `.gitignore`, `tests/golden/v1.0.0/metrics.json`, `tests/golden/v1.0.0/feature_names.json`, `tests/golden/v1.0.0/eda_all_rows.json`
- Commit: `docs/plans/2026-12-13-p0-p1-training-pipeline.md` (this file, already on disk)

- [ ] **Step 1: Confirm the starting point**

Run:
```bash
cd /home/marco-hanna/Desktop/Gmail/KnowledgeBase/project/churnguard/churnguard
git branch --show-current && git status --short && git tag --list v1.0-cloud
```
Expected: `restructure-local`, then only `?? docs/` (this plan), then `v1.0-cloud`. Stop if the branch differs or other changes exist.

- [ ] **Step 2: Keep the v1 reports and cleaned CSV on disk, in a path that will be ignored**

```bash
mkdir -p data/history/v1
cp -r src/ml/eda/reports data/history/v1/eda_reports
cp -r src/ml/feature_eng/reports data/history/v1/feature_eng_reports
cp models/artifacts/*.json data/history/v1/
git rm --cached -q data/raw/E_Commerce_Dataset.xlsx data/cleaned/ecommerce_churn_clean.csv
mv data/cleaned/ecommerce_churn_clean.csv data/history/v1/ && rmdir data/cleaned
```

- [ ] **Step 3: Delete the v1 tree from the branch (it stays in history and on tag v1.0-cloud)**

```bash
git rm -r -q .github/workflows/keep_alive.yml "CHURNGUARD_SPEC.md " Dockerfile PROJECT_STRUCTURE.md \
  Phase1_Feature_Reference.pdf batch_scoring.yml churnguard_dashboard.html config database models \
  render.yaml requirements.txt scripts src tests
```

- [ ] **Step 4: Write `.gitignore`**

```gitignore
# Data (licence CC BY-NC-SA 4.0: never committed)
data/raw/
data/cleaned/
data/history/
data/sim/

# Run outputs
runs/
models/registry/
mlartifacts/
landing/

# Secrets
.env
.env.*
!.env.example

# Python and tools
.venv/
__pycache__/
*.pyc
.pytest_cache/
.ruff_cache/
*.egg-info/
build/
dist/
```

- [ ] **Step 5: Pin the v1 golden files**

```bash
mkdir -p tests/golden/v1.0.0
cp ../agentic_rebuild/app/engine/ml/tests/golden/v1.0.0_metrics.json tests/golden/v1.0.0/metrics.json
git show v1.0-cloud:models/artifacts/feature_names.json > tests/golden/v1.0.0/feature_names.json
sha256sum tests/golden/v1.0.0/feature_names.json
python3 -c "import json;d=json.load(open('tests/golden/v1.0.0/metrics.json'));print(d['version'],d['threshold'],d['val']['auc_roc'],d['test']['precision'])"
```
Expected: `0304ffc1fa02f919cc7d7ba1272a24c619d5c9c540e15f43db90e79cd4051058  tests/golden/v1.0.0/feature_names.json` and `v1.0.0 0.20968244969844818 0.9804559934285657 0.597457627118644`. (`metrics.json` holds only metrics; it is not code and not from `audit/`.)

Create `tests/golden/v1.0.0/eda_all_rows.json` with exactly this content (values from `git show v1.0-cloud:src/ml/eda/reports/{summary,correlation,cohorts}.json`; v1 ran EDA on all 5,630 rows after full-file median imputation; cohort labels renamed to this plan's labels):

```json
{
  "source": "v1.0-cloud src/ml/eda/reports summary.json, correlation.json, cohorts.json (all 5,630 rows, imputed)",
  "rows": 5630,
  "class_balance": {"churn_rate": 0.16838365896980462, "imbalance_ratio": 4.938818565400844,
                    "severity": "moderate", "strategy": "algorithmic_weights"},
  "categorical": {
    "gender": {"cramers_v": 0.028778903905673597, "p_value": 0.030820940334890086},
    "city_tier": {"cramers_v": 0.08531875687625065, "p_value": 1.2612000812079956e-09},
    "marital_status": {"cramers_v": 0.1830620931826161, "p_value": 1.073011277910542e-41},
    "preferred_payment_mode": {"cramers_v": 0.09594714329533893, "p_value": 1.4978570960706217e-10},
    "preferred_login_device": {"cramers_v": 0.05057616989336401, "p_value": 0.00014770402399479684},
    "preferred_order_cat": {"cramers_v": 0.22640827733718627, "p_value": 3.119243404287749e-61},
    "complain": {"cramers_v": 0.24966245605686588, "p_value": 2.6644609654641377e-78}
  },
  "numeric": {
    "tenure_months": {"cohens_d": -0.9590154193240189, "p_value": 1.3097213567891966e-181},
    "order_count": {"cohens_d": -0.06424312499111684, "p_value": 0.03050037481644772},
    "day_since_last_order": {"cohens_d": -0.4216162489354482, "p_value": 1.0705551696225017e-41},
    "hour_spend_on_app": {"cohens_d": 0.050281754430674404, "p_value": 0.20945943456720229},
    "number_of_address": {"cohens_d": 0.11749032209244314, "p_value": 0.03049724563723119},
    "number_of_device_registered": {"cohens_d": 0.29008996779840834, "p_value": 3.0541891238508676e-14},
    "coupon_used": {"cohens_d": 0.01983886967288302, "p_value": 0.44912884863515357},
    "cashback_amount": {"cohens_d": -0.4167592899448218, "p_value": 2.518463732518876e-38},
    "order_amount_hike_from_last_year": {"cohens_d": -0.01890357254145189, "p_value": 0.1043907990290318},
    "warehouse_to_home": {"cohens_d": 0.1862610316122834, "p_value": 2.040863948002307e-09},
    "satisfaction_score": {"cohens_d": 0.28341040652572924, "p_value": 3.752038636946386e-15}
  },
  "correlation": {"sample_size": 5630, "strong_pairs": [],
                  "moderate_pairs": [["order_count", "coupon_used", 0.6155]]},
  "vif": {"tenure_months": 1.3489958494558774, "order_count": 1.9008353690566069,
          "day_since_last_order": 1.3029614375707477, "hour_spend_on_app": 1.1691035765973188,
          "number_of_address": 1.1224372712946185, "number_of_device_registered": 1.1409423154325118,
          "coupon_used": 1.677824014623109, "cashback_amount": 1.5024928589725157,
          "order_amount_hike_from_last_year": 1.0141241631994737, "warehouse_to_home": 1.006095498505809,
          "satisfaction_score": 1.0077707743058637},
  "cohorts_tenure": {"0-6": {"count": 2150, "churn_rate": 0.3241860465116279},
                     "6-24": {"count": 3051, "churn_rate": 0.08226810881678139},
                     "24+": {"count": 429, "churn_rate": 0.0}}
}
```

- [ ] **Step 6: Verify what is tracked and what is ignored**

Run:
```bash
git add .gitignore tests/golden docs/plans/2026-12-13-p0-p1-training-pipeline.md
git status --short | grep -v '^D ' ; git ls-files | grep -v '^tests/golden\|^docs/plans'
git check-ignore -v data/raw/E_Commerce_Dataset.xlsx data/history/v1/ecommerce_churn_clean.csv
```
Expected: the added files show as `A`; `git ls-files` (other than golden files and the plan) lists only `.env.example`, `.gitignore`, `LICENSE`, `README.md`; both `check-ignore` lines name a `.gitignore` rule.

- [ ] **Step 7: Commit**

```bash
git commit -q -m "chore: replace the v1 tree with the restructure skeleton start

Delete v1 code, reports and deployment files from this branch (v1 stays on
tag v1.0-cloud), untrack the Kaggle workbook and the v1 cleaned CSV, pin the
v1 golden metrics, feature names and all-rows EDA values, add the P0/P1 plan.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task A2: pyproject, lockfile, package skeleton, ruff and pytest config

**Files:**
- Create: `pyproject.toml`, `.python-version`, `uv.lock`, `src/churnguard/__init__.py`, `src/churnguard/core/__init__.py`, `src/churnguard/stages/__init__.py`
- Test: `tests/core/test_package.py`

- [ ] **Step 1: Write `pyproject.toml`**

```toml
[project]
name = "churnguard"
version = "2.0.0"
description = "Local churn prediction and MLOps pipeline"
readme = "README.md"
license = { file = "LICENSE" }
requires-python = ">=3.11,<3.12"
dependencies = [
    "numpy==2.3.5",
    "pandas==2.3.3",
    "scipy==1.16.3",
    "scikit-learn==1.7.2",
    "xgboost==3.2.0",
    "optuna==4.8.0",
    "mlflow-skinny==3.12.0",
    "pyarrow==22.0.0",
    "openpyxl==3.1.5",
    "pyyaml==6.0.3",
    "psycopg[binary]==3.3.5",
    "python-dotenv==1.2.4",
]

[dependency-groups]
dev = ["pytest==9.0.2", "ruff==0.17.7"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/churnguard"]

[tool.ruff]
line-length = 120
target-version = "py311"
extend-exclude = ["data", "runs", "mlartifacts", "models", "landing"]

[tool.ruff.lint]
select = ["E", "F", "I", "B", "UP"]

[tool.ruff.lint.isort]
known-first-party = ["churnguard", "fakes"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["tests"]
addopts = "-ra -m 'not golden'"
markers = [
    "db: needs Postgres from make up and a .env",
    "data: needs data/raw/E_Commerce_Dataset.xlsx",
    "mlflow: needs the MLflow server on 127.0.0.1:5000",
    "golden: the v1.0.0 parity run (make test-golden)",
]
```

`xgboost==3.2.0` (not `xgboost-cpu`) is the exact build the v1 parity audit used. If you ever switch to `xgboost-cpu`, re-run `make test-golden` first.

- [ ] **Step 2: Write the package skeleton**

`src/churnguard/__init__.py`:
```python
"""ChurnGuard: local churn prediction and MLOps pipeline."""

__version__ = "2.0.0"
```
`src/churnguard/core/__init__.py`:
```python
"""Run machinery shared by every stage: stage list, runner, manifest, renderer, DB, events."""
```
`src/churnguard/stages/__init__.py`:
```python
"""One package per pipeline stage; each has a stage.py with run(ctx)."""
```

- [ ] **Step 3: Write the failing test** `tests/core/test_package.py`

```python
from importlib.metadata import version

import churnguard

# v1 parity was proven bit for bit with exactly these versions (NUMBER_AUDIT.md). A drift here can move
# model numbers in the last digits, so a version change must be a deliberate, golden-tested decision.
PINNED = {
    "numpy": "2.3.5",
    "pandas": "2.3.3",
    "scipy": "1.16.3",
    "scikit-learn": "1.7.2",
    "xgboost": "3.2.0",
    "optuna": "4.8.0",
    "mlflow-skinny": "3.12.0",
    "pyarrow": "22.0.0",
}


def test_package_version():
    assert churnguard.__version__ == "2.0.0"


def test_ml_stack_matches_the_audited_versions():
    assert {name: version(name) for name in PINNED} == PINNED
```

- [ ] **Step 4: Create the venv and lockfile, run the test**

Run:
```bash
uv python pin 3.11
uv lock && uv sync
uv run pytest tests/core/test_package.py -v
```
If uv cannot find Python 3.11, use `UV_PYTHON=$HOME/.local/bin/python3.11 uv sync`. Expected: `2 passed`.

- [ ] **Step 5: Lint**

Run: `uv run ruff check . && uv run ruff format --check .`
Expected: `All checks passed!` and `... files already formatted` (run `uv run ruff format .` once if needed).

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml .python-version uv.lock src tests/core/test_package.py
git commit -q -m "build: uv project with pinned audited ML stack

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task A3: `make env` writer and `.env.example`

**Files:**
- Create: `infra/make_env.py`, `.env.example` (rewrite)
- Test: `tests/infra/test_make_env.py`

- [ ] **Step 1: Write the failing test** `tests/infra/test_make_env.py`

```python
import importlib.util
import re
import stat
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("make_env", REPO_ROOT / "infra" / "make_env.py")
make_env = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(make_env)


def test_writes_every_key_once_with_random_secrets(tmp_path):
    target = tmp_path / "env_file"
    added = make_env.write_env(target, uid=1000, gid=1000)
    assert added == list(make_env.DEFAULTS)
    values = make_env.read_keys(target)
    for key in make_env.SECRET_KEYS:
        assert re.fullmatch(r"[0-9a-f]{48}", values[key])
    assert len({values[k] for k in make_env.SECRET_KEYS}) == 3
    assert values["CHURNGUARD_PG_PORT"] == "54101"
    assert values["HOST_UID"] == "1000"
    assert stat.S_IMODE(target.stat().st_mode) == 0o600


def test_never_overwrites_existing_values(tmp_path):
    target = tmp_path / "env_file"
    target.write_text("POSTGRES_DB=mine\n")
    make_env.write_env(target, uid=1, gid=1)
    first = target.read_text()
    assert make_env.read_keys(target)["POSTGRES_DB"] == "mine"
    assert make_env.write_env(target, uid=1, gid=1) == []
    assert target.read_text() == first


def test_example_file_lists_the_same_keys():
    example = make_env.read_keys(REPO_ROOT / ".env.example")
    assert list(example) == list(make_env.DEFAULTS)
```

Run: `uv run pytest tests/infra -v`
Expected: FAIL with `FileNotFoundError` for `infra/make_env.py`.

- [ ] **Step 2: Write `infra/make_env.py`**

```python
"""Write .env with random passwords. Standard library only, so `make env` runs before `uv sync`.

Never overwrites a key that is already set and never prints a value.
"""

from __future__ import annotations

import os
import secrets
import sys
from pathlib import Path

DEFAULTS: dict[str, str] = {
    "POSTGRES_USER": "churnguard_admin",
    "POSTGRES_PASSWORD": "",
    "POSTGRES_DB": "churnguard",
    "CHURNGUARD_APP_PASSWORD": "",
    "CHURNGUARD_READ_PASSWORD": "",
    "CHURNGUARD_PG_HOST": "127.0.0.1",
    "CHURNGUARD_PG_PORT": "54101",
    "MLFLOW_TRACKING_URI": "http://127.0.0.1:5000",
    "HOST_UID": "",
    "HOST_GID": "",
}
SECRET_KEYS = ("POSTGRES_PASSWORD", "CHURNGUARD_APP_PASSWORD", "CHURNGUARD_READ_PASSWORD")


def read_keys(path: Path) -> dict[str, str]:
    """KEY=VALUE pairs in file order; comments and blank lines ignored."""
    out: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        out[key.strip()] = value.strip()
    return out


def write_env(path: Path, uid: int | None = None, gid: int | None = None) -> list[str]:
    """Append every missing key; return the keys added (values are never returned or printed)."""
    path = Path(path)
    existing = read_keys(path) if path.exists() else {}
    ids = {"HOST_UID": str(os.getuid() if uid is None else uid), "HOST_GID": str(os.getgid() if gid is None else gid)}
    added, lines = [], []
    for key, default in DEFAULTS.items():
        if key in existing:
            continue
        value = secrets.token_hex(24) if key in SECRET_KEYS else ids.get(key, default)
        lines.append(f"{key}={value}")
        added.append(key)
    if lines:
        prefix = ""
        if path.exists() and path.read_text(encoding="utf-8") and not path.read_text(encoding="utf-8").endswith("\n"):
            prefix = "\n"
        with path.open("a", encoding="utf-8") as fh:
            fh.write(prefix + "\n".join(lines) + "\n")
    path.chmod(0o600)
    return added


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    target = Path(argv[0]) if argv else Path(__file__).resolve().parents[1] / ".env"
    added = write_env(target)
    if added:
        print(f"{target.name}: added {len(added)} keys ({', '.join(added)}); values are not printed")
    else:
        print(f"{target.name}: complete, nothing added")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 3: Rewrite `.env.example`**

```
# Written for real by `make env` (random passwords). Never commit .env.
POSTGRES_USER=churnguard_admin
POSTGRES_PASSWORD=change-me
POSTGRES_DB=churnguard
CHURNGUARD_APP_PASSWORD=change-me
CHURNGUARD_READ_PASSWORD=change-me
CHURNGUARD_PG_HOST=127.0.0.1
CHURNGUARD_PG_PORT=54101
MLFLOW_TRACKING_URI=http://127.0.0.1:5000
HOST_UID=1000
HOST_GID=1000
```

- [ ] **Step 4: Create the real `.env` (do not open it) and commit**

Run: `uv run pytest tests/infra -v && python3 infra/make_env.py && python3 infra/make_env.py`
Expected: `3 passed`; then `.env: added 10 keys (POSTGRES_USER, ..., HOST_GID); values are not printed`; then `.env: complete, nothing added`.

```bash
git add infra/make_env.py .env.example tests/infra/test_make_env.py
git commit -q -m "feat: make env writes .env with random passwords

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task A4: `core/stages.py`, THE list of the nine stages

**Files:**
- Create: `src/churnguard/core/stages.py`
- Test: `tests/core/test_stages.py`

- [ ] **Step 1: Write the failing test** `tests/core/test_stages.py`

```python
import re
from pathlib import Path

import pytest

from churnguard.core.stages import (
    NO_STAGE_STEPS,
    RUN_KINDS,
    STAGE_NAMES,
    STAGES,
    all_step_names,
    get_stage,
    stages_for,
)

# STAGE_PIPELINE_PLAN.md section 6.2, verbatim.
EXPECTED_STEPS = {
    "stage0-ingest": ["check_file", "sha256", "read_sheet", "profile", "write"],
    "stage1-data_cleaning": ["schema", "inspect", "dedupe_id", "aliases", "clip", "reject", "canonical",
                             "validate", "families", "dedupe_families", "split", "load"],
    "stage2-eda": ["sanity", "class_balance", "numeric_tests", "categorical_tests", "correlation_vif",
                   "cohorts", "drop_candidates", "publish"],
    "stage3-feature_engineering": ["decide", "impute_fit", "engineer_fit", "transform", "preprocess_fit",
                                   "check_inputs", "test_features", "save_bundle", "publish"],
    "stage4-training": ["scale_pos_weight", "hyperparameters", "fit", "predict", "threshold",
                        "threshold_curve", "medium_floor", "val_metrics", "shap_global", "reference_profile",
                        "mlflow_log"],
    "stage5-evaluation_registry": ["gates", "test_once", "cost", "fairness", "golden_check", "registry_copy",
                                   "register", "model_card", "finish"],
    "stage6-batch_scoring": ["land", "validate", "quarantine", "load", "select_model", "eligibility", "score",
                             "write"],
    "stage7-monitoring": ["drift_data", "drift_schema", "drift_prediction", "alert", "land_outcomes",
                          "validate_outcomes", "labels", "performance"],
    "stage8-reporting": ["top20", "offers", "call_list", "campaign_sizes", "onboarding_list", "run_report",
                         "finish"],
}


def test_nine_stages_in_order():
    assert [s.number for s in STAGES] == list(range(9))
    assert STAGE_NAMES == tuple(EXPECTED_STEPS)


def test_names_follow_the_folder_rule():
    for s in STAGES:
        assert re.fullmatch(r"stage\d-[a-z_]+", s.name)
        assert s.package == s.name.replace("-", "_")
        assert s.short == f"stage{s.number}"


def test_step_vocabulary_matches_the_design():
    assert {s.name: list(s.steps) for s in STAGES} == EXPECTED_STEPS
    assert NO_STAGE_STEPS == ("reap", "registry")


def test_next_stage_chain():
    assert [s.next_stage for s in STAGES] == [*STAGE_NAMES[1:], None]


def test_get_stage_accepts_every_spelling():
    for ref in (3, "3", "stage3", "stage3-feature_engineering"):
        assert get_stage(ref).name == "stage3-feature_engineering"
    for bad in ("stage9", "feature_engineering", 12):
        with pytest.raises(KeyError):
            get_stage(bad)


def test_run_kinds():
    assert [s.number for s in stages_for("training")] == [0, 1, 2, 3, 4, 5]
    assert [s.number for s in stages_for("scoring")] == [6, 7, 8]
    assert [s.number for s in stages_for("labels")] == [7, 8]
    for kind, numbers in RUN_KINDS.items():
        assert all(kind in STAGES[n].run_kinds for n in numbers)
    with pytest.raises(KeyError):
        stages_for("nightly")


def test_all_step_names_includes_the_no_stage_steps():
    names = all_step_names()
    assert {"reap", "registry", "dedupe_families", "mlflow_log"} <= names


def test_every_stage_package_on_disk_is_a_known_stage():
    stages_dir = Path(__file__).resolve().parents[2] / "src" / "churnguard" / "stages"
    known = {s.package for s in STAGES}
    for folder in stages_dir.iterdir():
        if folder.is_dir() and folder.name.startswith("stage"):
            assert folder.name in known
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/core/test_stages.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'churnguard.core.stages'`.

- [ ] **Step 3: Write `src/churnguard/core/stages.py`**

```python
"""THE list of the nine ChurnGuard stages (STAGE_PIPELINE_PLAN.md sections 2.1, 4 and 6.2).

The runner, the CLI, the terminal renderer and the migration test read this module. A stage has two
spellings: the hyphen form (run folders, YAML keys, pipeline_events.stage, block headers) and the
underscore form (Python package and test folder only).
"""

from __future__ import annotations

from dataclasses import dataclass

RUN_KINDS: dict[str, tuple[int, ...]] = {
    "training": (0, 1, 2, 3, 4, 5),
    "scoring": (6, 7, 8),
    "labels": (7, 8),
}
NO_STAGE_STEPS: tuple[str, ...] = ("reap", "registry")


@dataclass(frozen=True)
class StageSpec:
    number: int
    name: str
    config_files: tuple[str, ...]
    run_kinds: tuple[str, ...]
    reads: tuple[str, ...]
    steps: tuple[str, ...]
    writes: tuple[str, ...]  # files in the stage folder besides manifest.json (optional files not listed)
    db_writes: tuple[str, ...]
    next_stage: str | None

    @property
    def package(self) -> str:
        return self.name.replace("-", "_")

    @property
    def short(self) -> str:
        return self.name.split("-", 1)[0]


_MODEL = ("config/model.yaml",)
_PIPELINE = ("config/pipeline.yaml",)

STAGES: tuple[StageSpec, ...] = (
    StageSpec(
        0, "stage0-ingest", _MODEL, ("training",),
        reads=("data/raw/E_Commerce_Dataset.xlsx",),
        steps=("check_file", "sha256", "read_sheet", "profile", "write"),
        writes=("raw.parquet", "raw_profile.json"),
        db_writes=(),
        next_stage="stage1-data_cleaning",
    ),
    StageSpec(
        1, "stage1-data_cleaning", _MODEL, ("training",),
        reads=("stage0-ingest/raw.parquet",),
        steps=("schema", "inspect", "dedupe_id", "aliases", "clip", "reject", "canonical", "validate",
               "families", "dedupe_families", "split", "load"),
        writes=("clean.parquet", "cleaning_report.json", "cleaning_steps.csv", "duplicate_families.csv",
                "split_summary.csv"),
        db_writes=("training_rows",),
        next_stage="stage2-eda",
    ),
    StageSpec(
        2, "stage2-eda", _MODEL, ("training",),
        reads=("training_rows (split = train)",),
        steps=("sanity", "class_balance", "numeric_tests", "categorical_tests", "correlation_vif", "cohorts",
               "drop_candidates", "publish"),
        writes=("class_balance.json", "numeric_tests.csv", "categorical_tests.csv", "category_churn_rates.csv",
                "correlation_matrix.csv", "vif.csv", "cohorts.csv", "drop_candidates.csv"),
        db_writes=("feature_stats",),
        next_stage="stage3-feature_engineering",
    ),
    StageSpec(
        3, "stage3-feature_engineering", _MODEL, ("training",),
        reads=("training_rows (all splits)", "stage2-eda/categorical_tests.csv", "stage2-eda/numeric_tests.csv",
               "stage2-eda/drop_candidates.csv", "stage2-eda/cohorts.csv"),
        steps=("decide", "impute_fit", "engineer_fit", "transform", "preprocess_fit", "check_inputs",
               "test_features", "save_bundle", "publish"),
        writes=("decisions.csv", "feature_dictionary.csv", "fitted_transforms.json", "feature_bundle.json",
                "feature_set.json", "engineered_train.parquet", "engineered_val.parquet", "engineered_test.parquet",
                "model_inputs_train.parquet", "model_inputs_val.parquet", "model_inputs_test.parquet",
                "engineered_feature_tests.csv"),
        db_writes=("feature_stats",),
        next_stage="stage4-training",
    ),
    StageSpec(
        4, "stage4-training", _MODEL, ("training",),
        reads=("stage3-feature_engineering/model_inputs_train.parquet",
               "stage3-feature_engineering/model_inputs_val.parquet", "stage3-feature_engineering/feature_set.json",
               "stage3-feature_engineering/feature_bundle.json", "training_rows (train, val)"),
        steps=("scale_pos_weight", "hyperparameters", "fit", "predict", "threshold", "threshold_curve",
               "medium_floor", "val_metrics", "shap_global", "reference_profile", "mlflow_log"),
        writes=("model.ubj", "params.json", "thresholds.json", "threshold_curve.csv", "val_predictions.parquet",
                "train_val_metrics.json", "shap_summary.json", "reference_profile.json", "mlflow_run.json"),
        db_writes=(),
        next_stage="stage5-evaluation_registry",
    ),
    StageSpec(
        5, "stage5-evaluation_registry", _MODEL, ("training",),
        reads=("stage4-training/ (all files)", "stage3-feature_engineering/model_inputs_test.parquet",
               "stage3-feature_engineering/feature_bundle.json", "training_rows (test)",
               "stage1-data_cleaning/cleaning_report.json", "model_versions"),
        steps=("gates", "test_once", "cost", "fairness", "golden_check", "registry_copy", "register",
               "model_card", "finish"),
        writes=("gate_results.json", "test_predictions.parquet", "test_metrics.json", "cost_report.csv",
                "fairness.csv", "golden_check.json", "model_card.md"),
        db_writes=("model_versions", "pipeline_events"),
        next_stage="stage6-batch_scoring",
    ),
    StageSpec(
        6, "stage6-batch_scoring", _PIPELINE, ("scoring",),
        reads=("landing/incoming/customers_<as_of>.csv", "model_versions (production)", "models/registry/vX.Y.Z/"),
        steps=("land", "validate", "quarantine", "load", "select_model", "eligibility", "score", "write"),
        writes=("landing_receipt.json", "contract_report.json", "quarantine_rows.csv", "load_summary.json",
                "eligibility.json", "model_used.json", "predictions.csv", "score_summary.json"),
        db_writes=("batch_runs", "quarantine_rows", "customers", "predictions"),
        next_stage="stage7-monitoring",
    ),
    StageSpec(
        7, "stage7-monitoring", _PIPELINE, ("scoring", "labels"),
        reads=("predictions (this run)", "customers", "quarantine_rows", "stage6-batch_scoring/contract_report.json",
               "reference_profile.json (registry)", "landing/incoming/outcomes_<as_of>.csv (labels runs)"),
        steps=("drift_data", "drift_schema", "drift_prediction", "alert", "land_outcomes", "validate_outcomes",
               "labels", "performance"),
        writes=("data_drift.csv", "schema_drift.csv", "prediction_drift.json", "alerts.json"),
        db_writes=("monitor_results", "batch_runs", "customer_outcomes", "customers"),
        next_stage="stage8-reporting",
    ),
    StageSpec(
        8, "stage8-reporting", ("config/pipeline.yaml", "config/offers.yaml"), ("scoring", "labels"),
        reads=("v_customer_latest_risk", "v_top_at_risk", "v_churn_trend", "v_cohort_performance",
               "stage7-monitoring/alerts.json", "config/offers.yaml"),
        steps=("top20", "offers", "call_list", "campaign_sizes", "onboarding_list", "run_report", "finish"),
        writes=("top20_at_risk.csv", "call_list.csv", "campaign_sizes.csv", "onboarding_list.csv", "run_report.md"),
        db_writes=("batch_runs",),
        next_stage=None,
    ),
)

STAGE_NAMES: tuple[str, ...] = tuple(s.name for s in STAGES)


def get_stage(ref: int | str) -> StageSpec:
    """Accept 3, "3", "stage3" or "stage3-feature_engineering"."""
    text = str(ref).strip()
    for spec in STAGES:
        if text in (str(spec.number), spec.short, spec.name):
            return spec
    raise KeyError(f"unknown stage {ref!r}; use a number 0-8, stageN or the full name such as stage1-data_cleaning")


def stages_for(kind: str) -> tuple[StageSpec, ...]:
    if kind not in RUN_KINDS:
        raise KeyError(f"unknown run kind {kind!r}; one of {sorted(RUN_KINDS)}")
    return tuple(STAGES[n] for n in RUN_KINDS[kind])


def all_step_names() -> set[str]:
    return {step for spec in STAGES for step in spec.steps} | set(NO_STAGE_STEPS)
```

- [ ] **Step 4: Run the test**

Run: `uv run pytest tests/core/test_stages.py -v`
Expected: `8 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/churnguard/core/stages.py tests/core/test_stages.py
git commit -q -m "feat(core): the one list of the nine stages

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task A5: `core/paths.py` and `core/hashing.py`

**Files:**
- Create: `src/churnguard/core/paths.py`, `src/churnguard/core/hashing.py`
- Test: `tests/core/test_paths.py`, `tests/core/test_hashing.py`

- [ ] **Step 1: Write the failing tests**

`tests/core/test_paths.py`:
```python
from datetime import UTC, datetime, timedelta, timezone

import pytest

from churnguard.core.paths import REPO_ROOT, Paths, make_run_id


def test_repo_root_is_the_project():
    assert (REPO_ROOT / "pyproject.toml").is_file()
    assert (REPO_ROOT / "src" / "churnguard").is_dir()


def test_make_run_id_uses_utc_and_the_first_8_chars():
    when = datetime(2026, 12, 20, 11, 15, 0, tzinfo=timezone(timedelta(hours=1)))
    run_id = make_run_id("training", "3f9a2c1d-5d1b-4f0e-9a43-0c2b8e61d7aa", when)
    assert run_id == "20261220-101500_training_3f9a2c1d"


def test_make_run_id_rejects_naive_time_and_unknown_kind():
    with pytest.raises(ValueError):
        make_run_id("training", "3f9a2c1d-5d1b-4f0e-9a43-0c2b8e61d7aa", datetime(2026, 12, 20))
    with pytest.raises(ValueError):
        make_run_id("nightly", "3f9a2c1d-5d1b-4f0e-9a43-0c2b8e61d7aa", datetime(2026, 12, 20, tzinfo=UTC))


def test_work_folder_moves_only_run_outputs(tmp_path):
    p = Paths(work=tmp_path)
    assert p.runs_dir == tmp_path / "runs"
    assert p.registry_dir == tmp_path / "models" / "registry"
    assert p.mlartifacts_dir == tmp_path / "mlartifacts"
    assert p.model_config == REPO_ROOT / "config" / "model.yaml"
    assert p.golden_dir == REPO_ROOT / "tests" / "golden"
    assert p.migrations_dir == REPO_ROOT / "db" / "migrations"
    assert p.stage_dir("r1", "stage0-ingest") == tmp_path / "runs" / "r1" / "stage0-ingest"


def test_rel_prefers_the_work_base_then_the_repo(tmp_path):
    p = Paths(work=tmp_path)
    assert p.rel(tmp_path / "runs" / "r1") == "runs/r1"
    assert p.rel(REPO_ROOT / "config" / "model.yaml") == "config/model.yaml"
    assert Paths().rel(REPO_ROOT / "models" / "registry" / "v2.0.0") == "models/registry/v2.0.0"
```

`tests/core/test_hashing.py`:
```python
import math

import numpy as np
import pandas as pd

from churnguard.core.hashing import (
    canonical_json,
    code_sha256,
    feature_set_sha256,
    format_cell,
    rows_sha256,
    sha256_bytes,
    sha256_file,
    sha256_json,
    sha256_text,
)

ABC = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_sha256_helpers_agree(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"abc")
    assert sha256_bytes(b"abc") == sha256_text("abc") == sha256_file(f) == ABC


def test_canonical_json_is_key_order_independent():
    assert canonical_json({"b": 1, "a": [1, 2]}) == '{"a":[1,2],"b":1}'
    assert sha256_json({"b": 1, "a": 2}) == sha256_json({"a": 2, "b": 1})


def test_feature_set_sha256_is_newline_joined_names():
    assert feature_set_sha256(["a", "b"]) == sha256_text("a\nb")


def test_format_cell_rules():
    assert format_cell(None) == ""
    assert format_cell(float("nan")) == ""
    assert format_cell(pd.NA) == ""
    assert format_cell(True) == "1" and format_cell(np.bool_(False)) == "0"
    assert format_cell(np.int64(7)) == "7"
    assert format_cell(235.91) == "235.91"
    assert format_cell(np.float64(0.1) * 3) == repr(0.1 * 3)
    assert format_cell("Mobile Phone") == "Mobile Phone"


def test_rows_sha256_depends_on_values_and_order_not_on_extra_columns():
    a = pd.DataFrame({"id": [1, 2], "x": [1.5, math.nan], "extra": ["p", "q"]})
    b = pd.DataFrame({"id": [1, 2], "x": [1.5, None]})
    assert rows_sha256(a, ["id", "x"]) == rows_sha256(b, ["id", "x"])
    assert rows_sha256(a, ["id", "x"]) != rows_sha256(a.iloc[::-1], ["id", "x"])
    assert rows_sha256(a, ["id", "x"]) != rows_sha256(a, ["x", "id"])


def test_code_sha256_changes_when_a_source_file_changes(tmp_path):
    pkg = tmp_path / "pkg"
    (pkg / "__pycache__").mkdir(parents=True)
    (pkg / "a.py").write_text("x = 1\n")
    (pkg / "__pycache__" / "a.cpython-311.pyc").write_bytes(b"junk")
    first = code_sha256(pkg)
    (pkg / "__pycache__" / "a.cpython-311.pyc").write_bytes(b"other junk")
    assert code_sha256(pkg) == first
    (pkg / "a.py").write_text("x = 2\n")
    assert code_sha256(pkg) != first
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/core/test_paths.py tests/core/test_hashing.py -v`
Expected: FAIL with `ModuleNotFoundError` for `churnguard.core.paths` and `churnguard.core.hashing`.

- [ ] **Step 3: Write `src/churnguard/core/paths.py`**

```python
"""Repo paths, the work folder for run outputs, and the run id rule (STAGE_PIPELINE_PLAN.md 2.2)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from churnguard.core.stages import RUN_KINDS

REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Paths:
    """`repo` holds code, config, golden files and the raw data. `work` holds what runs write (runs/,
    models/registry/, mlartifacts/); it defaults to the repo, and tests point it at a temporary folder."""

    repo: Path = REPO_ROOT
    work: Path | None = None

    @property
    def base(self) -> Path:
        return self.work if self.work is not None else self.repo

    @property
    def config_dir(self) -> Path:
        return self.repo / "config"

    @property
    def model_config(self) -> Path:
        return self.config_dir / "model.yaml"

    @property
    def migrations_dir(self) -> Path:
        return self.repo / "db" / "migrations"

    @property
    def golden_dir(self) -> Path:
        return self.repo / "tests" / "golden"

    @property
    def runs_dir(self) -> Path:
        return self.base / "runs"

    @property
    def registry_dir(self) -> Path:
        return self.base / "models" / "registry"

    @property
    def mlartifacts_dir(self) -> Path:
        return self.base / "mlartifacts"

    def run_dir(self, run_id: str) -> Path:
        return self.runs_dir / run_id

    def stage_dir(self, run_id: str, stage_name: str) -> Path:
        return self.run_dir(run_id) / stage_name

    def rel(self, path: Path) -> str:
        """Path as manifests write it: relative to the work base, else to the repo, else absolute."""
        resolved = Path(path).resolve()
        for root in (self.base, self.repo):
            try:
                return resolved.relative_to(Path(root).resolve()).as_posix()
            except ValueError:
                continue
        return resolved.as_posix()


def make_run_id(kind: str, batch_run_id: str, when: datetime) -> str:
    """`<UTC yyyymmdd-hhmmss>_<kind>_<first 8 chars of batch_run_id>`."""
    if kind not in RUN_KINDS:
        raise ValueError(f"unknown run kind {kind!r}")
    if when.tzinfo is None:
        raise ValueError("run ids use UTC: pass a timezone-aware datetime")
    return f"{when.astimezone(UTC):%Y%m%d-%H%M%S}_{kind}_{str(batch_run_id)[:8]}"
```

- [ ] **Step 4: Write `src/churnguard/core/hashing.py`**

```python
"""sha256 helpers: files, canonical JSON, ordered feature names, row content and code bytes."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def canonical_json(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_json(obj: object) -> str:
    return sha256_text(canonical_json(obj))


def feature_set_sha256(names: Sequence[str]) -> str:
    """Hash of the ordered model input names (v1's feature_set_hash rule)."""
    return sha256_text("\n".join(names))


def format_cell(value: object) -> str:
    """One cell as hashed: NULL/NaN empty, bool 1/0, int as digits, float with repr."""
    if value is None or value is pd.NA:
        return ""
    if isinstance(value, bool | np.bool_):
        return "1" if value else "0"
    if isinstance(value, int | np.integer):
        return str(int(value))
    if isinstance(value, float | np.floating):
        return "" if math.isnan(float(value)) else repr(float(value))
    return str(value)


def rows_sha256(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    """sha256 of a header line plus one tab-joined line per row, in the frame's row order."""
    cols = list(columns)
    lines = ["\t".join(cols)]
    for row in frame[cols].itertuples(index=False, name=None):
        lines.append("\t".join(format_cell(v) for v in row))
    return sha256_text("\n".join(lines))


def code_sha256(package_dir: Path) -> str:
    """Hash of every .py file under package_dir (relative path + bytes), __pycache__ skipped."""
    root = Path(package_dir)
    h = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        h.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        h.update(path.read_bytes() + b"\0")
    return h.hexdigest()


def git_info(root: Path) -> dict:
    """Short commit sha and dirty flag; None values when git is not available."""

    def _git(*args: str) -> str | None:
        try:
            return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True,
                                  timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    sha = _git("rev-parse", "--short=7", "HEAD")
    status = _git("status", "--porcelain")
    return {"git_sha": sha, "git_dirty": None if status is None else bool(status)}
```

- [ ] **Step 5: Run the tests**

Run: `uv run pytest tests/core/test_paths.py tests/core/test_hashing.py -v`
Expected: `11 passed` (5 paths, 6 hashing).

- [ ] **Step 6: Commit**

```bash
git add src/churnguard/core/paths.py src/churnguard/core/hashing.py tests/core/test_paths.py tests/core/test_hashing.py
git commit -q -m "feat(core): paths, run id rule and sha256 helpers

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task A6: `core/config.py` and `config/model.yaml`

**Files:**
- Create: `src/churnguard/core/config.py`, `config/model.yaml`
- Test: `tests/core/test_config.py`

- [ ] **Step 1: Write the failing test** `tests/core/test_config.py`

```python
import pytest

from churnguard.core.config import (
    ConfigError,
    SettingsError,
    deep_merge,
    load_model_config,
    load_settings,
)
from churnguard.core.stages import stages_for

ENV = {
    "POSTGRES_USER": "admin",
    "POSTGRES_PASSWORD": "pw-admin",
    "POSTGRES_DB": "cg",
    "CHURNGUARD_APP_PASSWORD": "pw-app",
    "CHURNGUARD_READ_PASSWORD": "pw-read",
}


def test_model_config_has_the_mapping_and_every_training_section():
    cfg = load_model_config()
    assert list(cfg.mapping["columns"].values())[:3] == ["gender", "city_tier", "marital_status"]
    assert len(cfg.mapping["columns"]) == 18
    for spec in stages_for("training"):
        assert isinstance(cfg.section(spec.name), dict)


def test_config_hashes_are_stable_and_follow_overrides():
    a, b = load_model_config(), load_model_config()
    assert a.config_sha256 == b.config_sha256 and len(a.config_sha256) == 64
    c = load_model_config(overrides={"stage1-data_cleaning": {"dedupe": "keep_all"}})
    assert c.section("stage1-data_cleaning")["dedupe"] == "keep_all"
    assert c.section("stage1-data_cleaning")["split"]["seed"] == 42
    assert c.config_sha256 != a.config_sha256
    assert c.section_sha256("stage0-ingest") == a.section_sha256("stage0-ingest")


def test_unknown_section_is_a_clear_error():
    with pytest.raises(KeyError, match="stage9-nothing"):
        load_model_config().section("stage9-nothing")


def test_a_config_file_without_a_stage_section_fails(tmp_path):
    p = tmp_path / "model.yaml"
    p.write_text("mapping: {}\n")
    with pytest.raises(ConfigError, match="stage0-ingest"):
        load_model_config(p)


def test_deep_merge_does_not_mutate_its_inputs():
    base = {"a": {"b": 1, "c": 2}, "d": 3}
    assert deep_merge(base, {"a": {"b": 9}, "e": 4}) == {"a": {"b": 9, "c": 2}, "d": 3, "e": 4}
    assert base == {"a": {"b": 1, "c": 2}, "d": 3}


def test_small_floats_are_parsed_as_floats():
    # PyYAML reads `1e-8` as a string; the file must write `1.0e-8`.
    assert load_model_config().section("stage5-evaluation_registry")["golden_abs_tol"] == 1e-8


def test_load_settings_from_the_environment(tmp_path):
    s = load_settings(env_file=tmp_path / "absent", environ=ENV)
    assert (s.pg_host, s.pg_port, s.pg_db) == ("127.0.0.1", 54101, "cg")
    assert (s.test_db, s.golden_db) == ("cg_test", "cg_golden")
    assert s.database("main") == "cg" and s.database("golden") == "cg_golden"
    assert set(s.secrets()) == {"pw-admin", "pw-app", "pw-read"}
    assert s.mlflow_uri == "http://127.0.0.1:5000"
    assert (s.app_user, s.read_user) == ("churnguard_app", "churnguard_read")


def test_environment_wins_over_the_env_file(tmp_path):
    f = tmp_path / "env_file"
    f.write_text("POSTGRES_DB=from_file\nCHURNGUARD_PG_PORT=6000\n")
    s = load_settings(env_file=f, environ=ENV)
    assert s.pg_db == "cg"
    assert s.pg_port == 6000


def test_missing_settings_name_the_fix(tmp_path):
    with pytest.raises(SettingsError, match="make env"):
        load_settings(env_file=tmp_path / "absent", environ={})
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/core/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'churnguard.core.config'`.

- [ ] **Step 3: Write `src/churnguard/core/config.py`**

```python
"""Settings from the environment and .env, and the model config (config/model.yaml)."""

from __future__ import annotations

import copy
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml
from dotenv import dotenv_values

from churnguard.core.hashing import sha256_json
from churnguard.core.paths import REPO_ROOT
from churnguard.core.stages import stages_for

ROLE_APP = "churnguard_app"
ROLE_READ = "churnguard_read"
REQUIRED_SETTINGS = ("POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB", "CHURNGUARD_APP_PASSWORD",
                     "CHURNGUARD_READ_PASSWORD")


class SettingsError(RuntimeError):
    pass


class ConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class Settings:
    pg_host: str
    pg_port: int
    pg_db: str
    admin_user: str
    admin_password: str
    app_password: str
    read_password: str
    mlflow_uri: str
    app_user: str = ROLE_APP
    read_user: str = ROLE_READ

    @property
    def test_db(self) -> str:
        return f"{self.pg_db}_test"

    @property
    def golden_db(self) -> str:
        return f"{self.pg_db}_golden"

    def database(self, which: str) -> str:
        names = {"main": self.pg_db, "test": self.test_db, "golden": self.golden_db}
        if which not in names:
            raise ValueError(f"unknown database {which!r}; one of main, test, golden")
        return names[which]

    def secrets(self) -> tuple[str, ...]:
        return tuple(s for s in (self.admin_password, self.app_password, self.read_password) if s)


def load_settings(env_file: Path | None = None, environ: Mapping[str, str] | None = None) -> Settings:
    """Environment variables win; `.env` fills only what the environment lacks."""
    env = dict(os.environ if environ is None else environ)
    path = REPO_ROOT / ".env" if env_file is None else Path(env_file)
    if path.exists():
        for key, value in dotenv_values(path).items():
            if value is not None and key not in env:
                env[key] = value
    missing = [k for k in REQUIRED_SETTINGS if not env.get(k)]
    if missing:
        raise SettingsError(f"missing settings {missing}: run `make env` (writes .env), then `make up`")
    return Settings(
        pg_host=env.get("CHURNGUARD_PG_HOST", "127.0.0.1"),
        pg_port=int(env.get("CHURNGUARD_PG_PORT", "54101")),
        pg_db=env["POSTGRES_DB"],
        admin_user=env["POSTGRES_USER"],
        admin_password=env["POSTGRES_PASSWORD"],
        app_password=env["CHURNGUARD_APP_PASSWORD"],
        read_password=env["CHURNGUARD_READ_PASSWORD"],
        mlflow_uri=env.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"),
    )


def deep_merge(base: Mapping, override: Mapping) -> dict:
    """New dict: nested mappings merged key by key, every other value replaced."""
    out = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


@dataclass(frozen=True)
class ModelConfig:
    data: dict
    path: Path

    @property
    def config_sha256(self) -> str:
        return sha256_json(self.data)

    @property
    def mapping(self) -> dict:
        return self.data["mapping"]

    def section(self, name: str) -> dict:
        if name not in self.data:
            raise KeyError(f"config/model.yaml has no section {name!r}")
        return self.data[name]

    def section_sha256(self, name: str) -> str:
        return sha256_json(self.section(name))


def load_model_config(path: Path | None = None, overrides: Mapping | None = None) -> ModelConfig:
    path = REPO_ROOT / "config" / "model.yaml" if path is None else Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if overrides:
        data = deep_merge(data, overrides)
    required = ["mapping", *(s.name for s in stages_for("training"))]
    missing = [k for k in required if k not in data]
    if missing:
        raise ConfigError(f"{path} lacks sections {missing}")
    return ModelConfig(data=data, path=path)
```

- [ ] **Step 4: Write `config/model.yaml`**

```yaml
# ChurnGuard model config. One section per training stage; the section key is the stage folder name.
# Every constant below was a hard-coded value in v1 and moved here unchanged, unless a comment says otherwise.
# Dataset: "Ecommerce Customer Churn Analysis and Prediction" by Ankit Verma, Kaggle, licensed CC BY-NC-SA 4.0.

mapping:
  id: CustomerID
  label: Churn
  # raw column -> canonical name, in v1's loader order. This order fixes the order of the 38 model inputs.
  columns:
    Gender: gender
    CityTier: city_tier
    MaritalStatus: marital_status
    PreferredPaymentMode: preferred_payment_mode
    PreferredLoginDevice: preferred_login_device
    PreferedOrderCat: preferred_order_cat
    Tenure: tenure_months
    OrderCount: order_count
    DaySinceLastOrder: day_since_last_order
    HourSpendOnApp: hour_spend_on_app
    NumberOfAddress: number_of_address
    NumberOfDeviceRegistered: number_of_device_registered
    CouponUsed: coupon_used
    CashbackAmount: cashback_amount
    OrderAmountHikeFromlastYear: order_amount_hike_from_last_year
    WarehouseToHome: warehouse_to_home
    SatisfactionScore: satisfaction_score
    Complain: complain
  text: [gender, marital_status, preferred_payment_mode, preferred_login_device, preferred_order_cat]
  integer: [city_tier, complain]
  numeric: [tenure_months, order_count, day_since_last_order, hour_spend_on_app, number_of_address,
            number_of_device_registered, coupon_used, cashback_amount, order_amount_hike_from_last_year,
            warehouse_to_home, satisfaction_score]
  # NUMERIC scales of training_rows. Stage 1 rounds to these (removes xlsx float noise such as
  # 235.91000000000003), so the content hash computed in Python equals the hash of the DB read-back.
  db_scale: {tenure_months: "0.1", warehouse_to_home: "0.1", hour_spend_on_app: "0.1",
             order_amount_hike_from_last_year: "0.01", cashback_amount: "0.01"}

stage0-ingest:
  file: data/raw/E_Commerce_Dataset.xlsx
  sheet: "E Comm"
  sha256: db70f1e34bc5326887ea3fb3d2a0854e82c577d55ef3a76fdfb25328631bd44d
  bytes: 555610
  columns: [CustomerID, Churn, Tenure, PreferredLoginDevice, CityTier, WarehouseToHome, PreferredPaymentMode,
            Gender, HourSpendOnApp, NumberOfDeviceRegistered, PreferedOrderCat, SatisfactionScore, MaritalStatus,
            NumberOfAddress, Complain, OrderAmountHikeFromlastYear, CouponUsed, OrderCount, DaySinceLastOrder,
            CashbackAmount]
  text_columns: [PreferredLoginDevice, PreferredPaymentMode, Gender, PreferedOrderCat, MaritalStatus]
  kaggle_ref: ankitverma2010/ecommerce-customer-churn-analysis-and-prediction
  licence: "CC BY-NC-SA 4.0"
  attribution: >-
    Dataset: "Ecommerce Customer Churn Analysis and Prediction" by Ankit Verma, Kaggle,
    https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction,
    licensed CC BY-NC-SA 4.0. Changes: duplicate copies removed, features engineered, data split 70/15/15.

stage1-data_cleaning:
  aliases:
    PreferredPaymentMode: {"CC": "Credit Card", "Cash on Delivery": "COD"}
    PreferredLoginDevice: {"Phone": "Mobile Phone"}
    PreferedOrderCat: {"Mobile Phone": "Mobile"}
  allowed:
    PreferredPaymentMode: ["COD", "Credit Card", "Debit Card", "E wallet", "UPI"]
    PreferredLoginDevice: ["Mobile Phone", "Computer"]
    PreferedOrderCat: ["Grocery", "Fashion", "Mobile", "Laptop & Accessory", "Others"]
    Gender: ["Male", "Female"]
    MaritalStatus: ["Single", "Married", "Divorced"]
  clip:
    CityTier: [1, 3]
    SatisfactionScore: [1, 5]
    Complain: [0, 1]
    NumberOfDeviceRegistered: [1, 10]
    NumberOfAddress: [1, 100]
    Tenure: [0, 200]
    WarehouseToHome: [0, 500]
    HourSpendOnApp: [0, 24]
    OrderCount: [0, 500]
    CouponUsed: [0, 200]
    DaySinceLastOrder: [0, 365]
    CashbackAmount: [0, 10000]
  label_values: [0, 1]
  max_rejected_share: 0.01
  families:                      # STAGE_PIPELINE_PLAN.md 9.2 (canonical names)
    copy_offset: 2815
    near_offset: 1470
    min_shared_numeric: 6
    min_equal_share: 0.8
    categorical: [gender, marital_status, city_tier, complain, churn, satisfaction_score,
                  preferred_payment_mode, preferred_login_device, preferred_order_cat]
    numeric: [tenure_months, warehouse_to_home, hour_spend_on_app, number_of_device_registered, number_of_address,
              order_amount_hike_from_last_year, coupon_used, order_count, day_since_last_order, cashback_amount]
  dedupe: one_per_family         # keep_all only in tests/golden/v1.0.0/config_overrides.yaml
  split: {train: 0.70, val: 0.15, test: 0.15, seed: 42}
  pinned:                        # for dataset sha256 db70f1e3...
    one_per_family: {rows: 2077, split: [1453, 312, 312]}
    keep_all: {rows: 5630, split: [3940, 845, 845]}

stage2-eda:
  alpha: 0.05
  numeric: [tenure_months, order_count, day_since_last_order, hour_spend_on_app, number_of_address,
            number_of_device_registered, coupon_used, cashback_amount, order_amount_hike_from_last_year,
            warehouse_to_home, satisfaction_score]
  categorical: [gender, city_tier, marital_status, preferred_payment_mode, preferred_login_device,
                preferred_order_cat, complain]
  d_bands: [0.2, 0.5, 0.8]          # negligible / small / medium / large
  v_bands: [0.1, 0.3]               # weak / moderate / strong
  skew_heavy: 1.5
  skew_moderate: 0.8
  outlier_pct_for_moderate_skew: 5.0
  level_hotspot_lift: 1.5
  cohort_hotspot_lift: 2.0
  min_expected: 5
  corr_moderate: 0.50
  corr_strong: 0.85
  vif_limit: 10.0
  imbalance_bands: [2.0, 5.0, 10.0]
  cohorts:
    tenure: {column: tenure_months, bins: [-0.1, 6, 24, 10000], labels: ["0-6", "6-24", "24+"]}
    city_tier: {column: city_tier}
    preferred_payment_mode: {column: preferred_payment_mode}

stage3-feature_engineering:
  impute_median: [tenure_months, warehouse_to_home, hour_spend_on_app, order_amount_hike_from_last_year,
                  order_count, day_since_last_order]
  impute_zero: [coupon_used]
  target_encode_min_cramers_v: 0.15
  target_encoded: {complain: complain_risk, preferred_order_cat: order_cat_risk, marital_status: marital_risk}
  one_hot: [gender, preferred_payment_mode, preferred_login_device]
  passthrough: [city_tier]
  numeric: [tenure_months, order_count, day_since_last_order, hour_spend_on_app, number_of_address,
            number_of_device_registered, coupon_used, cashback_amount, order_amount_hike_from_last_year,
            warehouse_to_home, satisfaction_score]
  tenure_new_cutoff: 6
  tenure_growing_cutoff: 24
  is_new_cutoff: 6
  app_bins: [-0.001, 1.0, 3.0]
  satisfaction_dissatisfied_threshold: 3
  expected_inputs: 38
  golden_feature_names: tests/golden/v1.0.0/feature_names.json
  pinned_x_train_sha16: {one_per_family: 81610685f4579b8a, keep_all: 85236f63b25a6bf4}

stage4-training:
  version: v2.0.0
  algorithm: xgboost
  hyperparameters:              # frozen v1 Optuna result; scale_pos_weight is computed from train labels
    max_depth: 7
    learning_rate: 0.029371577172626635
    n_estimators: 222
    subsample: 0.8610786725867734
    colsample_bytree: 0.9582935175639911
    min_child_weight: 6
    reg_alpha: 0.9785489080612446
    reg_lambda: 0.1534315794519872
    random_state: 42
    eval_metric: logloss
  n_jobs: 1
  tune:                         # v1 search (trainer.py:171-186); the bundle is refit inside each fold
    n_trials: 20
    n_folds: 5
    seed: 42
    precision_floor: 0.60
    pruner_startup_trials: 5
    pruner_warmup_steps: 3
    space:
      max_depth: {type: int, low: 3, high: 8}
      learning_rate: {type: float, low: 0.01, high: 0.3, log: true}
      n_estimators: {type: int, low: 100, high: 500}
      subsample: {type: float, low: 0.6, high: 1.0}
      colsample_bytree: {type: float, low: 0.6, high: 1.0}
      min_child_weight: {type: int, low: 1, high: 10}
      reg_alpha: {type: float, low: 0.0001, high: 1.0, log: true}
      reg_lambda: {type: float, low: 0.0001, high: 1.0, log: true}
  threshold: {recall_target: 0.80, precision_floor: 0.60}
  tiers: {medium_offset: 0.15, medium_floor_min: 0.05}
  cost: {false_negative: 150, false_positive: 15}        # EUR, an assumption from the v1 spec
  legacy_cost: {false_negative: 5, false_positive: 1}    # v1 business_cost_score
  shap: {sample: 500, seed: 42}
  reference: {bins: 10}
  mlflow: {experiment: churnguard}

stage5-evaluation_registry:
  gates: {auc_roc_gte: 0.85, recall_gte: 0.80, precision_gte: 0.60}
  warn_checks: {train_val_auc_gap_lt: 0.05}               # a WARN, not a gate (decided 2026-12-13)
  fairness_groups: [gender, marital_status]
  golden_dir: tests/golden
  golden_abs_tol: 1.0e-8
  registry_files: [model.ubj, feature_bundle.json, reference_profile.json, thresholds.json, metrics.json,
                   shap_summary.json, manifest.json]
  register: true
```

- [ ] **Step 5: Run the test**

Run: `uv run pytest tests/core/test_config.py -v`
Expected: `9 passed`.

- [ ] **Step 6: Commit**

```bash
git add src/churnguard/core/config.py config/model.yaml tests/core/test_config.py
git commit -q -m "feat(core): settings, model config and config/model.yaml

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task A7: Docker compose with Postgres 16 and the MLflow image

**Files:**
- Create: `infra/docker-compose.yml`, `infra/mlflow/Dockerfile`

- [ ] **Step 1: Write `infra/mlflow/Dockerfile`**

```dockerfile
# MLflow tracking server. Backend store: schema `mlflow` in the project Postgres (SQLAlchemy needs psycopg2).
FROM ghcr.io/mlflow/mlflow:v3.12.0
RUN pip install --no-cache-dir psycopg2-binary==2.9.11
```

- [ ] **Step 2: Write `infra/docker-compose.yml`**

```yaml
# Run with: docker compose --project-directory . --env-file .env -f infra/docker-compose.yml ...
# (the Makefile's $(COMPOSE)). Both services bind to 127.0.0.1 only.
name: churnguard

x-logging: &logging
  driver: json-file
  options: {max-size: "10m", max-file: "3"}

services:
  postgres:
    image: postgres:16.6-alpine
    environment:
      POSTGRES_USER: ${POSTGRES_USER}
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD}
      POSTGRES_DB: ${POSTGRES_DB}
    ports:
      - "127.0.0.1:${CHURNGUARD_PG_PORT:-54101}:5432"
    volumes:
      - pgdata:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U \"$${POSTGRES_USER}\" -d \"$${POSTGRES_DB}\""]
      interval: 2s
      timeout: 3s
      retries: 30
    restart: unless-stopped
    logging: *logging

  mlflow:
    build: {context: ./infra/mlflow}
    image: churnguard-mlflow:3.12.0
    depends_on:
      postgres: {condition: service_healthy}
    user: "${HOST_UID:-1000}:${HOST_GID:-1000}"
    environment:
      HOME: /tmp
    command:
      - mlflow
      - server
      - --host=0.0.0.0
      - --port=5000
      - --backend-store-uri=postgresql+psycopg2://churnguard_app:${CHURNGUARD_APP_PASSWORD}@postgres:5432/${POSTGRES_DB}?options=-csearch_path%3Dmlflow
      - --serve-artifacts
      - --artifacts-destination=/mlartifacts
      - --allowed-hosts=127.0.0.1:5000,localhost:5000,mlflow:5000
    ports:
      - "127.0.0.1:5000:5000"
    volumes:
      - ./mlartifacts:/mlartifacts
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=2)"]
      interval: 3s
      timeout: 5s
      retries: 40
    restart: unless-stopped
    logging: *logging

volumes:
  pgdata:
```

The MLflow service needs the `mlflow` schema and the `churnguard_app` role, which the migrations create (Task A8). `make up` (Task A14) therefore starts Postgres, migrates, then starts MLflow.

- [ ] **Step 3: Validate the file and start Postgres only**

Run:
```bash
COMPOSE="docker compose --project-directory . --env-file .env -f infra/docker-compose.yml"
$COMPOSE config --quiet && echo compose-ok
$COMPOSE up -d --wait postgres
$COMPOSE ps postgres --format '{{.Service}} {{.Status}}'
ss -ltn | grep 54101
```
Expected: `compose-ok`; then `postgres Up ... (healthy)`; the `ss` line shows `127.0.0.1:54101` (never `0.0.0.0`). Do not print the resolved config (`config` without `--quiet` would show the passwords).

- [ ] **Step 4: Commit**

```bash
git add infra/docker-compose.yml infra/mlflow/Dockerfile
git commit -q -m "build: compose with Postgres 16 and MLflow 3.12 on 127.0.0.1

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task A8: Migrations, `core/db.py`, DB test fixtures

**Files:**
- Create: `db/migrations/0001_types_and_training_tables.sql`, `db/migrations/0002_insert_only_triggers.sql`, `db/migrations/0003_roles.sql`, `src/churnguard/core/db.py`, `tests/conftest.py`
- Test: `tests/db/test_migrations.py`, `tests/db/test_run_store.py`

- [ ] **Step 1: Write `db/migrations/0001_types_and_training_tables.sql`**

```sql
-- 0001: enums and the five tables P1 needs (STAGE_PIPELINE_PLAN.md 10.1; RESTRUCTURE_PLAN.md 5.2-5.3).
-- Append-only: never edit after it is applied; later phases add 0004_... files.

CREATE TYPE gender AS ENUM ('Male', 'Female');
CREATE TYPE marital_status AS ENUM ('Single', 'Married', 'Divorced');
CREATE TYPE payment_mode AS ENUM ('COD', 'Credit Card', 'Debit Card', 'E wallet', 'UPI');
CREATE TYPE login_device AS ENUM ('Mobile Phone', 'Computer');
CREATE TYPE order_category AS ENUM ('Grocery', 'Fashion', 'Mobile', 'Laptop & Accessory', 'Others');
CREATE TYPE data_split AS ENUM ('train', 'val', 'test');
CREATE TYPE run_type AS ENUM ('training', 'scoring', 'labels');
CREATE TYPE run_trigger AS ENUM ('file_arrival', 'manual');
CREATE TYPE run_status AS ENUM ('running', 'completed', 'failed');
CREATE TYPE model_stage AS ENUM ('candidate', 'staging', 'production', 'archived', 'rejected');
CREATE TYPE event_level AS ENUM ('info', 'ok', 'warn', 'critical', 'error');

-- 1. training_rows: the kept rows the model learns from (nulls kept, split assigned by stage 1). Insert-only.
CREATE TABLE training_rows (
    dataset_sha256                   char(64)       NOT NULL,
    source_row_id                    integer        NOT NULL,
    split                            data_split     NOT NULL,
    churned                          boolean        NOT NULL,
    gender                           gender         NOT NULL,
    city_tier                        smallint       NOT NULL CHECK (city_tier BETWEEN 1 AND 3),
    marital_status                   marital_status NOT NULL,
    preferred_payment_mode           payment_mode   NOT NULL,
    preferred_login_device           login_device   NOT NULL,
    preferred_order_cat              order_category NOT NULL,
    tenure_months                    numeric(5,1)   CHECK (tenure_months >= 0),
    order_count                      smallint       CHECK (order_count >= 0),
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
    loaded_at                        timestamptz    NOT NULL DEFAULT now(),
    PRIMARY KEY (dataset_sha256, source_row_id)
);

-- 2. feature_stats: one row per feature (a copy for the dashboard; stage files are the truth). Upserted.
CREATE TABLE feature_stats (
    dataset_sha256   char(64)         NOT NULL,
    feature          text             NOT NULL,
    kind             text             NOT NULL CHECK (kind IN ('numeric', 'categorical', 'engineered')),
    computed_on      text             NOT NULL CHECK (computed_on IN ('train', 'val', 'test', 'all')),
    test             text             CHECK (test IN ('mann_whitney', 'chi2')),
    statistic        double precision,
    p_value          double precision,
    effect_size_name text             CHECK (effect_size_name IN ('cohens_d', 'cramers_v')),
    effect_size      double precision,
    effect_band      text             CHECK (effect_band IN ('negligible', 'small', 'medium', 'large',
                                                             'weak', 'moderate', 'strong')),
    churn_mean       double precision,
    stay_mean        double precision,
    decision         text             CHECK (decision IN ('target_encode', 'one_hot', 'passthrough', 'scale',
                                                          'keep_engineered')),
    decision_reason  text,
    narrative        text,
    details          jsonb            NOT NULL DEFAULT '{}'::jsonb,
    computed_at      timestamptz      NOT NULL DEFAULT now(),
    PRIMARY KEY (dataset_sha256, feature)
);

-- 3. model_versions: the staged registry (created before batch_runs, which references it).
CREATE TABLE model_versions (
    model_version_id         integer          GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    version                  text             NOT NULL UNIQUE CHECK (version ~ '^v[0-9]+\.[0-9]+\.[0-9]+$'),
    stage                    model_stage      NOT NULL DEFAULT 'candidate',
    algorithm                text             NOT NULL,
    artifact_dir             text             NOT NULL CHECK (artifact_dir !~ '^/' AND artifact_dir !~ '\.\.'),
    manifest_sha256          char(64)         NOT NULL,
    model_sha256             char(64)         NOT NULL,
    bundle_sha256            char(64)         NOT NULL,
    reference_profile_sha256 char(64)         NOT NULL,
    feature_set_sha256       char(64)         NOT NULL,
    decision_threshold       double precision NOT NULL CHECK (decision_threshold > 0 AND decision_threshold < 1),
    threshold_method         text             NOT NULL CHECK (threshold_method IN
                                                  ('recall_target_and_precision_floor', 'precision_floor_only')),
    medium_floor             double precision NOT NULL,
    cost_fn_eur              numeric(8,2)     NOT NULL,
    cost_fp_eur              numeric(8,2)     NOT NULL,
    metrics                  jsonb            NOT NULL,
    gate_results             jsonb            NOT NULL,
    gates_passed             boolean          NOT NULL,
    params                   jsonb            NOT NULL,
    train_rows               integer          NOT NULL,
    val_rows                 integer          NOT NULL,
    test_rows                integer          NOT NULL,
    data_source_sha256       char(64)         NOT NULL,
    mlflow_run_id            text,
    git_sha                  text,
    trained_at               timestamptz      NOT NULL,
    registered_at            timestamptz      NOT NULL DEFAULT now(),
    promoted_at              timestamptz,
    archived_at              timestamptz,
    CHECK (medium_floor < decision_threshold),
    CHECK (stage NOT IN ('staging', 'production') OR gates_passed),
    CHECK (stage <> 'production' OR promoted_at IS NOT NULL),
    CHECK (stage <> 'archived' OR archived_at IS NOT NULL),
    UNIQUE (model_version_id, decision_threshold, medium_floor)
);
CREATE UNIQUE INDEX model_versions_one_production ON model_versions (stage) WHERE stage = 'production';

-- 4. batch_runs: one row per run (training, scoring, labels).
CREATE TABLE batch_runs (
    batch_run_id       uuid        PRIMARY KEY DEFAULT gen_random_uuid(),
    run_type           run_type    NOT NULL,
    triggered_by       run_trigger NOT NULL,
    status             run_status  NOT NULL DEFAULT 'running',
    run_dir            text        CHECK (run_dir ~ '^runs/[0-9]{8}-[0-9]{6}_(training|scoring|labels)_[0-9a-f]{8}/$'),
    failed_stage       text        CHECK (failed_stage IN ('stage0-ingest', 'stage1-data_cleaning', 'stage2-eda',
                                       'stage3-feature_engineering', 'stage4-training', 'stage5-evaluation_registry',
                                       'stage6-batch_scoring', 'stage7-monitoring', 'stage8-reporting')),
    failed_step        text,
    error_message      text,
    as_of_date         date,
    source_file        text,
    source_sha256      char(64),
    model_version_id   integer     REFERENCES model_versions,
    config_sha256      char(64),
    code_version       text,
    started_at         timestamptz NOT NULL DEFAULT now(),
    completed_at       timestamptz,
    duration_seconds   integer     GENERATED ALWAYS AS (EXTRACT(EPOCH FROM (completed_at - started_at))::integer) STORED,
    rows_received      integer,
    rows_quarantined   integer,
    rows_loaded        integer,
    customers_eligible integer,
    customers_scored   integer,
    onboarding_count   integer,
    cooldown_skipped   integer,
    high_count         integer,
    medium_count       integer,
    low_count          integer,
    outcomes_loaded    integer,
    outcomes_skipped   integer,
    max_psi_feature    text,
    max_psi            double precision,
    drift_alert        boolean,
    alerts_raised      smallint,
    CHECK (status <> 'failed' OR (error_message IS NOT NULL AND (failed_stage IS NOT NULL OR failed_step = 'reap'))),
    CHECK (status = 'running' OR completed_at IS NOT NULL),
    CHECK (run_type <> 'training' OR (rows_received IS NULL AND customers_scored IS NULL AND high_count IS NULL
                                      AND outcomes_loaded IS NULL)),
    CHECK (rows_received IS NULL OR rows_loaded + rows_quarantined = rows_received),
    CHECK (customers_scored IS NULL OR customers_eligible IS NULL OR customers_scored <= customers_eligible)
);
CREATE UNIQUE INDEX batch_runs_one_running ON batch_runs (status) WHERE status = 'running';
CREATE UNIQUE INDEX batch_runs_source_once ON batch_runs (source_sha256)
    WHERE status <> 'failed' AND run_type <> 'training';
CREATE INDEX batch_runs_started ON batch_runs (started_at DESC);

ALTER TABLE model_versions ADD COLUMN trained_by_run_id uuid REFERENCES batch_runs;

-- 5. pipeline_events: the glass-box log. Insert-only.
CREATE TABLE pipeline_events (
    event_id         bigint      GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    batch_run_id     uuid        REFERENCES batch_runs,
    model_version_id integer     REFERENCES model_versions,
    seq              integer,
    stage            text        CHECK (stage IN ('stage0-ingest', 'stage1-data_cleaning', 'stage2-eda',
                                     'stage3-feature_engineering', 'stage4-training', 'stage5-evaluation_registry',
                                     'stage6-batch_scoring', 'stage7-monitoring', 'stage8-reporting')),
    kind             text        NOT NULL CHECK (kind IN ('stage_start', 'step', 'stage_end')),
    step             text,
    level            event_level NOT NULL,
    message          text        NOT NULL,
    payload          jsonb       NOT NULL DEFAULT '{}'::jsonb,
    duration_ms      integer,
    created_at       timestamptz NOT NULL DEFAULT now(),
    CHECK (batch_run_id IS NOT NULL OR model_version_id IS NOT NULL),
    CHECK ((kind = 'step') = (step IS NOT NULL)),
    CHECK (stage IS NOT NULL OR step IN ('reap', 'registry')),
    CHECK (batch_run_id IS NULL OR seq IS NOT NULL)
);
CREATE UNIQUE INDEX pipeline_events_run_seq ON pipeline_events (batch_run_id, seq) WHERE batch_run_id IS NOT NULL;
CREATE INDEX pipeline_events_model ON pipeline_events (model_version_id, created_at);
```

- [ ] **Step 2: Write `db/migrations/0002_insert_only_triggers.sql`**

```sql
-- 0002: history is never rewritten. Row triggers refuse UPDATE and DELETE (TRUNCATE stays possible for
-- `make reset-training-data` and the test database, both run by the bootstrap user).
CREATE FUNCTION refuse_change() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION '% is insert-only: % refused', TG_TABLE_NAME, TG_OP;
END
$$;

CREATE TRIGGER training_rows_insert_only BEFORE UPDATE OR DELETE ON training_rows
    FOR EACH ROW EXECUTE FUNCTION refuse_change();
CREATE TRIGGER pipeline_events_insert_only BEFORE UPDATE OR DELETE ON pipeline_events
    FOR EACH ROW EXECUTE FUNCTION refuse_change();
```

- [ ] **Step 3: Write `db/migrations/0003_roles.sql`**

```sql
-- 0003: the two roles (RESTRUCTURE_PLAN.md 5.8). Roles are cluster-wide, so this file is safe to apply in
-- the main, test and golden databases. Passwords are set by `python -m churnguard db migrate` from .env.
-- Later phases grant their own new tables in their own migrations.
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'churnguard_app') THEN
        CREATE ROLE churnguard_app LOGIN;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'churnguard_read') THEN
        CREATE ROLE churnguard_read LOGIN;
    END IF;
END
$$;

DO $$
BEGIN
    EXECUTE format('GRANT CONNECT ON DATABASE %I TO churnguard_app, churnguard_read', current_database());
END
$$;

CREATE SCHEMA IF NOT EXISTS mlflow AUTHORIZATION churnguard_app;

GRANT USAGE ON SCHEMA public TO churnguard_app, churnguard_read;
GRANT SELECT, INSERT ON training_rows, feature_stats, model_versions, batch_runs, pipeline_events TO churnguard_app;
GRANT UPDATE ON feature_stats, model_versions, batch_runs TO churnguard_app;
GRANT SELECT ON training_rows, feature_stats, model_versions, batch_runs, pipeline_events TO churnguard_read;
```

- [ ] **Step 4: Write the failing tests**

`tests/conftest.py` (extended in Task B6):
```python
"""Shared fixtures. DB tests use <db>_test, migrated and truncated once per session."""

from __future__ import annotations

import urllib.request

import pytest

from churnguard.core.config import SettingsError, load_settings
from churnguard.core.paths import REPO_ROOT

RAW_XLSX = REPO_ROOT / "data" / "raw" / "E_Commerce_Dataset.xlsx"
_CACHE: dict[str, object] = {}


def db_settings():
    """Settings when Postgres answers, else None (cached for the session)."""
    if "settings" not in _CACHE:
        from churnguard.core.db import is_reachable

        try:
            s = load_settings()
            _CACHE["settings"] = s if is_reachable(s) else None
        except SettingsError:
            _CACHE["settings"] = None
    return _CACHE["settings"]


def mlflow_up() -> bool:
    if "mlflow" not in _CACHE:
        try:
            urllib.request.urlopen("http://127.0.0.1:5000/health", timeout=2)
            _CACHE["mlflow"] = True
        except OSError:
            _CACHE["mlflow"] = False
    return bool(_CACHE["mlflow"])


def pytest_collection_modifyitems(config, items):
    for item in items:
        if "db" in item.keywords and db_settings() is None:
            item.add_marker(pytest.mark.skip(reason="Postgres not reachable: run `make env` and `make up`"))
        if "data" in item.keywords and not RAW_XLSX.exists():
            item.add_marker(pytest.mark.skip(reason="data/raw/E_Commerce_Dataset.xlsx missing (git-ignored)"))
        if "mlflow" in item.keywords and not mlflow_up():
            item.add_marker(pytest.mark.skip(reason="MLflow not reachable on 127.0.0.1:5000: run `make up`"))


@pytest.fixture(scope="session")
def settings():
    s = db_settings()
    if s is None:
        pytest.skip("Postgres not reachable")
    return s


@pytest.fixture(scope="session")
def test_db(settings):
    from churnguard.core.db import apply_migrations, connect, ensure_database, truncate_all

    ensure_database(settings, settings.test_db)
    apply_migrations(settings, settings.test_db, REPO_ROOT / "db" / "migrations")
    with connect(settings, "admin", settings.test_db, autocommit=True) as conn:
        truncate_all(conn)
    return settings.test_db
```

`tests/db/test_migrations.py`:
```python
import re

import psycopg
import pytest

from churnguard.core.db import MigrationChanged, apply_migrations, connect
from churnguard.core.paths import REPO_ROOT
from churnguard.core.stages import STAGE_NAMES

pytestmark = pytest.mark.db
MIGRATIONS = REPO_ROOT / "db" / "migrations"
EVENT_SQL = ("INSERT INTO pipeline_events (batch_run_id, seq, stage, kind, step, level, message) "
             "VALUES (%s, 1, %s, %s, %s, 'info', 'm')")


def _closed_run(conn) -> str:
    return conn.execute(
        "INSERT INTO batch_runs (run_type, triggered_by, status, completed_at) "
        "VALUES ('training', 'manual', 'completed', now()) RETURNING batch_run_id"
    ).fetchone()[0]


def test_migrations_are_idempotent(settings, test_db):
    assert apply_migrations(settings, test_db, MIGRATIONS) == []


def test_p1_tables_exist(settings, test_db):
    with connect(settings, "admin", test_db) as conn:
        names = {r[0] for r in conn.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")}
    assert names == {"training_rows", "feature_stats", "batch_runs", "model_versions", "pipeline_events",
                     "schema_migrations"}


def test_run_type_has_training(settings, test_db):
    with connect(settings, "admin", test_db) as conn:
        labels = [r[0] for r in conn.execute("SELECT unnest(enum_range(NULL::run_type))::text")]
    assert labels == ["training", "scoring", "labels"]


def test_stage_checks_list_exactly_the_nine_stages():
    text = (MIGRATIONS / "0001_types_and_training_tables.sql").read_text()
    bodies = [m.group(1) for m in re.finditer(r"IN \(([^)]*'stage0-ingest'[^)]*)\)", text)]
    assert len(bodies) == 2  # batch_runs.failed_stage and pipeline_events.stage
    for body in bodies:
        assert tuple(re.findall(r"'([^']+)'", body)) == STAGE_NAMES


@pytest.mark.parametrize(
    "stage,kind,step,ok",
    [
        ("stage1-data_cleaning", "step", "families", True),
        ("stage1-data_cleaning", "stage_start", None, True),
        (None, "step", "reap", True),
        ("stage9-nothing", "step", "x", False),
        ("stage1-data_cleaning", "log", None, False),
        ("stage1-data_cleaning", "step", None, False),
        ("stage1-data_cleaning", "stage_end", "families", False),
        (None, "step", "families", False),
    ],
)
def test_pipeline_events_checks(settings, test_db, stage, kind, step, ok):
    with connect(settings, "app", test_db) as conn:
        run_id = _closed_run(conn)
        if ok:
            conn.execute(EVENT_SQL, (run_id, stage, kind, step))
        else:
            with pytest.raises(psycopg.errors.CheckViolation):
                conn.execute(EVENT_SQL, (run_id, stage, kind, step))
        conn.rollback()


def test_training_rows_are_insert_only(settings, test_db):
    with connect(settings, "admin", test_db) as conn:
        conn.execute(
            "INSERT INTO training_rows (dataset_sha256, source_row_id, split, churned, gender, city_tier, "
            "marital_status, preferred_payment_mode, preferred_login_device, preferred_order_cat, number_of_address, "
            "number_of_device_registered, cashback_amount, satisfaction_score, complain) VALUES (repeat('a', 64), 1, "
            "'train', false, 'Male', 1, 'Single', 'COD', 'Computer', 'Mobile', 1, 1, 10.5, 3, false)"
        )
        with pytest.raises(psycopg.errors.RaiseException, match="insert-only"):
            conn.execute("UPDATE training_rows SET split = 'val' WHERE source_row_id = 1")
        conn.rollback()


def test_one_running_run_at_a_time(settings, test_db):
    with connect(settings, "app", test_db) as conn:
        conn.execute("INSERT INTO batch_runs (run_type, triggered_by) VALUES ('training', 'manual')")
        with pytest.raises(psycopg.errors.UniqueViolation):
            conn.execute("INSERT INTO batch_runs (run_type, triggered_by) VALUES ('training', 'manual')")
        conn.rollback()


def test_training_runs_may_reuse_the_same_source_file(settings, test_db):
    with connect(settings, "app", test_db) as conn:
        for _ in range(2):
            conn.execute(
                "INSERT INTO batch_runs (run_type, triggered_by, status, completed_at, source_sha256) "
                "VALUES ('training', 'manual', 'completed', now(), repeat('b', 64))"
            )
        conn.rollback()


def test_a_failed_run_needs_a_stage_and_a_message(settings, test_db):
    with connect(settings, "app", test_db) as conn:
        with pytest.raises(psycopg.errors.CheckViolation):
            conn.execute(
                "INSERT INTO batch_runs (run_type, triggered_by, status, completed_at) "
                "VALUES ('training', 'manual', 'failed', now())"
            )
        conn.rollback()


def test_the_read_role_cannot_write(settings, test_db):
    with connect(settings, "read", test_db) as conn:
        conn.execute("SELECT count(*) FROM batch_runs")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("INSERT INTO batch_runs (run_type, triggered_by) VALUES ('training', 'manual')")
        conn.rollback()


def test_the_mlflow_schema_belongs_to_the_app_role(settings, test_db):
    with connect(settings, "admin", test_db) as conn:
        owner = conn.execute("SELECT nspowner::regrole::text FROM pg_namespace WHERE nspname = 'mlflow'").fetchone()
    assert owner == ("churnguard_app",)


def test_a_changed_migration_is_refused(settings, test_db, tmp_path):
    changed = tmp_path / "0001_types_and_training_tables.sql"
    changed.write_text((MIGRATIONS / changed.name).read_text() + "\n-- edited\n")
    with pytest.raises(MigrationChanged, match="append-only"):
        apply_migrations(settings, test_db, tmp_path)
```

`tests/db/test_run_store.py`:
```python
import pytest

from churnguard.core.db import PgRunStore, RunLocked, connect

pytestmark = pytest.mark.db


@pytest.fixture
def store(settings, test_db):
    conn = connect(settings, "app", test_db, autocommit=True)
    yield PgRunStore(conn)
    conn.execute("SELECT pg_advisory_unlock_all()")
    conn.close()


def test_the_run_lock_is_exclusive(settings, test_db, store):
    other = PgRunStore(connect(settings, "app", test_db, autocommit=True))
    store.acquire_lock()
    with pytest.raises(RunLocked):
        other.acquire_lock()
    store.release_lock()
    other.acquire_lock()
    other.release_lock()
    other.conn.close()


def test_open_set_dir_and_fail_a_run(store):
    run_id, started = store.open_run("training", "manual", "c" * 64, "abc1234")
    assert len(run_id) == 36 and started.tzinfo is not None
    store.set_run_dir(run_id, f"runs/20261220-101500_training_{run_id[:8]}/")
    store.close_failed(run_id, "stage1-data_cleaning", "families", "boom")
    row = store.conn.execute(
        "SELECT status::text, failed_stage, failed_step, error_message, run_dir FROM batch_runs "
        "WHERE batch_run_id = %s", (run_id,)
    ).fetchone()
    assert row[:4] == ("failed", "stage1-data_cleaning", "families", "boom")
    assert row[4] == f"runs/20261220-101500_training_{run_id[:8]}/"


def test_close_completed(store):
    run_id, _ = store.open_run("training", "manual", "c" * 64, None)
    store.close_completed(run_id)
    row = store.conn.execute(
        "SELECT status::text, completed_at IS NOT NULL FROM batch_runs WHERE batch_run_id = %s", (run_id,)
    ).fetchone()
    assert row == ("completed", True)


def test_reap_marks_stale_running_rows_failed(store):
    stale, _ = store.open_run("training", "manual", "c" * 64, None)
    assert stale in store.reap_stale()
    row = store.conn.execute(
        "SELECT status::text, failed_step FROM batch_runs WHERE batch_run_id = %s", (stale,)
    ).fetchone()
    assert row == ("failed", "reap")
```

- [ ] **Step 5: Run them to see them fail**

Run: `uv run pytest tests/db -v`
Expected: FAIL at collection with `ModuleNotFoundError: No module named 'churnguard.core.db'`.

- [ ] **Step 6: Write `src/churnguard/core/db.py`**

```python
"""Postgres access: connections, databases, append-only migrations and the run store.

`schema_migrations` (file name + sha256) is bookkeeping, like MLflow's tables in schema `mlflow`; it is not
one of the ten project tables. Migrations run as the bootstrap superuser from .env; the app and read roles
get their passwords afterwards, so no password is ever written into a migration file.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo

from churnguard.core.config import ROLE_APP, ROLE_READ, Settings
from churnguard.core.hashing import sha256_file

ADVISORY_LOCK_KEY = 7_412_026  # one session lock shared by every ChurnGuard run (RESTRUCTURE_PLAN.md 5.8)
PROJECT_TABLES = ("pipeline_events", "training_rows", "feature_stats", "model_versions", "batch_runs")
SCHEMA_MIGRATIONS_DDL = (
    "CREATE TABLE IF NOT EXISTS schema_migrations (filename text PRIMARY KEY, sha256 char(64) NOT NULL, "
    "applied_at timestamptz NOT NULL DEFAULT now())"
)


class DatabaseUnavailable(RuntimeError):
    pass


class MigrationChanged(RuntimeError):
    pass


class RunLocked(RuntimeError):
    pass


def conninfo(settings: Settings, role: str = "app", dbname: str | None = None) -> str:
    users = {
        "admin": (settings.admin_user, settings.admin_password),
        "app": (settings.app_user, settings.app_password),
        "read": (settings.read_user, settings.read_password),
    }
    if role not in users:
        raise ValueError(f"unknown role {role!r}; one of admin, app, read")
    user, password = users[role]
    return make_conninfo(host=settings.pg_host, port=settings.pg_port, dbname=dbname or settings.pg_db, user=user,
                         password=password, connect_timeout=5, application_name="churnguard")


def connect(settings: Settings, role: str = "app", dbname: str | None = None,
            autocommit: bool = False) -> psycopg.Connection:
    try:
        return psycopg.connect(conninfo(settings, role, dbname), autocommit=autocommit)
    except psycopg.OperationalError as exc:
        text = str(exc).strip()
        first = text.splitlines()[0] if text else type(exc).__name__
        for secret in settings.secrets():
            first = first.replace(secret, "***")
        raise DatabaseUnavailable(
            f"cannot connect to Postgres {settings.pg_host}:{settings.pg_port}/{dbname or settings.pg_db} "
            f"as {role}: {first}. Is it up? Run `make up`."
        ) from None


def is_reachable(settings: Settings) -> bool:
    try:
        with connect(settings, "admin", autocommit=True) as conn:
            conn.execute("SELECT 1")
        return True
    except DatabaseUnavailable:
        return False


def ensure_database(settings: Settings, dbname: str) -> bool:
    """Create the database when missing; True when it was created."""
    with connect(settings, "admin", "postgres", autocommit=True) as conn:
        if conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (dbname,)).fetchone():
            return False
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(dbname)))
        return True


def apply_migrations(settings: Settings, dbname: str, migrations_dir: Path) -> list[str]:
    """Apply new *.sql files in name order, each in its own transaction; refuse a changed applied file."""
    applied: list[str] = []
    with connect(settings, "admin", dbname, autocommit=True) as conn:
        conn.execute(SCHEMA_MIGRATIONS_DDL)
        done = dict(conn.execute("SELECT filename, sha256 FROM schema_migrations").fetchall())
        for path in sorted(Path(migrations_dir).glob("*.sql")):
            digest = sha256_file(path)
            if path.name in done:
                if done[path.name] != digest:
                    raise MigrationChanged(
                        f"{path.name} changed after it was applied (sha256 {done[path.name][:8]} -> {digest[:8]}); "
                        "migrations are append-only: put the change in a new file"
                    )
                continue
            with conn.transaction():
                conn.execute(path.read_text(encoding="utf-8"))
                conn.execute("INSERT INTO schema_migrations (filename, sha256) VALUES (%s, %s)", (path.name, digest))
            applied.append(path.name)
        roles = conn.execute("SELECT count(*) FROM pg_roles WHERE rolname IN (%s, %s)", (ROLE_APP, ROLE_READ))
        if roles.fetchone()[0] == 2:
            for role, password in ((ROLE_APP, settings.app_password), (ROLE_READ, settings.read_password)):
                conn.execute(sql.SQL("ALTER ROLE {} WITH LOGIN PASSWORD {}").format(sql.Identifier(role),
                                                                                    sql.Literal(password)))
    return applied


def truncate_all(conn: psycopg.Connection) -> None:
    """Empty every project table (test database only; needs the admin role)."""
    conn.execute(sql.SQL("TRUNCATE {} RESTART IDENTITY CASCADE").format(
        sql.SQL(", ").join(sql.Identifier(t) for t in PROJECT_TABLES)))


def reset_training_data(settings: Settings, dbname: str) -> dict[str, int]:
    """`make reset-training-data`: truncate training_rows and feature_stats (development only)."""
    with connect(settings, "admin", dbname, autocommit=True) as conn:
        counts = {t: conn.execute(sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(t))).fetchone()[0]
                  for t in ("training_rows", "feature_stats")}
        conn.execute("TRUNCATE training_rows, feature_stats")
    return counts


class PgRunStore:
    """batch_runs rows and the run lock, on one autocommit connection (rows survive a failed stage)."""

    def __init__(self, conn: psycopg.Connection) -> None:
        if not conn.autocommit:
            raise ValueError("PgRunStore needs an autocommit connection")
        self.conn = conn

    def acquire_lock(self) -> None:
        got = self.conn.execute("SELECT pg_try_advisory_lock(%s)", (ADVISORY_LOCK_KEY,)).fetchone()[0]
        if not got:
            raise RunLocked("another ChurnGuard run holds the run lock; wait for it to finish")

    def release_lock(self) -> None:
        self.conn.execute("SELECT pg_advisory_unlock(%s)", (ADVISORY_LOCK_KEY,))

    def reap_stale(self) -> list[str]:
        """With the lock held, any `running` row belongs to a dead process: mark it failed (step `reap`)."""
        rows = self.conn.execute(
            "UPDATE batch_runs SET status = 'failed', failed_step = 'reap', completed_at = now(), "
            "error_message = 'stale run: its process ended before closing it (reaped by the next run)' "
            "WHERE status = 'running' RETURNING batch_run_id"
        ).fetchall()
        return [str(r[0]) for r in rows]

    def open_run(self, run_type: str, triggered_by: str, config_sha256: str | None,
                 code_version: str | None) -> tuple[str, datetime]:
        row = self.conn.execute(
            "INSERT INTO batch_runs (run_type, triggered_by, config_sha256, code_version) "
            "VALUES (%s::run_type, %s::run_trigger, %s, %s) RETURNING batch_run_id, started_at",
            (run_type, triggered_by, config_sha256, code_version),
        ).fetchone()
        return str(row[0]), row[1]

    def set_run_dir(self, batch_run_id: str, run_dir: str) -> None:
        self.conn.execute("UPDATE batch_runs SET run_dir = %s WHERE batch_run_id = %s", (run_dir, batch_run_id))

    def close_completed(self, batch_run_id: str, model_version_id: int | None = None) -> None:
        self.conn.execute(
            "UPDATE batch_runs SET status = 'completed', completed_at = now(), "
            "model_version_id = COALESCE(%s, model_version_id) WHERE batch_run_id = %s",
            (model_version_id, batch_run_id),
        )

    def close_failed(self, batch_run_id: str, failed_stage: str | None, failed_step: str | None,
                     message: str) -> None:
        self.conn.execute(
            "UPDATE batch_runs SET status = 'failed', completed_at = now(), failed_stage = %s, failed_step = %s, "
            "error_message = %s WHERE batch_run_id = %s",
            (failed_stage, failed_step, message[:2000], batch_run_id),
        )
```

- [ ] **Step 7: Migrate the main database and run the tests**

Run:
```bash
uv run python -c "
from churnguard.core.config import load_settings
from churnguard.core.db import apply_migrations, ensure_database
from churnguard.core.paths import Paths
s = load_settings()
for db in (s.pg_db, s.test_db, s.golden_db):
    ensure_database(s, db); print(db, apply_migrations(s, db, Paths().migrations_dir))"
uv run pytest tests/db -v
```
Expected: three lines like `churnguard ['0001_types_and_training_tables.sql', '0002_insert_only_triggers.sql', '0003_roles.sql']` (`[]` for a database already migrated), then `23 passed` (19 migration tests including 8 parameter cases, 4 run store tests).

- [ ] **Step 8: Commit**

```bash
git add db/migrations src/churnguard/core/db.py tests/conftest.py tests/db
git commit -q -m "feat(db): P1 migrations, roles, run store and DB fixtures

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---
### Task A9: `core/manifest.py` (format `churnguard.stage_manifest/2`)

**Files:**
- Create: `src/churnguard/core/manifest.py`
- Test: `tests/core/test_manifest.py`

- [ ] **Step 1: Write the failing test** `tests/core/test_manifest.py`

```python
import re

import numpy as np
import pytest

from churnguard.core.manifest import (
    MANIFEST_FORMAT,
    Manifest,
    StepRecord,
    db_entry,
    environment_info,
    error_block,
    file_entry,
    read_manifest,
    redact,
    to_jsonable,
    utc_now_iso,
)

ABC = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
KEYS = ["manifest_format", "stage", "stage_number", "run_id", "run_kind", "batch_run_id", "model_version", "status",
        "level", "started_at", "finished_at", "duration_ms", "code", "config", "environment", "inputs", "steps",
        "outputs", "metrics", "decisions", "checks", "warnings", "next", "error"]


def _manifest() -> Manifest:
    return Manifest(stage="stage1-data_cleaning", stage_number=1, run_id="20261220-101500_training_3f9a2c1d",
                    run_kind="training", batch_run_id="3f9a2c1d-5d1b-4f0e-9a43-0c2b8e61d7aa",
                    started_at="2026-12-20T10:15:01.204Z")


def test_level_only_goes_up():
    m = _manifest()
    m.raise_level("warn")
    m.raise_level("ok")
    assert m.level == "warn"
    m.raise_level("error")
    assert m.level == "error"
    with pytest.raises(ValueError):
        m.raise_level("fatal")


def test_to_dict_has_the_design_keys_in_order():
    m = _manifest()
    m.steps.append(StepRecord("families", "ok", "2,077 families", 88))
    m.metrics.update(rows_in=np.int64(5630), churn_rate=np.float64(0.16), nan_metric=float("nan"))
    d = m.to_dict()
    assert list(d) == KEYS
    assert d["manifest_format"] == MANIFEST_FORMAT == "churnguard.stage_manifest/2"
    assert d["steps"] == [{"name": "families", "status": "ok", "detail": "2,077 families", "duration_ms": 88}]
    assert d["metrics"] == {"rows_in": 5630, "churn_rate": 0.16, "nan_metric": None}


def test_write_and_read_round_trip(tmp_path):
    m = _manifest()
    path = m.write(tmp_path)
    assert path == tmp_path / "manifest.json"
    assert read_manifest(path)["run_id"] == m.run_id
    bad = tmp_path / "bad.json"
    bad.write_text('{"manifest_format": "other"}')
    with pytest.raises(ValueError):
        read_manifest(bad)


def test_file_and_db_entries(tmp_path):
    f = tmp_path / "clean.parquet"
    f.write_bytes(b"abc")
    assert file_entry(f, rel_path="clean.parquet", role="export", rows=2077, columns=21, primary=True) == {
        "kind": "file", "path": "clean.parquet", "sha256": ABC, "bytes": 3, "rows": 2077, "columns": 21,
        "role": "export", "primary": True}
    with pytest.raises(ValueError):
        file_entry(f, rel_path="clean.parquet", role="nonsense")
    assert db_entry("training_rows", role="truth", rows_written=0, verified_rows=2077, content_sha256="a" * 64,
                    columns=21) == {"kind": "db", "table": "training_rows", "role": "truth", "columns": 21,
                                    "rows_written": 0, "verified_rows": 2077, "content_sha256": "a" * 64}
    assert db_entry("training_rows", from_stage="stage1-data_cleaning", where="split = train", rows=1453) == {
        "kind": "db", "table": "training_rows", "from_stage": "stage1-data_cleaning", "filter": "split = train",
        "rows": 1453}


def test_redact_hides_secrets_and_url_passwords():
    text = "postgresql+psycopg2://churnguard_app:s3cr3t@postgres:5432/db failed; token s3cr3t"
    assert redact(text, ("s3cr3t",)) == "postgresql+psycopg2://churnguard_app:***@postgres:5432/db failed; token ***"
    assert redact("x://u:pw@h/db") == "x://u:***@h/db"


def test_error_block_redacts_and_keeps_the_tail():
    try:
        raise RuntimeError("password pw-9 rejected")
    except RuntimeError as exc:
        block = error_block(exc, "load", ("pw-9",))
    assert (block["type"], block["failed_step"], block["message"]) == ("RuntimeError", "load", "password *** rejected")
    assert 0 < len(block["traceback_tail"]) <= 30
    assert all("pw-9" not in line for line in block["traceback_tail"])


def test_environment_info_lists_the_stack():
    env = environment_info()
    assert env["python"].startswith("3.11")
    assert (env["xgboost"], env["scikit_learn"], env["pandas"]) == ("3.2.0", "1.7.2", "2.3.3")


def test_utc_now_iso_format():
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z", utc_now_iso())


def test_to_jsonable():
    assert to_jsonable({"a": np.array([1, 2]), 3: (np.bool_(True), float("inf"))}) == {"a": [1, 2], "3": [True, None]}
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/core/test_manifest.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'churnguard.core.manifest'`.

- [ ] **Step 3: Write `src/churnguard/core/manifest.py`**

```python
"""manifest.json, one schema for all nine stages: churnguard.stage_manifest/2 (STAGE_PIPELINE_PLAN.md 6.1).

Own output paths are relative to the stage folder, same-run inputs relative to the run folder, everything
else relative to the repo root. metrics is flat key -> number so the dashboard can chart it.
"""

from __future__ import annotations

import json
import math
import platform
import re
import traceback
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from churnguard.core.hashing import sha256_file

MANIFEST_FORMAT = "churnguard.stage_manifest/2"
LEVELS = ("ok", "warn", "critical", "error")
STEP_STATUSES = ("ok", "warn", "failed", "skipped")
ROLES = ("truth", "export", "artifact", "report", "copy", "moved")
_RANK = {level: i for i, level in enumerate(LEVELS)}
_URL_PASSWORD = re.compile(r"(\w+(?:\+\w+)?://[^:/@\s]+:)[^@\s]+@")
_STACK = (("numpy", "numpy"), ("pandas", "pandas"), ("scipy", "scipy"), ("scikit_learn", "scikit-learn"),
          ("xgboost", "xgboost"), ("optuna", "optuna"), ("mlflow_skinny", "mlflow-skinny"), ("pyarrow", "pyarrow"))


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def to_jsonable(obj: object) -> object:
    """JSON-safe copy: numpy to Python, NaN and inf to None, Path and dates to strings."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, bool | np.bool_):
        return bool(obj)
    if isinstance(obj, int | np.integer):
        return int(obj)
    if isinstance(obj, float | np.floating):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, datetime | date):
        return obj.isoformat()
    return obj


def redact(text: str, secrets: Sequence[str] = ()) -> str:
    for secret in secrets:
        if secret:
            text = text.replace(secret, "***")
    return _URL_PASSWORD.sub(r"\1***@", text)


@dataclass
class StepRecord:
    name: str
    status: str
    detail: str
    duration_ms: int

    def to_dict(self) -> dict:
        return {"name": self.name, "status": self.status, "detail": self.detail, "duration_ms": self.duration_ms}


@dataclass
class Manifest:
    stage: str
    stage_number: int
    run_id: str
    run_kind: str
    batch_run_id: str
    started_at: str
    model_version: str | None = None
    status: str = "running"
    level: str = "ok"
    finished_at: str | None = None
    duration_ms: int | None = None
    code: dict = field(default_factory=dict)
    config: dict = field(default_factory=dict)
    environment: dict = field(default_factory=dict)
    inputs: list[dict] = field(default_factory=list)
    steps: list[StepRecord] = field(default_factory=list)
    outputs: list[dict] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    decisions: list[dict] = field(default_factory=list)
    checks: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    next: list[dict] = field(default_factory=list)
    error: dict | None = None

    def raise_level(self, level: str) -> None:
        if level not in _RANK:
            raise ValueError(f"unknown level {level!r}; one of {LEVELS}")
        if _RANK[level] > _RANK[self.level]:
            self.level = level

    def to_dict(self) -> dict:
        return to_jsonable({
            "manifest_format": MANIFEST_FORMAT,
            "stage": self.stage,
            "stage_number": self.stage_number,
            "run_id": self.run_id,
            "run_kind": self.run_kind,
            "batch_run_id": self.batch_run_id,
            "model_version": self.model_version,
            "status": self.status,
            "level": self.level,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_ms": self.duration_ms,
            "code": self.code,
            "config": self.config,
            "environment": self.environment,
            "inputs": self.inputs,
            "steps": [s.to_dict() for s in self.steps],
            "outputs": self.outputs,
            "metrics": self.metrics,
            "decisions": self.decisions,
            "checks": self.checks,
            "warnings": self.warnings,
            "next": self.next,
            "error": self.error,
        })

    def write(self, folder: Path) -> Path:
        path = Path(folder) / "manifest.json"
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                        encoding="utf-8")
        return path


def read_manifest(path: Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("manifest_format") != MANIFEST_FORMAT:
        raise ValueError(f"{path}: not a {MANIFEST_FORMAT} file")
    return data


def file_entry(path: Path, *, rel_path: str, role: str | None = None, rows: int | None = None,
               columns: int | None = None, from_stage: str | None = None, primary: bool = False) -> dict:
    if role is not None and role not in ROLES:
        raise ValueError(f"unknown role {role!r}; one of {ROLES}")
    entry: dict = {"kind": "file", "path": rel_path, "sha256": sha256_file(path), "bytes": Path(path).stat().st_size}
    for key, value in (("rows", rows), ("columns", columns), ("from_stage", from_stage), ("role", role)):
        if value is not None:
            entry[key] = int(value) if key in ("rows", "columns") else value
    if primary:
        entry["primary"] = True
    return entry


def db_entry(table: str, *, role: str | None = None, from_stage: str | None = None, where: str | None = None,
             rows: int | None = None, columns: int | None = None, rows_written: int | None = None,
             verified_rows: int | None = None, content_sha256: str | None = None) -> dict:
    if role is not None and role not in ROLES:
        raise ValueError(f"unknown role {role!r}; one of {ROLES}")
    entry: dict = {"kind": "db", "table": table}
    for key, value in (("role", role), ("from_stage", from_stage), ("filter", where), ("rows", rows),
                       ("columns", columns), ("rows_written", rows_written), ("verified_rows", verified_rows),
                       ("content_sha256", content_sha256)):
        if value is not None:
            entry[key] = value
    return entry


def environment_info() -> dict:
    out: dict = {"python": platform.python_version()}
    for key, dist in _STACK:
        try:
            out[key] = version(dist)
        except PackageNotFoundError:
            out[key] = None
    return out


def error_block(exc: BaseException, failed_step: str | None, secrets: Sequence[str] = ()) -> dict:
    lines = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)).splitlines()[-30:]
    return {"type": type(exc).__name__, "message": redact(str(exc), secrets), "failed_step": failed_step,
            "traceback_tail": [redact(line, secrets) for line in lines]}
```

- [ ] **Step 4: Run the test**

Run: `uv run pytest tests/core/test_manifest.py -v`
Expected: `9 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/churnguard/core/manifest.py tests/core/test_manifest.py
git commit -q -m "feat(core): stage manifest format 2

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task A10: `core/events.py` (pipeline_events writer)

**Files:**
- Create: `src/churnguard/core/events.py`
- Test: `tests/core/test_events.py`

- [ ] **Step 1: Write the failing test** `tests/core/test_events.py`

```python
import numpy as np
import pytest

from churnguard.core.events import EventWriter, MemoryEventSink, PgEventSink, cap_payload


def test_seq_counts_up_and_steps_are_validated():
    sink = MemoryEventSink()
    w = EventWriter(sink, "b1")
    w.stage_start("stage0-ingest", "stage0-ingest started")
    w.step("stage0-ingest", "sha256", "ok", "sha256 db70f1e3 = pinned", {"sha256": "db70"}, 12)
    with pytest.raises(ValueError, match="not a step"):
        w.step("stage0-ingest", "families", "ok", "x")
    with pytest.raises(ValueError):
        w.step("stage0-ingest", "sha256", "fatal", "x")
    assert [(e.seq, e.kind, e.step) for e in sink.events] == [(1, "stage_start", None), (2, "step", "sha256")]
    assert sink.events[1].duration_ms == 12 and sink.events[1].batch_run_id == "b1"


def test_stage_end_payload_drops_decisions_and_checks():
    w = EventWriter(MemoryEventSink(), "b1")
    manifest = {"stage": "stage1-data_cleaning", "decisions": [1], "checks": [2], "metrics": {"rows_in": 5630}}
    e = w.stage_end("stage1-data_cleaning", "warn", "done", manifest, 914)
    assert e.payload == {"stage": "stage1-data_cleaning", "metrics": {"rows_in": 5630}}
    assert (e.kind, e.step, e.level) == ("stage_end", None, "warn")


def test_payload_is_capped_at_32_kb():
    capped = cap_payload({"x": "a" * 40_000, "y": 1})
    assert capped["truncated"] is True and capped["keys"] == ["x", "y"] and capped["original_bytes"] > 32 * 1024
    assert cap_payload({"n": np.int64(3)}) == {"n": 3}


def test_registry_and_reap_events():
    w = EventWriter(MemoryEventSink(), "b1")
    r = w.registry("stage5-evaluation_registry", 7, "v2.0.0 candidate -> staging",
                   {"from_stage": "candidate", "to_stage": "staging"})
    assert (r.kind, r.step, r.model_version_id, r.stage) == ("step", "registry", 7, "stage5-evaluation_registry")
    reap = w.reap("3f9a2c1d-5d1b-4f0e-9a43-0c2b8e61d7aa")
    assert (reap.stage, reap.step, reap.level) == (None, "reap", "critical")


@pytest.mark.db
def test_the_pg_sink_writes_rows(settings, test_db):
    from churnguard.core.db import PgRunStore, connect

    with connect(settings, "app", test_db, autocommit=True) as conn:
        store = PgRunStore(conn)
        run_id, _ = store.open_run("training", "manual", None, None)
        w = EventWriter(PgEventSink(conn), run_id)
        w.stage_start("stage0-ingest", "start")
        w.step("stage0-ingest", "check_file", "ok", "found", {"bytes": np.int64(555610)})
        store.close_completed(run_id)
        rows = conn.execute(
            "SELECT seq, stage, kind, step, level::text, payload FROM pipeline_events WHERE batch_run_id = %s "
            "ORDER BY seq", (run_id,)
        ).fetchall()
    assert rows == [(1, "stage0-ingest", "stage_start", None, "info", {}),
                    (2, "stage0-ingest", "step", "check_file", "ok", {"bytes": 555610})]
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/core/test_events.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'churnguard.core.events'`.

- [ ] **Step 3: Write `src/churnguard/core/events.py`**

```python
"""pipeline_events: stage_start, one step event per step, stage_end (STAGE_PIPELINE_PLAN.md 6.2).

PgEventSink writes on the run's autocommit connection, so events survive a stage whose data transaction
rolls back. MemoryEventSink keeps events in a list for tests.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Protocol

from psycopg.types.json import Jsonb

from churnguard.core.manifest import to_jsonable
from churnguard.core.stages import get_stage

EVENT_KINDS = ("stage_start", "step", "stage_end")
EVENT_LEVELS = ("info", "ok", "warn", "critical", "error")
PAYLOAD_CAP_BYTES = 32 * 1024


@dataclass(frozen=True)
class Event:
    batch_run_id: str | None
    seq: int | None
    stage: str | None
    kind: str
    step: str | None
    level: str
    message: str
    payload: dict = field(default_factory=dict)
    duration_ms: int | None = None
    model_version_id: int | None = None


class EventSink(Protocol):
    def write(self, event: Event) -> None: ...


class MemoryEventSink:
    def __init__(self) -> None:
        self.events: list[Event] = []

    def write(self, event: Event) -> None:
        self.events.append(event)


class PgEventSink:
    def __init__(self, conn) -> None:
        if not conn.autocommit:
            raise ValueError("PgEventSink needs an autocommit connection")
        self.conn = conn

    def write(self, event: Event) -> None:
        self.conn.execute(
            "INSERT INTO pipeline_events (batch_run_id, model_version_id, seq, stage, kind, step, level, message, "
            "payload, duration_ms) VALUES (%s, %s, %s, %s, %s, %s, %s::event_level, %s, %s, %s)",
            (event.batch_run_id, event.model_version_id, event.seq, event.stage, event.kind, event.step, event.level,
             event.message[:2000], Jsonb(event.payload), event.duration_ms),
        )


def cap_payload(payload: dict, cap: int = PAYLOAD_CAP_BYTES) -> dict:
    safe = to_jsonable(payload)
    size = len(json.dumps(safe, ensure_ascii=False).encode("utf-8"))
    if size <= cap:
        return safe
    return {"truncated": True, "original_bytes": size, "keys": sorted(safe)[:100]}


def manifest_payload(manifest: dict) -> dict:
    """The stage_end payload: the manifest without decisions and checks, capped at 32 KB."""
    return cap_payload({k: v for k, v in manifest.items() if k not in ("decisions", "checks")})


class EventWriter:
    """Numbers events per run (seq) and checks step names against core/stages.py."""

    def __init__(self, sink: EventSink, batch_run_id: str) -> None:
        self.sink = sink
        self.batch_run_id = batch_run_id
        self._seq = 0

    def _emit(self, *, stage: str | None, kind: str, step: str | None, level: str, message: str,
              payload: dict | None = None, duration_ms: int | None = None,
              model_version_id: int | None = None) -> Event:
        if kind not in EVENT_KINDS:
            raise ValueError(f"unknown event kind {kind!r}")
        if level not in EVENT_LEVELS:
            raise ValueError(f"unknown event level {level!r}")
        self._seq += 1
        event = Event(self.batch_run_id, self._seq, stage, kind, step, level, message, cap_payload(payload or {}),
                      duration_ms, model_version_id)
        self.sink.write(event)
        return event

    def stage_start(self, stage: str, message: str) -> Event:
        get_stage(stage)
        return self._emit(stage=stage, kind="stage_start", step=None, level="info", message=message)

    def step(self, stage: str, step: str, level: str, message: str, payload: dict | None = None,
             duration_ms: int | None = None) -> Event:
        if step not in get_stage(stage).steps:
            raise ValueError(f"{step!r} is not a step of {stage}")
        return self._emit(stage=stage, kind="step", step=step, level=level, message=message, payload=payload,
                          duration_ms=duration_ms)

    def stage_end(self, stage: str, level: str, message: str, manifest: dict, duration_ms: int | None) -> Event:
        return self._emit(stage=stage, kind="stage_end", step=None, level=level, message=message,
                          payload=manifest_payload(manifest), duration_ms=duration_ms)

    def registry(self, stage: str, model_version_id: int, message: str, payload: dict) -> Event:
        return self._emit(stage=stage, kind="step", step="registry", level="info", message=message, payload=payload,
                          model_version_id=model_version_id)

    def reap(self, reaped_batch_run_id: str) -> Event:
        return self._emit(stage=None, kind="step", step="reap", level="critical",
                          message=f"stale run {reaped_batch_run_id[:8]} reaped: its process ended before closing it",
                          payload={"reaped_batch_run_id": reaped_batch_run_id})
```

- [ ] **Step 4: Run the test**

Run: `uv run pytest tests/core/test_events.py -v`
Expected: `5 passed` (with `make up` done; without Postgres `4 passed, 1 skipped`).

- [ ] **Step 5: Commit**

```bash
git add src/churnguard/core/events.py tests/core/test_events.py
git commit -q -m "feat(core): pipeline_events writer with step vocabulary checks

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task A11: `core/render.py` (terminal blocks)

**Files:**
- Create: `src/churnguard/core/render.py`
- Test: `tests/core/test_render.py`

- [ ] **Step 1: Write the failing test** `tests/core/test_render.py`

```python
from io import StringIO

from churnguard.core.render import (
    TerminalRenderer,
    blocked_lines,
    fmt_duration,
    fmt_int,
    fmt_shape,
    footer_done,
    footer_failed,
    header_line,
    labelled,
    run_header,
    step_line,
    summary_lines,
)
from churnguard.core.stages import get_stage


def test_formatters():
    assert (fmt_int(5630), fmt_duration(914), fmt_shape(2077, 21), fmt_shape(None, 3)) == (
        "5,630", "0.9 s", "2,077 x 21", "")


def test_lines_match_the_design_examples():
    # Copied verbatim from STAGE_PIPELINE_PLAN.md section 8.3.
    assert header_line("stage1-data_cleaning", "training 2 of 6") == (
        "--- stage1-data_cleaning ---------------------------------------------- training 2 of 6")
    assert header_line("stage5-evaluation_registry", "training 6 of 6") == (
        "--- stage5-evaluation_registry ---------------------------------------- training 6 of 6")
    assert step_line("dedupe_id", "0 removed") == "  .. dedupe_id                0 removed"
    assert labelled("next", "stage2-eda reads x") == "  next    stage2-eda reads x"


def test_summary_lines_for_a_warn_stage():
    manifest = {
        "stage": "stage1-data_cleaning", "status": "completed", "level": "warn", "duration_ms": 914, "error": None,
        "inputs": [{"kind": "file", "path": "stage0-ingest/raw.parquet", "rows": 5630, "columns": 20,
                    "sha256": "7c1e" + "0" * 60}],
        "outputs": [
            {"kind": "db", "table": "training_rows", "rows_written": 0, "verified_rows": 2077, "role": "truth"},
            {"kind": "file", "path": "clean.parquet", "rows": 2077, "columns": 21, "sha256": "41b0" + "0" * 60,
             "role": "export", "primary": True},
            {"kind": "file", "path": "cleaning_report.json", "sha256": "1" * 64, "role": "report"},
            {"kind": "file", "path": "duplicate_families.csv", "rows": 3553, "columns": 6, "sha256": "9" * 64,
             "role": "report"},
        ],
        "next": [{"stage": "stage2-eda", "reads": ["training_rows (split = train, 1,453 rows)"]}],
        "warnings": ["duplicate-customer leak: 3,553 copies removed, 2,077 customers kept"],
    }
    assert summary_lines(manifest) == [
        "  input   stage0-ingest/raw.parquet                 5,630 x 20   sha256 7c1e...",
        "  output  stage1-data_cleaning/clean.parquet        2,077 x 21   sha256 41b0...",
        "  wrote   cleaning_report.json, duplicate_families.csv (3,553 rows), training_rows verified (2,077 rows)",
        "  next    stage2-eda reads training_rows (split = train, 1,453 rows)",
        "  status  WARN   0.9 s   duplicate-customer leak: 3,553 copies removed, 2,077 customers kept",
    ]


def test_a_failed_stage_shows_the_error_and_no_next():
    manifest = {
        "stage": "stage5-evaluation_registry", "status": "failed", "level": "error", "duration_ms": 500,
        "inputs": [], "warnings": [],
        "outputs": [{"kind": "file", "path": "golden_check.json", "sha256": "2" * 64, "role": "report"}],
        "next": [{"stage": "stage6-batch_scoring", "reads": ["model_versions"]}],
        "error": {"type": "GoldenMismatch", "message": "3 metrics differ from tests/golden/v2.0.0",
                  "failed_step": "golden_check", "traceback_tail": []},
    }
    assert summary_lines(manifest) == [
        "  error   GoldenMismatch: 3 metrics differ from tests/golden/v2.0.0",
        "  wrote   partial: golden_check.json",
        "  status  FAILED   0.5 s",
    ]


def test_run_header_blocked_lines_and_footers():
    assert run_header("run project", "training", "20261220-101500_training_3f9a2c1d", "5e1d0b77" + "0" * 56,
                      "45df6a0") == [
        "ChurnGuard run project   training 20261220-101500_training_3f9a2c1d   config 5e1d0b77   git 45df6a0",
        "run folder runs/20261220-101500_training_3f9a2c1d/",
    ]
    assert blocked_lines(["stage6-batch_scoring", "stage7-monitoring", "stage8-reporting"],
                         "stage5-evaluation_registry") == [
        "--- stage6-batch_scoring ---------------------------------------------- BLOCKED (stage5-evaluation_registry failed)",
        "--- stage7-monitoring ------------------------------------------------- BLOCKED",
        "--- stage8-reporting -------------------------------------------------- BLOCKED",
    ]
    assert footer_failed("20261221-090000_training_e5b8d210", "stage5-evaluation_registry", "make project") == (
        "run 20261221-090000_training_e5b8d210 FAILED at stage5-evaluation_registry, exit 1. Fix it, then: make project")
    assert footer_done("r1", "warn", 0) == "run r1 finished WARN, exit 0"


def test_the_renderer_prints_live_steps():
    out = StringIO()
    r = TerminalRenderer(out)
    r.stage_header(get_stage(0), "training", 1, 2)
    r.step("check_file", "data/raw/E_Commerce_Dataset.xlsx  555,610 bytes")
    assert out.getvalue().splitlines() == [
        "--- stage0-ingest ----------------------------------------------------- training 1 of 2",
        "  .. check_file               data/raw/E_Commerce_Dataset.xlsx  555,610 bytes",
    ]
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/core/test_render.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'churnguard.core.render'`.

- [ ] **Step 3: Write `src/churnguard/core/render.py`**

```python
"""Terminal blocks (STAGE_PIPELINE_PLAN.md 8.2-8.3), rendered from the stage contract, the live step lines
and the finished manifest. One header per stage, `..` step lines while it runs, then input / output / wrote /
next / status."""

from __future__ import annotations

import sys
import time
from typing import TextIO

from churnguard.core.stages import StageSpec

HEADER_WIDTH = 71
STATE_LABEL = {"ok": "OK", "warn": "WARN", "critical": "CRITICAL", "error": "FAILED"}


def fmt_int(n: int | float) -> str:
    return f"{int(n):,}"


def fmt_duration(ms: int | None) -> str:
    return f"{(ms or 0) / 1000:.1f} s"


def fmt_shape(rows: int | None, columns: int | None) -> str:
    return "" if rows is None or columns is None else f"{fmt_int(rows)} x {fmt_int(columns)}"


def header_line(name: str, right: str) -> str:
    left = f"--- {name} "
    return left + "-" * max(3, HEADER_WIDTH - len(left)) + " " + right


def step_line(name: str, detail: str) -> str:
    return f"  .. {name:<24} {detail}"


def labelled(label: str, text: str) -> str:
    return f"  {label:<7} {text}"


def _file_text(entry: dict, prefix: str = "") -> str:
    path = f"{prefix}{entry['path']}"
    sha = entry.get("sha256")
    if not sha:
        return path
    return f"{path:<41} {fmt_shape(entry.get('rows'), entry.get('columns')):<12} sha256 {sha[:4]}..."


def _db_text(entry: dict) -> str:
    table = entry["table"]
    if entry.get("rows_written"):
        return f"{table} +{fmt_int(entry['rows_written'])}"
    if entry.get("verified_rows") is not None:
        return f"{table} verified ({fmt_int(entry['verified_rows'])} rows)"
    where = f" ({entry['filter']})" if entry.get("filter") else ""
    rows = f" {fmt_int(entry['rows'])} rows" if entry.get("rows") is not None else ""
    return f"{table}{where}{rows}"


def _wrote_text(entry: dict) -> str:
    if entry.get("role") == "report" and entry.get("rows") is not None:
        return f"{entry['path']} ({fmt_int(entry['rows'])} rows)"
    return entry["path"]


def summary_lines(manifest: dict) -> list[str]:
    lines: list[str] = []
    stage = manifest["stage"]
    for i, entry in enumerate(manifest.get("inputs", [])):
        text = _file_text(entry) if entry["kind"] == "file" else _db_text(entry)
        lines.append(labelled("input" if i == 0 else "", text))
    if manifest.get("error"):
        err = manifest["error"]
        lines.append(labelled("error", f"{err['type']}: {err['message']}"))
    outputs = manifest.get("outputs", [])
    own = [o for o in outputs if o["kind"] == "file" and o.get("role") not in ("copy", "moved")]
    for i, entry in enumerate(o for o in own if o.get("primary")):
        lines.append(labelled("output" if i == 0 else "", _file_text(entry, prefix=f"{stage}/")))
    wrote = [_wrote_text(o) for o in own if not o.get("primary")]
    wrote += [_db_text(o) for o in outputs if o["kind"] == "db"]
    wrote += [f"{o['path']} ({o['role']})" for o in outputs if o["kind"] == "file" and o.get("role") in ("copy", "moved")]
    failed = manifest.get("status") == "failed"
    if wrote:
        lines.append(labelled("wrote", ("partial: " if failed else "") + ", ".join(wrote)))
    if not failed:
        for entry in manifest.get("next", []):
            lines.append(labelled("next", f"{entry['stage']} reads {', '.join(entry['reads'])}"))
    note = ""
    if manifest["level"] in ("warn", "critical") and manifest.get("warnings"):
        note = f"   {manifest['warnings'][0]}"
    lines.append(labelled("status", f"{STATE_LABEL[manifest['level']]}   {fmt_duration(manifest.get('duration_ms'))}{note}"))
    return lines


def run_header(label: str, run_kind: str, run_id: str, config_sha256: str, git_sha: str | None) -> list[str]:
    return [f"ChurnGuard {label}   {run_kind} {run_id}   config {config_sha256[:8]}   git {git_sha or 'unknown'}",
            f"run folder runs/{run_id}/"]


def blocked_lines(names: list[str], failed_stage: str) -> list[str]:
    return [header_line(n, f"BLOCKED ({failed_stage} failed)" if i == 0 else "BLOCKED") for i, n in enumerate(names)]


def footer_failed(run_id: str, stage: str, command: str) -> str:
    return f"run {run_id} FAILED at {stage}, exit 1. Fix it, then: {command}"


def footer_done(run_id: str, worst_level: str, exit_code: int) -> str:
    return f"run {run_id} finished {STATE_LABEL[worst_level]}, exit {exit_code}"


class TerminalRenderer:
    def __init__(self, out: TextIO | None = None, pace_seconds: float = 0.0) -> None:
        self.out = out if out is not None else sys.stdout
        self.pace = pace_seconds

    def lines(self, lines: list[str]) -> None:
        for line in lines:
            print(line, file=self.out, flush=True)

    def stage_header(self, spec: StageSpec, run_kind: str, position: int, total: int) -> None:
        self.lines([header_line(spec.name, f"{run_kind} {position} of {total}")])

    def step(self, name: str, detail: str) -> None:
        self.lines([step_line(name, detail)])
        if self.pace:
            time.sleep(self.pace)

    def stage_summary(self, manifest: dict) -> None:
        self.lines(summary_lines(manifest))
```

- [ ] **Step 4: Run the test**

Run: `uv run pytest tests/core/test_render.py -v`
Expected: `6 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/churnguard/core/render.py tests/core/test_render.py
git commit -q -m "feat(core): terminal block renderer

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task A12: `core/runner.py` (StageContext, run_training)

**Files:**
- Create: `src/churnguard/core/runner.py`, `tests/fakes.py`
- Test: `tests/core/test_runner.py`

- [ ] **Step 1: Write the test doubles** `tests/fakes.py`

```python
"""Test doubles for the runner: an in-memory run store and fake stage modules."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from types import SimpleNamespace

from churnguard.core.db import RunLocked


class MemoryRunStore:
    def __init__(self) -> None:
        self.locked = False
        self.runs: dict[str, dict] = {}
        self.stale: list[str] = []

    def acquire_lock(self) -> None:
        if self.locked:
            raise RunLocked("locked")
        self.locked = True

    def release_lock(self) -> None:
        self.locked = False

    def reap_stale(self) -> list[str]:
        out, self.stale = self.stale, []
        return out

    def open_run(self, run_type, triggered_by, config_sha256, code_version):
        batch_run_id = str(uuid.uuid4())
        self.runs[batch_run_id] = {"run_type": run_type, "status": "running", "config_sha256": config_sha256}
        return batch_run_id, datetime.now(UTC)

    def set_run_dir(self, batch_run_id, run_dir) -> None:
        self.runs[batch_run_id]["run_dir"] = run_dir

    def close_completed(self, batch_run_id, model_version_id=None) -> None:
        self.runs[batch_run_id]["status"] = "completed"

    def close_failed(self, batch_run_id, failed_stage, failed_step, message) -> None:
        self.runs[batch_run_id].update(status="failed", failed_stage=failed_stage, failed_step=failed_step,
                                       error_message=message)


def fake_loader(behaviours: dict):
    """Stage number -> callable(ctx). Stages without a behaviour run every step with detail '<step> done'."""

    def default(ctx):
        for name in ctx.spec.steps:
            with ctx.step(name) as s:
                s.detail = f"{name} done"

    def loader(spec):
        return SimpleNamespace(run=behaviours.get(spec.number, default))

    return loader
```

- [ ] **Step 2: Write the failing test** `tests/core/test_runner.py`

```python
from io import StringIO

import pytest
from fakes import MemoryRunStore, fake_loader

from churnguard.core.events import MemoryEventSink
from churnguard.core.manifest import read_manifest
from churnguard.core.paths import Paths
from churnguard.core.runner import RunOptions, StageFailed, load_stage_module, run_training
from churnguard.core.stages import get_stage

ABC = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def _run(tmp_path, behaviours=None, **opts):
    store, sink, out = MemoryRunStore(), MemoryEventSink(), StringIO()
    result = run_training(RunOptions(**opts), paths=Paths(work=tmp_path), out=out, run_store=store,
                          event_sink=sink, stage_loader=fake_loader(behaviours or {}))
    return result, store, sink, out.getvalue()


def test_a_clean_run_writes_one_folder_and_manifest_per_stage(tmp_path):
    result, store, _, _ = _run(tmp_path, to_stage=1)
    assert (result.exit_code, result.status) == (0, "completed")
    assert sorted(p.name for p in result.run_dir.iterdir()) == ["stage0-ingest", "stage1-data_cleaning"]
    m = read_manifest(result.run_dir / "stage1-data_cleaning" / "manifest.json")
    assert (m["status"], m["level"]) == ("completed", "ok")
    assert [s["name"] for s in m["steps"]] == list(get_stage(1).steps)
    assert m["config"]["section"] == "stage1-data_cleaning" and len(m["code"]["code_sha256"]) == 64
    assert store.runs[result.batch_run_id]["status"] == "completed"
    assert store.runs[result.batch_run_id]["run_dir"] == f"runs/{result.run_id}/"
    assert not store.locked


def test_events_are_sequenced_per_run(tmp_path):
    result, _, sink, _ = _run(tmp_path, to_stage=0)
    assert [(e.seq, e.kind, e.step) for e in sink.events] == [
        (1, "stage_start", None), (2, "step", "check_file"), (3, "step", "sha256"), (4, "step", "read_sheet"),
        (5, "step", "profile"), (6, "step", "write"), (7, "stage_end", None)]
    assert all(e.batch_run_id == result.batch_run_id for e in sink.events)


def test_terminal_output_has_the_header_blocks_and_footer(tmp_path):
    result, _, _, text = _run(tmp_path, to_stage=1)
    lines = text.splitlines()
    assert lines[0].startswith(f"ChurnGuard train   training {result.run_id}   config ")
    assert lines[1] == f"run folder runs/{result.run_id}/"
    assert lines[2] == "--- stage0-ingest ----------------------------------------------------- training 1 of 2"
    assert "  .. check_file               check_file done" in lines
    assert lines[-1] == f"run {result.run_id} finished OK, exit 0"


def test_a_failing_step_fails_the_stage_and_blocks_the_rest(tmp_path):
    def stage1(ctx):
        with ctx.step("schema") as s:
            s.detail = "20 columns present"
        with ctx.step("families"):
            raise StageFailed("family rule found 2,076 families, expected 2,077")

    result, store, sink, text = _run(tmp_path, {1: stage1})
    assert (result.exit_code, result.failed_stage) == (1, "stage1-data_cleaning")
    m = read_manifest(result.run_dir / "stage1-data_cleaning" / "manifest.json")
    assert (m["status"], m["level"]) == ("failed", "error")
    assert (m["error"]["failed_step"], m["error"]["type"]) == ("families", "StageFailed")
    assert m["steps"][-1]["status"] == "failed"
    row = store.runs[result.batch_run_id]
    assert (row["status"], row["failed_stage"], row["failed_step"]) == ("failed", "stage1-data_cleaning", "families")
    lines = text.splitlines()
    assert lines[-5] == ("--- stage2-eda -------------------------------------------------------- "
                         "BLOCKED (stage1-data_cleaning failed)")
    assert lines[-2].startswith("--- stage5-evaluation_registry ") and lines[-2].endswith(" BLOCKED")
    assert lines[-1] == f"run {result.run_id} FAILED at stage1-data_cleaning, exit 1. Fix it, then: make train"
    assert (sink.events[-1].kind, sink.events[-1].level) == ("stage_end", "error")
    assert not (result.run_dir / "stage2-eda").exists()


def test_an_unexpected_exception_is_recorded_with_its_step(tmp_path):
    def stage0(ctx):
        with ctx.step("check_file"):
            raise ZeroDivisionError("boom")

    result, *_ = _run(tmp_path, {0: stage0}, to_stage=0)
    m = read_manifest(result.run_dir / "stage0-ingest" / "manifest.json")
    assert result.exit_code == 1
    assert (m["error"]["type"], m["error"]["failed_step"]) == ("ZeroDivisionError", "check_file")


def test_an_unknown_step_name_fails_the_stage(tmp_path):
    def stage0(ctx):
        with ctx.step("families"):
            pass

    result, *_ = _run(tmp_path, {0: stage0}, to_stage=0)
    assert result.exit_code == 1


def test_warnings_raise_the_level_and_an_alert_sets_exit_2(tmp_path):
    def stage0(ctx):
        with ctx.step("check_file") as s:
            s.warn("odd but fine")
        ctx.warn("something to look at")
        ctx.alert = True

    result, *_ = _run(tmp_path, {0: stage0}, to_stage=0)
    assert result.exit_code == 2 and result.levels == {"stage0-ingest": "warn"}


def test_input_file_checks_the_producing_manifest(tmp_path):
    def stage0(ctx):
        ctx.out("raw.parquet").write_bytes(b"abc")
        ctx.add_output_file("raw.parquet", role="artifact", rows=1, columns=1, primary=True)

    def stage1(ctx):
        path = ctx.input_file("stage0-ingest", "raw.parquet")
        assert path.read_bytes() == b"abc"
        path.write_bytes(b"tampered")
        ctx.input_file("stage0-ingest", "raw.parquet")

    result, *_ = _run(tmp_path, {0: stage0, 1: stage1}, to_stage=1)
    m = read_manifest(result.run_dir / "stage1-data_cleaning" / "manifest.json")
    assert m["inputs"][0] == {"kind": "file", "path": "stage0-ingest/raw.parquet", "from_stage": "stage0-ingest",
                              "sha256": ABC, "rows": 1, "columns": 1}
    assert "differs from its manifest" in m["error"]["message"]


def test_a_missing_stage_module_fails_cleanly():
    with pytest.raises(StageFailed, match="not built yet"):
        load_stage_module(get_stage(8))


def test_reaped_runs_get_a_reap_event(tmp_path):
    store, sink = MemoryRunStore(), MemoryEventSink()
    store.stale = ["3f9a2c1d-5d1b-4f0e-9a43-0c2b8e61d7aa"]
    run_training(RunOptions(to_stage=0), paths=Paths(work=tmp_path), out=StringIO(), run_store=store,
                 event_sink=sink, stage_loader=fake_loader({}))
    assert (sink.events[0].seq, sink.events[0].stage, sink.events[0].step) == (1, None, "reap")
```

- [ ] **Step 3: Run it to see it fail**

Run: `uv run pytest tests/core/test_runner.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'churnguard.core.runner'`.

- [ ] **Step 4: Write `src/churnguard/core/runner.py`**

```python
"""The stage runner: one batch_runs row and one run folder per run, one subfolder and manifest per stage.

run_training() runs stages 0 to 5 (or up to --to N). Each stage module exposes run(ctx). The StageContext
records steps, inputs, outputs, metrics, decisions, checks and warnings into the stage manifest, writes a
pipeline_events row per step and prints the terminal block. A stage that raises ends FAILED; its manifest is
still written and every later stage prints BLOCKED.
"""

from __future__ import annotations

import importlib
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Protocol, TextIO

import churnguard
from churnguard.core.config import ModelConfig, Settings, load_model_config, load_settings
from churnguard.core.events import EventSink, EventWriter, PgEventSink
from churnguard.core.hashing import code_sha256, git_info, sha256_file
from churnguard.core.manifest import (
    Manifest,
    StepRecord,
    db_entry,
    environment_info,
    error_block,
    file_entry,
    read_manifest,
    utc_now_iso,
)
from churnguard.core.paths import Paths, make_run_id
from churnguard.core.render import TerminalRenderer, blocked_lines, footer_done, footer_failed, run_header
from churnguard.core.stages import RUN_KINDS, StageSpec, stages_for

if TYPE_CHECKING:
    import pandas as pd

EXIT_OK, EXIT_ERROR, EXIT_ALERT = 0, 1, 2
HEADER_LABEL = {"project": "run project"}
_LEVEL_RANK = {"ok": 0, "warn": 1, "critical": 2, "error": 3}
_STEP_EVENT_LEVEL = {"ok": "ok", "warn": "warn", "skipped": "info"}


class StageFailed(Exception):
    """An expected failure inside a stage; the message is shown to the user as it is."""

    def __init__(self, message: str, failed_step: str | None = None, error_type: str | None = None) -> None:
        super().__init__(message)
        self.failed_step = failed_step
        self.error_type = error_type


class RunStore(Protocol):
    def acquire_lock(self) -> None: ...
    def release_lock(self) -> None: ...
    def reap_stale(self) -> list[str]: ...
    def open_run(self, run_type: str, triggered_by: str, config_sha256: str | None,
                 code_version: str | None) -> tuple: ...
    def set_run_dir(self, batch_run_id: str, run_dir: str) -> None: ...
    def close_completed(self, batch_run_id: str, model_version_id: int | None = None) -> None: ...
    def close_failed(self, batch_run_id: str, failed_stage: str | None, failed_step: str | None,
                     message: str) -> None: ...


@dataclass(frozen=True)
class RunOptions:
    tune: bool = False
    to_stage: int | None = None
    pace_seconds: float = 0.0
    database: str = "main"        # main | test | golden
    mlflow: bool = True
    config_overrides: Mapping | None = None
    command: str = "train"        # header label and the "Fix it, then: make <command>" footer


@dataclass(frozen=True)
class RunInfo:
    run_id: str
    batch_run_id: str
    run_kind: str
    run_dir: Path
    options: RunOptions
    code: dict


@dataclass
class RunResult:
    run_id: str
    batch_run_id: str
    run_dir: Path
    status: str
    exit_code: int
    levels: dict[str, str] = field(default_factory=dict)
    failed_stage: str | None = None
    model_version_id: int | None = None


class StepHandle:
    def __init__(self, name: str) -> None:
        self.name = name
        self.detail = ""
        self.status = "ok"
        self.payload: dict = {}

    def warn(self, detail: str | None = None) -> None:
        self.status = "warn"
        if detail is not None:
            self.detail = detail

    def skip(self, detail: str) -> None:
        self.status = "skipped"
        self.detail = detail


class StageContext:
    """What a stage sees: its config section, folder, inputs from earlier stages, and the manifest it fills."""

    def __init__(self, *, spec: StageSpec, run: RunInfo, paths: Paths, config: ModelConfig,
                 settings: Settings | None, events: EventWriter, renderer: TerminalRenderer,
                 manifest: Manifest) -> None:
        self.spec = spec
        self.run = run
        self.paths = paths
        self.config = config
        self.settings = settings
        self.events = events
        self.renderer = renderer
        self.manifest = manifest
        self.folder = paths.stage_dir(run.run_id, spec.name)
        self.alert = False
        self.model_version_id: int | None = None

    @property
    def section(self) -> dict:
        return self.config.section(self.spec.name)

    @property
    def options(self) -> RunOptions:
        return self.run.options

    @contextmanager
    def step(self, name: str) -> Iterator[StepHandle]:
        if name not in self.spec.steps:
            raise ValueError(f"{name!r} is not a step of {self.spec.name}")
        handle = StepHandle(name)
        t0 = time.perf_counter()
        try:
            yield handle
        except Exception as exc:
            ms = int((time.perf_counter() - t0) * 1000)
            detail = f"FAILED: {exc}"
            if getattr(exc, "failed_step", None) is None:
                try:
                    exc.failed_step = name
                except AttributeError:
                    pass
            self.manifest.steps.append(StepRecord(name, "failed", detail, ms))
            self.events.step(self.spec.name, name, "error", detail, handle.payload, ms)
            self.renderer.step(name, detail)
            raise
        ms = int((time.perf_counter() - t0) * 1000)
        self.manifest.steps.append(StepRecord(name, handle.status, handle.detail, ms))
        if handle.status == "warn":
            self.manifest.raise_level("warn")
        self.events.step(self.spec.name, name, _STEP_EVENT_LEVEL[handle.status], handle.detail, handle.payload, ms)
        self.renderer.step(name, handle.detail)

    # -- outputs ------------------------------------------------------------------------------------------------
    def out(self, filename: str) -> Path:
        return self.folder / filename

    def add_output_file(self, filename: str, *, role: str, rows: int | None = None, columns: int | None = None,
                        primary: bool = False) -> dict:
        entry = file_entry(self.out(filename), rel_path=filename, role=role, rows=rows, columns=columns,
                           primary=primary)
        self.manifest.outputs.append(entry)
        return entry

    def add_output_external(self, path: Path, *, role: str, **extra: object) -> dict:
        path = Path(path)
        if path.is_file():
            entry = file_entry(path, rel_path=self.paths.rel(path), role=role)
        else:
            entry = {"kind": "file", "path": self.paths.rel(path).rstrip("/") + "/", "role": role}
        entry.update(extra)
        self.manifest.outputs.append(entry)
        return entry

    def add_output_db(self, table: str, *, role: str, **fields: object) -> dict:
        entry = db_entry(table, role=role, **fields)
        self.manifest.outputs.append(entry)
        return entry

    # -- inputs -------------------------------------------------------------------------------------------------
    def stage_manifest(self, stage_name: str) -> dict:
        path = self.paths.stage_dir(self.run.run_id, stage_name) / "manifest.json"
        if not path.exists():
            raise StageFailed(f"{stage_name} has no manifest in this run ({self.paths.rel(path)})")
        return read_manifest(path)

    def input_file(self, stage_name: str, filename: str) -> Path:
        """Path of an earlier stage's output after checking its sha256 against that stage's manifest."""
        manifest = self.stage_manifest(stage_name)
        entry = next((o for o in manifest["outputs"] if o.get("kind") == "file" and o.get("path") == filename), None)
        if entry is None:
            raise StageFailed(f"{stage_name}/{filename} is not listed in that stage's manifest")
        path = self.paths.stage_dir(self.run.run_id, stage_name) / filename
        digest = sha256_file(path)
        if digest != entry["sha256"]:
            raise StageFailed(f"{stage_name}/{filename} sha256 {digest[:8]} differs from its manifest "
                              f"({entry['sha256'][:8]})")
        record: dict = {"kind": "file", "path": f"{stage_name}/{filename}", "from_stage": stage_name, "sha256": digest}
        for key in ("rows", "columns"):
            if key in entry:
                record[key] = entry[key]
        self.manifest.inputs.append(record)
        return path

    def record_input(self, entry: dict) -> None:
        self.manifest.inputs.append(entry)

    @property
    def dataset_sha256(self) -> str:
        return self.stage_manifest("stage0-ingest")["inputs"][0]["sha256"]

    def training_rows(self, splits: Sequence[str] = ("train", "val", "test")) -> dict[str, pd.DataFrame]:
        """training_rows in split order (section 0.3), after checking the content hash from stage 1."""
        from churnguard.core.training_rows import TrainingRowsMismatch, content_sha256, load_frame, ordered_splits

        stage1 = self.stage_manifest("stage1-data_cleaning")
        entry = next(o for o in stage1["outputs"] if o.get("kind") == "db" and o.get("table") == "training_rows")
        with self.connect() as conn:
            frame = load_frame(conn, self.dataset_sha256)
        digest = content_sha256(frame)
        if digest != entry["content_sha256"]:
            raise StageFailed(f"training_rows content sha256 {digest[:8]} differs from the stage1-data_cleaning "
                              f"manifest ({entry['content_sha256'][:8]}); start a new run with make train")
        try:
            parts = ordered_splits(frame, self.config.section("stage1-data_cleaning")["split"])
        except TrainingRowsMismatch as exc:
            raise StageFailed(str(exc)) from exc
        for name in splits:
            self.record_input(db_entry("training_rows", from_stage="stage1-data_cleaning", where=f"split = {name}",
                                       rows=len(parts[name]), columns=len(parts[name].columns),
                                       content_sha256=digest))
        return {name: parts[name] for name in splits}

    # -- facts --------------------------------------------------------------------------------------------------
    def metrics(self, **values: object) -> None:
        self.manifest.metrics.update(values)

    def decision(self, subject: str, decision: str, rule: str, evidence: str) -> None:
        self.manifest.decisions.append({"subject": subject, "decision": decision, "rule": rule, "evidence": evidence})

    def check(self, name: str, status: str, value: object = None, expected: object = None) -> None:
        if status not in ("pass", "warn", "fail"):
            raise ValueError(f"unknown check status {status!r}")
        self.manifest.checks.append({"name": name, "status": status, "value": value, "expected": expected})

    def warn(self, message: str) -> None:
        self.manifest.warnings.append(message)
        self.manifest.raise_level("warn")

    def critical(self, message: str) -> None:
        self.manifest.warnings.append(message)
        self.manifest.raise_level("critical")

    def set_next(self, stage: str, reads: Sequence[str]) -> None:
        self.manifest.next.append({"stage": stage, "reads": list(reads)})

    def connect(self, role: str = "app", autocommit: bool = False):
        if self.settings is None:
            raise StageFailed("this run has no database settings")
        from churnguard.core.db import connect

        return connect(self.settings, role, self.settings.database(self.options.database), autocommit)


StageLoader = Callable[[StageSpec], ModuleType]


def load_stage_module(spec: StageSpec) -> ModuleType:
    name = f"churnguard.stages.{spec.package}.stage"
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name in (name, f"churnguard.stages.{spec.package}"):
            raise StageFailed(f"{spec.name} is not built yet: src/churnguard/stages/{spec.package}/stage.py "
                              "is missing") from None
        raise


def code_info(paths: Paths) -> dict:
    package_dir = Path(churnguard.__file__).resolve().parent
    return {"code_sha256": code_sha256(package_dir), **git_info(paths.repo), "package_version": churnguard.__version__}


def _run_stage(spec: StageSpec, run: RunInfo, paths: Paths, config: ModelConfig, settings: Settings | None,
               events: EventWriter, renderer: TerminalRenderer, position: int, total: int,
               stage_loader: StageLoader) -> tuple[Manifest, StageContext]:
    folder = paths.stage_dir(run.run_id, spec.name)
    folder.mkdir(parents=True)
    manifest = Manifest(
        stage=spec.name, stage_number=spec.number, run_id=run.run_id, run_kind=run.run_kind,
        batch_run_id=run.batch_run_id, started_at=utc_now_iso(), code=dict(run.code),
        config={"file": spec.config_files[0], "section": spec.name, "section_sha256": config.section_sha256(spec.name),
                "config_sha256": config.config_sha256},
        environment=environment_info(),
    )
    ctx = StageContext(spec=spec, run=run, paths=paths, config=config, settings=settings, events=events,
                       renderer=renderer, manifest=manifest)
    renderer.stage_header(spec, run.run_kind, position, total)
    events.stage_start(spec.name, f"{spec.name} started")
    t0 = time.perf_counter()
    try:
        stage_loader(spec).run(ctx)
        manifest.status = "completed"
    except Exception as exc:
        manifest.status = "failed"
        manifest.level = "error"
        manifest.error = error_block(exc, getattr(exc, "failed_step", None), settings.secrets() if settings else ())
        if isinstance(exc, StageFailed) and exc.error_type:
            manifest.error["type"] = exc.error_type
        for entry in manifest.outputs:
            entry["partial"] = True
    manifest.finished_at = utc_now_iso()
    manifest.duration_ms = int((time.perf_counter() - t0) * 1000)
    data = manifest.to_dict()
    manifest.write(folder)
    first_warning = f": {data['warnings'][0]}" if data["warnings"] else ""
    events.stage_end(spec.name, manifest.level, f"{spec.name} {manifest.status}{first_warning}", data,
                     manifest.duration_ms)
    renderer.stage_summary(data)
    return manifest, ctx


def run_training(options: RunOptions | None = None, *, settings: Settings | None = None, paths: Paths | None = None,
                 out: TextIO | None = None, run_store: RunStore | None = None, event_sink: EventSink | None = None,
                 stage_loader: StageLoader = load_stage_module) -> RunResult:
    options = options or RunOptions()
    paths = paths or Paths()
    if options.to_stage is not None and options.to_stage not in RUN_KINDS["training"]:
        raise ValueError(f"--to {options.to_stage}: a training run has stages 0 to 5")
    config = load_model_config(paths.model_config, options.config_overrides)
    renderer = TerminalRenderer(out, options.pace_seconds)
    specs = [s for s in stages_for("training") if options.to_stage is None or s.number <= options.to_stage]
    conn = None
    if run_store is None or event_sink is None:
        from churnguard.core.db import PgRunStore, connect

        settings = settings or load_settings()
        conn = connect(settings, "app", settings.database(options.database), autocommit=True)
        run_store = run_store or PgRunStore(conn)
        event_sink = event_sink or PgEventSink(conn)
    code = code_info(paths)
    run_store.acquire_lock()
    try:
        reaped = run_store.reap_stale()
        batch_run_id, started_at = run_store.open_run("training", "manual", config.config_sha256, code.get("git_sha"))
        run_id = make_run_id("training", batch_run_id, started_at)
        run_dir = paths.run_dir(run_id)
        run_dir.mkdir(parents=True)
        run_store.set_run_dir(batch_run_id, f"runs/{run_id}/")
        run = RunInfo(run_id, batch_run_id, "training", run_dir, options, code)
        events = EventWriter(event_sink, batch_run_id)
        for stale in reaped:
            events.reap(stale)
        renderer.lines(run_header(HEADER_LABEL.get(options.command, options.command), "training", run_id,
                                  config.config_sha256, code.get("git_sha")))
        levels: dict[str, str] = {}
        alert = False
        model_version_id = None
        for position, spec in enumerate(specs, start=1):
            manifest, ctx = _run_stage(spec, run, paths, config, settings, events, renderer, position, len(specs),
                                       stage_loader)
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


def run_project(options: RunOptions | None = None, **kwargs: object) -> RunResult:
    """Run project. In P1 it is the training run; stages 6 to 8 arrive in P3 and P4."""
    result = run_training(replace(options or RunOptions(), command="project"), **kwargs)
    TerminalRenderer(kwargs.get("out")).lines(["stages 6 to 8 (scoring) arrive in P3 and P4; "
                                               "until then `make project` runs training only"])
    return result
```

- [ ] **Step 5: Run the test**

Run: `uv run pytest tests/core/test_runner.py -v`
Expected: `10 passed`.

- [ ] **Step 6: Commit**

```bash
git add src/churnguard/core/runner.py tests/fakes.py tests/core/test_runner.py
git commit -q -m "feat(core): stage runner with manifests, events, blocks and exit codes

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task A13: CLI `python -m churnguard`

**Files:**
- Create: `src/churnguard/cli.py`, `src/churnguard/__main__.py`
- Test: `tests/core/test_cli.py`

- [ ] **Step 1: Write the failing test** `tests/core/test_cli.py`

```python
from io import StringIO

import pytest

from churnguard.cli import build_parser, main
from churnguard.core.manifest import Manifest
from churnguard.core.paths import Paths


def test_to_accepts_every_stage_spelling():
    parser = build_parser()
    for ref in ("3", "stage3", "stage3-feature_engineering"):
        assert parser.parse_args(["train", "--to", ref]).to == 3


def test_to_refuses_a_non_training_stage(capsys):
    with pytest.raises(SystemExit):
        build_parser().parse_args(["train", "--to", "stage6"])
    assert "not a training stage" in capsys.readouterr().err


def test_status_prints_the_stage_table(tmp_path):
    run_dir = tmp_path / "runs" / "20261220-101500_training_3f9a2c1d"
    for number, name, level in ((0, "stage0-ingest", "ok"), (1, "stage1-data_cleaning", "warn")):
        m = Manifest(stage=name, stage_number=number, run_id=run_dir.name, run_kind="training", batch_run_id="b",
                     started_at="t", status="completed", level=level, duration_ms=900)
        if level == "warn":
            m.warnings.append("duplicate-customer leak")
        (run_dir / name).mkdir(parents=True)
        m.write(run_dir / name)
    out = StringIO()
    assert main(["status"], out=out, paths=Paths(work=tmp_path)) == 0
    assert out.getvalue().splitlines() == [
        "run 20261220-101500_training_3f9a2c1d",
        "  stage0-ingest                OK          0.9 s",
        "  stage1-data_cleaning         WARN        0.9 s   duplicate-customer leak",
    ]


def test_status_without_runs(tmp_path):
    out = StringIO()
    assert main(["status"], out=out, paths=Paths(work=tmp_path)) == 1
    assert "no runs yet" in out.getvalue()


def test_reset_needs_yes():
    out = StringIO()
    assert main(["db", "reset-training-data"], out=out) == 1
    assert "refusing without --yes" in out.getvalue()


def test_database_problems_are_one_line_errors(monkeypatch):
    monkeypatch.setenv("CHURNGUARD_PG_PORT", "1")  # nothing listens there; without .env it is a settings error
    out = StringIO()
    assert main(["db", "migrate"], out=out) == 1
    assert out.getvalue().startswith("error: ") and "Traceback" not in out.getvalue()
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/core/test_cli.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'churnguard.cli'`.

- [ ] **Step 3: Write `src/churnguard/cli.py`**

```python
"""Command line: python -m churnguard train|run|status|db (test-golden and pin-golden come in C11 and C12)."""

from __future__ import annotations

import argparse
import sys
from typing import TextIO

from churnguard.core.config import SettingsError
from churnguard.core.paths import Paths
from churnguard.core.stages import RUN_KINDS, STAGES, get_stage


def _training_stage(text: str) -> int:
    try:
        spec = get_stage(text)
    except KeyError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
    if spec.number not in RUN_KINDS["training"]:
        raise argparse.ArgumentTypeError(f"{spec.name} is not a training stage (0-5)")
    return spec.number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="churnguard", description="ChurnGuard local pipeline")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in (("train", "training run: stages 0 to 5"),
                       ("run", "Run project (training until the scoring stages exist)")):
        sp = sub.add_parser(name, help=text)
        sp.add_argument("--tune", action="store_true", help="Optuna re-tune; registers the next free minor version")
        sp.add_argument("--pace", type=float, default=0.0, metavar="SECONDS", help="pause after each step line")
        sp.add_argument("--no-mlflow", action="store_true", help="do not log to MLflow")
        if name == "train":
            sp.add_argument("--to", type=_training_stage, default=None, metavar="N",
                            help="stop after stage N (3, stage3 or stage3-feature_engineering)")
    status = sub.add_parser("status", help="stage table of a run, read from its manifests")
    status.add_argument("run_id", nargs="?")
    db = sub.add_parser("db", help="database maintenance")
    dbsub = db.add_subparsers(dest="db_command", required=True)
    migrate = dbsub.add_parser("migrate", help="create the databases if needed and apply new migrations")
    migrate.add_argument("--database", choices=["main", "test", "golden", "all"], default="main")
    reset = dbsub.add_parser("reset-training-data", help="empty training_rows and feature_stats (development)")
    reset.add_argument("--yes", action="store_true")
    reset.add_argument("--database", choices=["main", "test", "golden"], default="main")
    return parser


def _cmd_train(args: argparse.Namespace, out: TextIO, paths: Paths, command: str) -> int:
    from churnguard.core.runner import RunOptions, run_project, run_training

    options = RunOptions(tune=args.tune, to_stage=getattr(args, "to", None), pace_seconds=args.pace,
                         mlflow=not args.no_mlflow, command=command)
    runner = run_project if command == "project" else run_training
    return runner(options, out=out, paths=paths).exit_code


def _cmd_status(args: argparse.Namespace, out: TextIO, paths: Paths) -> int:
    from churnguard.core.manifest import read_manifest
    from churnguard.core.render import STATE_LABEL, fmt_duration

    runs = paths.runs_dir
    if args.run_id:
        run_dir = runs / args.run_id
    else:
        found = sorted(p for p in runs.glob("*_*_*") if p.is_dir()) if runs.exists() else []
        if not found:
            print("no runs yet: run `make train`", file=out)
            return 1
        run_dir = found[-1]
    if not run_dir.is_dir():
        print(f"no run folder {run_dir.name}", file=out)
        return 1
    print(f"run {run_dir.name}", file=out)
    for spec in STAGES:
        path = run_dir / spec.name / "manifest.json"
        if not path.exists():
            continue
        m = read_manifest(path)
        note = m["warnings"][0] if m["warnings"] else (m["error"]["message"] if m.get("error") else "")
        line = f"  {spec.name:<28} {STATE_LABEL[m['level']]:<8} {fmt_duration(m['duration_ms']):>8}   {note}"
        print(line.rstrip(), file=out)
    return 0


def _cmd_db(args: argparse.Namespace, out: TextIO, paths: Paths) -> int:
    if args.db_command == "reset-training-data" and not args.yes:
        print("refusing without --yes: this empties training_rows and feature_stats (development only)", file=out)
        return 1
    from churnguard.core.config import load_settings
    from churnguard.core.db import apply_migrations, ensure_database, reset_training_data

    s = load_settings()
    if args.db_command == "migrate":
        for which in (["main", "test", "golden"] if args.database == "all" else [args.database]):
            name = s.database(which)
            created = ensure_database(s, name)
            applied = apply_migrations(s, name, paths.migrations_dir)
            listed = f": {', '.join(applied)}" if applied else ""
            print(f"{name}: {'created, ' if created else ''}{len(applied)} migration(s) applied{listed}", file=out)
        return 0
    name = s.database(args.database)
    counts = reset_training_data(s, name)
    print(f"{name}: emptied training_rows ({counts['training_rows']} rows) and feature_stats "
          f"({counts['feature_stats']} rows); now run `make train`", file=out)
    return 0


def main(argv: list[str] | None = None, out: TextIO | None = None, paths: Paths | None = None) -> int:
    out = out or sys.stdout
    paths = paths or Paths()
    args = build_parser().parse_args(argv)
    from churnguard.core.db import DatabaseUnavailable, RunLocked

    try:
        if args.command == "train":
            return _cmd_train(args, out, paths, "train")
        if args.command == "run":
            return _cmd_train(args, out, paths, "project")
        if args.command == "status":
            return _cmd_status(args, out, paths)
        if args.command == "db":
            return _cmd_db(args, out, paths)
    except (SettingsError, DatabaseUnavailable, RunLocked) as exc:
        print(f"error: {exc}", file=out)
        return 1
    return 1
```

`src/churnguard/__main__.py`:
```python
from churnguard.cli import main

raise SystemExit(main())
```

- [ ] **Step 4: Run the test and the real CLI**

Run:
```bash
uv run pytest tests/core/test_cli.py -v
uv run python -m churnguard --help
```
Expected: `6 passed`; the help lists `train`, `run`, `status`, `db`.

- [ ] **Step 5: Commit**

```bash
git add src/churnguard/cli.py src/churnguard/__main__.py tests/core/test_cli.py
git commit -q -m "feat: churnguard CLI (train, run, status, db)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task A14: Makefile, CI workflow, README

**Files:**
- Create: `Makefile`, `.github/workflows/ci.yml`
- Modify: `README.md` (rewrite)

- [ ] **Step 1: Write `Makefile`** (recipe lines start with a TAB)

```make
# ChurnGuard P0/P1 targets. Every Python command runs in the uv venv.
SHELL := /bin/bash
.DEFAULT_GOAL := help
UV ?= uv
CG = $(UV) run python -m churnguard
COMPOSE = docker compose --project-directory . --env-file .env -f infra/docker-compose.yml

.PHONY: help env sync up down migrate train data eda project status test test-golden lint fmt reset-training-data

help:
	@echo "setup:    make env | sync | up | down | migrate"
	@echo "pipeline: make train [TUNE=1] | data | eda | project | status [RUN=<run_id>]"
	@echo "checks:   make test | test-golden | lint | fmt"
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

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

fmt:
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

reset-training-data:
	$(CG) db reset-training-data --yes
```

- [ ] **Step 2: Write `.github/workflows/ci.yml`**

```yaml
name: ci
on:
  push:
  pull_request:
jobs:
  test:
    runs-on: ubuntu-24.04
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v6
        with:
          version: "0.13.7"
          enable-cache: true
      - name: Python 3.11 and the locked environment
        run: |
          uv python install 3.11
          uv sync --frozen
      - name: Lint
        run: |
          uv run ruff check .
          uv run ruff format --check .
      - name: Tests (db, data and mlflow tests skip without Postgres, the Kaggle file and MLflow)
        run: uv run pytest
```

- [ ] **Step 3: Rewrite `README.md`**

```markdown
# ChurnGuard

Churn prediction with a small, fully local MLOps pipeline: Postgres 16 and MLflow in Docker, a
nine-stage pipeline where every stage writes its own folder and `manifest.json`, and a terminal view of
each stage as it runs. No cloud services.

## Quick start

    make env       # writes .env with random passwords (never committed)
    make sync      # uv venv from uv.lock
    make up        # Postgres on 127.0.0.1:54101, migrations, MLflow on http://127.0.0.1:5000
    make train     # stages 0 to 5: v2.0.0 on the 2,077 deduplicated customers
    make status    # the stage table of the newest run
    make test      # unit and DB tests
    make test-golden   # reproduces v1.0.0 bit for bit on all 5,630 rows

Runs land in `runs/<run_id>/stageN-name/`. Registered models land in `models/registry/vX.Y.Z/`.

## Data

"Ecommerce Customer Churn Analysis and Prediction" by Ankit Verma, Kaggle, licensed CC BY-NC-SA 4.0.
Put `E_Commerce_Dataset.xlsx` in `data/raw/` (git-ignored); stage 0 checks its sha256.
The file stores most customers two or four times with small changes: 5,630 rows, 2,077 unique
customers. Stage 1 finds the copies, keeps one row per customer and reports the leak on every run.

## v1

The v1 cloud version is on tag `v1.0-cloud`. Its 0.99 test AUC was inflated by the duplicate copies;
the v1 path still runs as a golden test to prove the port reproduces it bit for bit.
```

- [ ] **Step 4: Bring the whole stack up through make**

Run:
```bash
make up
curl -s http://127.0.0.1:5000/health; echo
uv run python -c "
from churnguard.core.config import load_settings
from churnguard.core.db import connect
s = load_settings()
with connect(s, 'admin') as c:
    print(c.execute(\"SELECT count(*) FROM pg_tables WHERE schemaname = 'mlflow'\").fetchone()[0] > 5)"
```
Expected: `make up` ends with `Postgres on 127.0.0.1:54101, MLflow on http://127.0.0.1:5000`; `curl` prints `OK`; the last command prints `True` (MLflow created its tables in schema `mlflow`). If MLflow is unhealthy, read `docker compose --project-directory . --env-file .env -f infra/docker-compose.yml logs mlflow | tail -40` (it never prints `.env` values): the usual causes are a root-owned `mlartifacts/` (run `sudo chown $USER mlartifacts`) or a missing `mlflow` schema (run `make migrate`).

- [ ] **Step 5: Lint and commit**

```bash
make lint
git add Makefile .github/workflows/ci.yml README.md
git commit -q -m "build: Makefile targets, CI workflow and README for the local skeleton

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task A15: Chunk A verification

- [ ] **Step 1: Run every check**

```bash
cd /home/marco-hanna/Desktop/Gmail/KnowledgeBase/project/churnguard/churnguard
uv sync --frozen
make lint
make test
CHURNGUARD_PG_PORT=1 uv run pytest -q          # what CI sees: DB tests skip
uv run python -m churnguard train --to 0; echo "exit $?"
uv run python -m churnguard status
git status --short
```

Expected:
- `make lint`: `All checks passed!` and `... files already formatted`.
- `make test`: `79 passed` (2 package, 3 make_env, 8 stages, 5 paths, 6 hashing, 9 config, 9 manifest, 5 events, 6 render, 10 runner, 6 cli, 19 migrations, 4 run store; `make up` done).
- With port 1: `55 passed, 24 skipped`.
- `train --to 0`: the run header, `--- stage0-ingest ... training 1 of 1`, `  error   StageFailed: stage0-ingest is not built yet: src/churnguard/stages/stage0_ingest/stage.py is missing`, `  status  FAILED   0.0 s`, the footer `run <id> FAILED at stage0-ingest, exit 1. Fix it, then: make train`, and `exit 1`.
- `status`: `run <id>` and `  stage0-ingest  FAILED ...` with the message.
- `git status --short`: empty (`runs/` and `mlartifacts/` are ignored).

- [ ] **Step 2: Delete the throwaway run folder** (it holds only the failed stage 0 manifest)

```bash
rm -rf runs/
```

Chunk A is done when every expected line above matches. No commit is needed if `git status` is clean.

---
## Chunk B: stages 0 to 2 (ingest, cleaning with family dedupe, EDA)

Chunk B starts from a green Chunk A. It adds the shared customer contract, the `training_rows` helper (split, content hash, insert-or-verify, `ordered_splits`) and stages 0, 1 and 2. Tests that need the Kaggle file are marked `data`; tests that need Postgres are marked `db`.

Source shorthand: `AGENTIC/` = `../agentic_rebuild/app/engine/ml/churnguard_ml/`; `V1:path` = `git show v1.0-cloud:path`; `AUDIT/` = `../number_audit_scripts/lib/`.

---

### Task B1: `core/contract/customers.py` (the customer rule table)

**Files:**
- Create: `src/churnguard/core/contract/__init__.py` (empty), `src/churnguard/core/contract/customers.py`
- Modify: `tests/fakes.py` (add `CUSTOMER_ROW`)
- Test: `tests/core/test_contract.py`

- [ ] **Step 1: Add the valid row to `tests/fakes.py`** (append)

```python
CUSTOMER_ROW = {
    "gender": "Male", "city_tier": 1, "marital_status": "Single", "preferred_payment_mode": "UPI",
    "preferred_login_device": "Computer", "preferred_order_cat": "Fashion", "tenure_months": 4.0,
    "order_count": 2.0, "day_since_last_order": 3.0, "hour_spend_on_app": 3.0, "number_of_address": 2,
    "number_of_device_registered": 3, "coupon_used": 1.0, "cashback_amount": 150.25,
    "order_amount_hike_from_last_year": 12.0, "warehouse_to_home": 9.0, "satisfaction_score": 3, "complain": 0,
}
```

- [ ] **Step 2: Write the failing test** `tests/core/test_contract.py`

```python
import math

import pandas as pd
from fakes import CUSTOMER_ROW

from churnguard.core.config import load_model_config
from churnguard.core.contract.customers import (
    INPUT_COLUMNS,
    NULLABLE,
    RANGES,
    TEXT_ALLOWED,
    scoreable_mask,
    violations,
)


def test_input_columns_follow_the_mapping():
    cfg = load_model_config()
    assert list(INPUT_COLUMNS) == list(cfg.mapping["columns"].values())
    assert list(CUSTOMER_ROW) == list(INPUT_COLUMNS)
    assert NULLABLE == {"tenure_months", "warehouse_to_home", "hour_spend_on_app", "order_amount_hike_from_last_year",
                        "coupon_used", "order_count", "day_since_last_order"}


def test_allowed_values_match_the_config():
    cfg = load_model_config()
    raw_to_canonical = cfg.mapping["columns"]
    allowed = cfg.section("stage1-data_cleaning")["allowed"]
    assert {raw_to_canonical[k]: tuple(v) for k, v in allowed.items()} == TEXT_ALLOWED
    assert RANGES["city_tier"] == (1, 3) and RANGES["satisfaction_score"] == (1, 5)


def test_a_valid_frame_has_no_violations():
    assert violations(pd.DataFrame([CUSTOMER_ROW, {**CUSTOMER_ROW, "tenure_months": math.nan}])).empty


def test_each_rule_is_reported():
    bad = pd.DataFrame([
        {**CUSTOMER_ROW, "gender": "Robot"},
        {**CUSTOMER_ROW, "city_tier": 4},
        {**CUSTOMER_ROW, "cashback_amount": math.nan},
        {**CUSTOMER_ROW, "number_of_address": 2.5},
    ])
    got = violations(bad)
    assert list(got.columns) == ["row_index", "column", "value", "rule"]
    assert got[["row_index", "column", "rule"]].values.tolist() == [
        [0, "gender", "not_allowed"], [1, "city_tier", "out_of_range"], [2, "cashback_amount", "null"],
        [3, "number_of_address", "not_integer"]]
    missing = violations(pd.DataFrame([CUSTOMER_ROW]).drop(columns=["complain"]))
    assert missing[["column", "rule"]].values.tolist() == [["complain", "missing_column"]]


def test_scoreable_mask_keeps_null_and_positive_tenure():
    frame = pd.DataFrame({"tenure_months": [0.0, 1.0, math.nan, 0.5, 30.0]})
    assert scoreable_mask(frame).tolist() == [False, True, True, False, True]
```

- [ ] **Step 3: Run it to see it fail**

Run: `uv run pytest tests/core/test_contract.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'churnguard.core.contract'`.

- [ ] **Step 4: Write `src/churnguard/core/contract/customers.py`**

```python
"""The customer contract: the 18 model inputs and their rules, shared by training (stage 1) and scoring (P3).

A plain rule table (P2 may wrap it in Pandera). The rules mirror the DB enums and CHECKs of training_rows.
"""

from __future__ import annotations

import pandas as pd

INPUT_COLUMNS: tuple[str, ...] = (
    "gender", "city_tier", "marital_status", "preferred_payment_mode", "preferred_login_device",
    "preferred_order_cat", "tenure_months", "order_count", "day_since_last_order", "hour_spend_on_app",
    "number_of_address", "number_of_device_registered", "coupon_used", "cashback_amount",
    "order_amount_hike_from_last_year", "warehouse_to_home", "satisfaction_score", "complain",
)
TEXT_ALLOWED: dict[str, tuple[str, ...]] = {
    "preferred_payment_mode": ("COD", "Credit Card", "Debit Card", "E wallet", "UPI"),
    "preferred_login_device": ("Mobile Phone", "Computer"),
    "preferred_order_cat": ("Grocery", "Fashion", "Mobile", "Laptop & Accessory", "Others"),
    "gender": ("Male", "Female"),
    "marital_status": ("Single", "Married", "Divorced"),
}
RANGES: dict[str, tuple[float, float]] = {   # inclusive; same bounds as the stage 1 clip and the DB CHECKs
    "city_tier": (1, 3), "satisfaction_score": (1, 5), "complain": (0, 1),
    "number_of_device_registered": (1, 10), "number_of_address": (1, 100), "tenure_months": (0, 200),
    "warehouse_to_home": (0.1, 500), "hour_spend_on_app": (0, 24), "order_count": (0, 500),
    "coupon_used": (0, 200), "day_since_last_order": (0, 365), "cashback_amount": (0, 10000),
    "order_amount_hike_from_last_year": (-1000, 1000),
}
INTEGER_COLUMNS: tuple[str, ...] = ("city_tier", "satisfaction_score", "complain", "number_of_device_registered",
                                    "number_of_address", "order_count", "coupon_used", "day_since_last_order")
NULLABLE: frozenset[str] = frozenset({"tenure_months", "warehouse_to_home", "hour_spend_on_app",
                                      "order_amount_hike_from_last_year", "coupon_used", "order_count",
                                      "day_since_last_order"})


def violations(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per broken rule: row_index (position), column, value, rule.

    Rules, checked per column in INPUT_COLUMNS order: missing_column, null, not_allowed, out_of_range, not_integer.
    A null in a NULLABLE column is fine. Rows are sorted by (row_index, column order).
    """
    rows: list[tuple] = []
    for col in INPUT_COLUMNS:
        if col not in frame.columns:
            rows.append((None, col, None, "missing_column"))
            continue
        for pos, value in enumerate(frame[col].tolist()):
            if value is None or (isinstance(value, float) and value != value):
                if col not in NULLABLE:
                    rows.append((pos, col, value, "null"))
            elif col in TEXT_ALLOWED:
                if value not in TEXT_ALLOWED[col]:
                    rows.append((pos, col, value, "not_allowed"))
            else:
                lo, hi = RANGES[col]
                if not lo <= float(value) <= hi:
                    rows.append((pos, col, value, "out_of_range"))
                elif col in INTEGER_COLUMNS and float(value) != int(float(value)):
                    rows.append((pos, col, value, "not_integer"))
    out = pd.DataFrame(rows, columns=["row_index", "column", "value", "rule"])
    order = {c: i for i, c in enumerate(INPUT_COLUMNS)}
    out["_c"] = out["column"].map(order)
    return out.sort_values(["row_index", "_c"], na_position="first", kind="stable").drop(columns="_c").reset_index(
        drop=True)


def scoreable_mask(frame: pd.DataFrame) -> pd.Series:
    """Customers the model may score: tenure unknown or at least 1 month (tenure 0 goes to onboarding)."""
    tenure = frame["tenure_months"]
    return tenure.isna() | (tenure >= 1)
```

- [ ] **Step 5: Run the test**

Run: `uv run pytest tests/core/test_contract.py -v`
Expected: `5 passed`.

- [ ] **Step 6: Commit**

```bash
git add src/churnguard/core/contract tests/fakes.py tests/core/test_contract.py
git commit -q -m "feat(core): customer contract rule table

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task B2: `core/training_rows.py` (split, content hash, insert-or-verify, ordered_splits)

This is the row-order rule of section 0.3 in code. Read section 0.3 again before starting.

**Files:**
- Create: `src/churnguard/core/training_rows.py`
- Modify: `tests/fakes.py` (add `synthetic_customers`)
- Test: `tests/core/test_training_rows.py`, `tests/db/test_training_rows_db.py`

- [ ] **Step 1: Add the synthetic frame builder to `tests/fakes.py`** (append)

```python
def synthetic_customers(n: int = 1000, churners: int = 160, seed: int = 0):
    """customer_id, the 18 inputs and churn; valid per the contract; ids 50001.. in order."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)
    frame = pd.DataFrame([CUSTOMER_ROW] * n)
    frame.insert(0, "customer_id", np.arange(50001, 50001 + n))
    frame["tenure_months"] = rng.integers(0, 30, n).astype(float)
    frame.loc[rng.choice(n, n // 10, replace=False), "tenure_months"] = np.nan
    frame["cashback_amount"] = np.round(rng.uniform(100, 300, n), 2)
    frame["gender"] = rng.choice(["Male", "Female"], n)
    frame["churn"] = 0
    frame.loc[rng.choice(n, churners, replace=False), "churn"] = 1
    return frame
```

- [ ] **Step 2: Write the failing unit test** `tests/core/test_training_rows.py`

```python
import math

import pytest
from fakes import synthetic_customers

from churnguard.core.training_rows import (
    FRAME_COLUMNS,
    TrainingRowsMismatch,
    assign_split,
    coerce_frame,
    content_sha256,
    ordered_splits,
    stratified_split,
    to_records,
)

SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15, "seed": 42}


def test_split_sizes_and_stratification():
    parts = stratified_split(synthetic_customers(), SPLIT)
    assert [len(parts[s]) for s in ("train", "val", "test")] == [700, 150, 150]
    churners = [int(parts[s]["churn"].sum()) for s in ("train", "val", "test")]
    assert sum(churners) == 160 and all(abs(c - e) <= 1 for c, e in zip(churners, [112, 24, 24], strict=True))
    ids = list(parts["train"]["customer_id"])
    assert ids != sorted(ids)  # the shuffled order is the point (section 0.3)


def test_assign_split_labels_every_row_in_id_order():
    frame = assign_split(synthetic_customers(), SPLIT)
    assert list(frame.columns) == list(FRAME_COLUMNS)
    assert frame["customer_id"].is_monotonic_increasing
    assert frame["split"].value_counts().to_dict() == {"train": 700, "val": 150, "test": 150}


def test_ordered_splits_recovers_the_split_order_from_any_row_order():
    base = synthetic_customers()
    expected = stratified_split(base, SPLIT)
    shuffled = assign_split(base, SPLIT).sample(frac=1.0, random_state=7)
    parts = ordered_splits(shuffled, SPLIT)
    for name in ("train", "val", "test"):
        assert list(parts[name]["customer_id"]) == list(expected[name]["customer_id"])
        assert "split" not in parts[name].columns


def test_ordered_splits_refuses_labels_it_cannot_reproduce():
    frame = assign_split(synthetic_customers(), SPLIT)
    i = frame.index[frame["split"] == "train"][0]
    frame.loc[i, "split"] = "val"
    with pytest.raises(TrainingRowsMismatch, match="make reset-training-data"):
        ordered_splits(frame, SPLIT)


def test_content_hash_ignores_row_order_but_not_values():
    frame = assign_split(synthetic_customers(), SPLIT)
    assert content_sha256(frame) == content_sha256(frame.sample(frac=1.0, random_state=3))
    changed = frame.copy()
    changed.loc[0, "cashback_amount"] += 0.01
    assert content_sha256(changed) != content_sha256(frame)


def test_to_records_uses_db_types():
    frame = coerce_frame(assign_split(synthetic_customers(n=20, churners=4), SPLIT))
    frame.loc[0, "order_count"] = math.nan
    rec = to_records(frame, "a" * 64)[0]
    assert rec[0] == "a" * 64 and rec[1] == 50001 and rec[3] in (True, False)
    assert isinstance(rec[5], int)                       # city_tier
    assert rec[11] is None                                 # order_count NaN -> NULL
    assert rec[-1] is False                                # complain 0 -> false
```

- [ ] **Step 3: Write the failing DB test** `tests/db/test_training_rows_db.py`

```python
import pytest
from fakes import synthetic_customers

from churnguard.core.training_rows import (
    TrainingRowsMismatch,
    assign_split,
    coerce_frame,
    content_sha256,
    insert_or_verify,
    load_frame,
)

pytestmark = pytest.mark.db
SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15, "seed": 42}


@pytest.fixture
def conn(settings, test_db):
    from churnguard.core.db import connect

    with connect(settings, "app", test_db) as c:
        yield c


def test_insert_then_verify_then_refuse(conn):
    frame = assign_split(synthetic_customers(n=40, churners=8), SPLIT)
    frame.loc[0, "cashback_amount"] = 235.91
    assert insert_or_verify(conn, frame, "1" * 64) == (40, 40)
    conn.commit()
    assert insert_or_verify(conn, frame, "1" * 64) == (0, 40)
    changed = frame.copy()
    changed.loc[1, "cashback_amount"] = 1.0
    with pytest.raises(TrainingRowsMismatch, match="make reset-training-data"):
        insert_or_verify(conn, changed, "1" * 64)


def test_round_trip_is_exact(conn):
    frame = assign_split(synthetic_customers(n=30, churners=6, seed=5), SPLIT)
    insert_or_verify(conn, frame, "2" * 64)
    conn.commit()
    back = load_frame(conn, "2" * 64)
    assert back.equals(coerce_frame(frame))
    assert content_sha256(back) == content_sha256(frame)
```

- [ ] **Step 4: Run both to see them fail**

Run: `uv run pytest tests/core/test_training_rows.py tests/db/test_training_rows_db.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'churnguard.core.training_rows'`.

- [ ] **Step 5: Write `src/churnguard/core/training_rows.py`**

```python
"""training_rows: the 70/15/15 split, the content hash, insert-or-verify and the split ORDER.

training_rows stores only the split label. Model results depend on the row order inside the train split
(section 0.3 of the plan), so ordered_splits() re-derives that order with the same two train_test_split
calls and checks it against the stored labels.
"""

from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from churnguard.core.contract.customers import INPUT_COLUMNS
from churnguard.core.hashing import rows_sha256

FRAME_COLUMNS: tuple[str, ...] = ("customer_id", *INPUT_COLUMNS, "churn", "split")
INT_COLUMNS = ("customer_id", "city_tier", "number_of_address", "number_of_device_registered", "satisfaction_score",
               "complain", "churn")
SMALLINT_NULLABLE = ("order_count", "day_since_last_order", "coupon_used")
TEXT_COLUMNS = ("gender", "marital_status", "preferred_payment_mode", "preferred_login_device", "preferred_order_cat")
SPLITS = ("train", "val", "test")
# DB column order of training_rows (dataset_sha256 first, loaded_at last and defaulted).
DB_COLUMNS = ("dataset_sha256", "source_row_id", "split", "churned", "gender", "city_tier", "marital_status",
              "preferred_payment_mode", "preferred_login_device", "preferred_order_cat", "tenure_months",
              "order_count", "day_since_last_order", "hour_spend_on_app", "number_of_address",
              "number_of_device_registered", "coupon_used", "cashback_amount", "order_amount_hike_from_last_year",
              "warehouse_to_home", "satisfaction_score", "complain")


class TrainingRowsMismatch(RuntimeError):
    """Stored training_rows differ from what this code and data produce."""


def coerce_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """FRAME_COLUMNS in order, RangeIndex, fixed dtypes: ints int64, text object, other numerics float64."""
    out = frame.loc[:, list(FRAME_COLUMNS)].reset_index(drop=True).copy()
    for col in FRAME_COLUMNS:
        if col in INT_COLUMNS:
            out[col] = out[col].astype("int64")
        elif col in TEXT_COLUMNS or col == "split":
            out[col] = out[col].astype(object)
        else:
            out[col] = out[col].astype("float64")
    return out


def content_sha256(frame: pd.DataFrame) -> str:
    """Order-independent hash of the rows (sorted by customer_id first)."""
    coerced = coerce_frame(frame).sort_values("customer_id", kind="stable")
    return rows_sha256(coerced, FRAME_COLUMNS)


def stratified_split(frame: pd.DataFrame, split: Mapping) -> dict[str, pd.DataFrame]:
    """Port of AGENTIC/training/policy.py:30-37 (StratifiedSplitter). Input: rows without `split`.

    The frame is sorted by customer_id first; the returned frames keep train_test_split's shuffled order.
    """
    base = frame.drop(columns=["split"], errors="ignore").sort_values("customer_id", kind="stable")
    base = base.reset_index(drop=True)
    seed = int(split["seed"])
    rest, test = train_test_split(base, test_size=split["test"], stratify=base["churn"], random_state=seed)
    train, val = train_test_split(rest, test_size=split["val"] / (split["train"] + split["val"]),
                                  stratify=rest["churn"], random_state=seed)
    return {"train": train.reset_index(drop=True), "val": val.reset_index(drop=True),
            "test": test.reset_index(drop=True)}


def assign_split(frame: pd.DataFrame, split: Mapping) -> pd.DataFrame:
    parts = stratified_split(frame, split)
    labels = {cid: name for name in SPLITS for cid in parts[name]["customer_id"]}
    out = frame.drop(columns=["split"], errors="ignore").sort_values("customer_id", kind="stable").copy()
    out["split"] = out["customer_id"].map(labels)
    return coerce_frame(out)


def ordered_splits(frame: pd.DataFrame, split: Mapping) -> dict[str, pd.DataFrame]:
    """The three splits in split order (without the split column), after checking the stored labels."""
    coerced = coerce_frame(frame)
    parts = stratified_split(coerced, split)
    stored = dict(zip(coerced["customer_id"], coerced["split"], strict=True))
    for name in SPLITS:
        wrong = [cid for cid in parts[name]["customer_id"] if stored[cid] != name]
        if wrong:
            raise TrainingRowsMismatch(
                f"training_rows split labels differ from the seed {split['seed']} split ({len(wrong)} rows, first "
                f"customer {wrong[0]}): run `make reset-training-data`, then `make train`")
    return {name: coerce_frame(parts[name].assign(split=name)).drop(columns="split") for name in SPLITS}


def _cell(value: object) -> object:
    if isinstance(value, float | np.floating) and value != value:
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def to_records(frame: pd.DataFrame, dataset_sha256: str) -> list[tuple]:
    """Rows as tuples in DB_COLUMNS order: smallints as int, NaN as None, churn and complain as bool."""
    f = coerce_frame(frame)
    out = []
    for row in f.itertuples(index=False):
        r = row._asdict()
        values = [dataset_sha256, int(r["customer_id"]), r["split"], bool(r["churn"])]
        for col in DB_COLUMNS[4:]:
            v = _cell(r[col])
            if col == "complain":
                v = bool(v)
            elif col in SMALLINT_NULLABLE and v is not None:
                v = int(v)
            values.append(v)
        out.append(tuple(values))
    return out


def load_frame(conn, dataset_sha256: str) -> pd.DataFrame:
    """All training_rows of a dataset as a coerced frame, ORDER BY source_row_id."""
    cols = ", ".join(c if c not in TEXT_COLUMNS and c != "split" else f"{c}::text" for c in DB_COLUMNS[1:])
    rows = conn.execute(f"SELECT {cols} FROM training_rows WHERE dataset_sha256 = %s ORDER BY source_row_id",
                        (dataset_sha256,)).fetchall()
    frame = pd.DataFrame(rows, columns=list(DB_COLUMNS[1:]))
    frame = frame.rename(columns={"source_row_id": "customer_id", "churned": "churn"})
    for col in frame.columns:
        frame[col] = [float(v) if isinstance(v, Decimal) else v for v in frame[col]]
    frame["churn"] = frame["churn"].astype(int)
    frame["complain"] = frame["complain"].astype(int)
    for col in SMALLINT_NULLABLE:
        frame[col] = pd.to_numeric(frame[col], errors="coerce").astype("float64")
    return coerce_frame(frame)


def insert_or_verify(conn, frame: pd.DataFrame, dataset_sha256: str) -> tuple[int, int]:
    """(rows_written, verified_rows). Writes with COPY when the dataset has no rows yet; otherwise compares
    the content hash and refuses a difference. Always reads back and compares. Caller commits."""
    expected = content_sha256(frame)
    existing = conn.execute("SELECT count(*) FROM training_rows WHERE dataset_sha256 = %s",
                            (dataset_sha256,)).fetchone()[0]
    written = 0
    if existing == 0:
        with conn.cursor().copy(f"COPY training_rows ({', '.join(DB_COLUMNS)}) FROM STDIN") as copy:
            for record in to_records(frame, dataset_sha256):
                copy.write_row(record)
        written = len(frame)
    back = load_frame(conn, dataset_sha256)
    got = content_sha256(back)
    if got != expected:
        raise TrainingRowsMismatch(
            f"training_rows for dataset {dataset_sha256[:8]} hold different rows (content sha256 {got[:8]}, this "
            f"run {expected[:8]}): run `make reset-training-data`, then `make train`")
    return written, len(back)
```

- [ ] **Step 6: Run the tests**

Run: `uv run pytest tests/core/test_training_rows.py tests/db/test_training_rows_db.py -v`
Expected: `8 passed` (with `make up`; without Postgres `6 passed, 2 skipped`).

- [ ] **Step 7: Commit**

```bash
git add src/churnguard/core/training_rows.py tests/fakes.py tests/core/test_training_rows.py tests/db/test_training_rows_db.py
git commit -q -m "feat(core): training_rows split, content hash, insert-or-verify and split order

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task B3: `stage0-ingest`

**Files:**
- Create: `src/churnguard/stages/__init__.py` (empty), `src/churnguard/stages/stage0_ingest/__init__.py` (empty), `.../stage0_ingest/profile.py`, `.../stage0_ingest/stage.py`
- Test: `tests/stage0_ingest/test_stage0.py`

- [ ] **Step 1: Write the failing test** `tests/stage0_ingest/test_stage0.py`

```python
import json
from io import StringIO

import pandas as pd
import pytest
from fakes import MemoryRunStore

from churnguard.core.events import MemoryEventSink
from churnguard.core.manifest import read_manifest
from churnguard.core.paths import Paths
from churnguard.core.runner import RunOptions, run_training
from churnguard.stages.stage0_ingest.profile import build_profile


def _run(tmp_path, **opts):
    out = StringIO()
    result = run_training(RunOptions(to_stage=0, mlflow=False, **opts), paths=Paths(work=tmp_path), out=out,
                          run_store=MemoryRunStore(), event_sink=MemoryEventSink())
    return result, out.getvalue()


def test_build_profile():
    raw = pd.DataFrame({"CustomerID": [1, 2, 3], "Churn": [0, 1, 0], "Tenure": [1.0, None, 3.0],
                        "Gender": ["Male", "Female", "Male"]})
    p = build_profile(raw, label="Churn", text_columns=["Gender"])
    assert (p["rows"], p["columns"], p["null_cells"], p["null_columns"], p["churned"]) == (3, 4, 1, 1, 1)
    assert p["nulls"] == {"Tenure": 1}
    assert p["levels"] == {"Gender": {"Male": 2, "Female": 1}}
    assert p["numeric"]["Tenure"] == {"min": 1.0, "max": 3.0, "mean": 2.0, "median": 2.0}


def test_missing_file_names_the_download_command(tmp_path):
    result, text = _run(tmp_path, config_overrides={"stage0-ingest": {"file": "data/raw/absent.xlsx"}})
    m = read_manifest(result.run_dir / "stage0-ingest" / "manifest.json")
    assert result.exit_code == 1 and m["error"]["failed_step"] == "check_file"
    assert ("kaggle datasets download -d ankitverma2010/ecommerce-customer-churn-analysis-and-prediction "
            "--unzip -p data/raw") in m["error"]["message"]


@pytest.mark.data
def test_stage0_on_the_real_file(tmp_path):
    result, text = _run(tmp_path)
    folder = result.run_dir / "stage0-ingest"
    m = read_manifest(folder / "manifest.json")
    assert (result.exit_code, m["level"]) == (0, "ok")
    assert m["metrics"] == {"rows": 5630, "columns": 20, "bytes": 555610, "churned": 948, "null_cells": 1856,
                            "null_columns": 7}
    assert m["inputs"][0]["sha256"].startswith("db70f1e3") and m["inputs"][0]["sheets"] == ["Data Dict", "E Comm"]
    raw = pd.read_parquet(folder / "raw.parquet")
    assert raw.shape == (5630, 20) and raw["CustomerID"].is_monotonic_increasing
    profile = json.loads((folder / "raw_profile.json").read_text())
    assert profile["levels"]["PreferredLoginDevice"] == {"Mobile Phone": 2765, "Computer": 1634, "Phone": 1231}
    assert "  .. sha256                   sha256 db70f1e3 = pinned" in text
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/stage0_ingest -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'churnguard.stages.stage0_ingest'`.

- [ ] **Step 3: Write `src/churnguard/stages/stage0_ingest/profile.py`**

```python
"""Raw-file profile: shape, nulls, label count, text levels, numeric summaries (no changes to the data)."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd


def build_profile(raw: pd.DataFrame, *, label: str, text_columns: Sequence[str]) -> dict:
    nulls = {c: int(n) for c, n in raw.isna().sum().items() if n > 0}
    numeric = raw.select_dtypes("number").columns
    return {
        "rows": int(len(raw)),
        "columns": int(raw.shape[1]),
        "dtypes": {c: str(t) for c, t in raw.dtypes.items()},
        "nulls": nulls,
        "null_cells": int(sum(nulls.values())),
        "null_columns": len(nulls),
        "churned": int(raw[label].sum()),
        "levels": {c: {str(k): int(v) for k, v in raw[c].value_counts().items()} for c in text_columns},
        "numeric": {c: {"min": float(raw[c].min()), "max": float(raw[c].max()), "mean": float(raw[c].mean()),
                        "median": float(raw[c].median())} for c in numeric if c != label},
    }
```

- [ ] **Step 4: Write `src/churnguard/stages/stage0_ingest/stage.py`**

```python
"""stage0-ingest: find the Kaggle file, check its sha256, read the sheet, profile it, write raw.parquet."""

from __future__ import annotations

import json

import pandas as pd

from churnguard.core.hashing import sha256_file
from churnguard.core.render import fmt_int
from churnguard.core.runner import StageContext, StageFailed
from churnguard.stages.stage0_ingest.profile import build_profile


def run(ctx: StageContext) -> None:
    sec = ctx.section
    path = ctx.paths.repo / sec["file"]
    with ctx.step("check_file") as s:
        if not path.is_file():
            raise StageFailed(f"{sec['file']} is missing. Download it: kaggle datasets download -d "
                              f"{sec['kaggle_ref']} --unzip -p data/raw")
        size = path.stat().st_size
        s.detail = f"{sec['file']}  {fmt_int(size)} bytes"
    with ctx.step("sha256") as s:
        digest = sha256_file(path)
        if digest != sec["sha256"]:
            raise StageFailed(f"sha256 {digest[:8]} differs from the pinned {sec['sha256'][:8]}: a different file")
        s.detail = f"sha256 {digest[:8]} = pinned"
    with ctx.step("read_sheet") as s:
        sheets = pd.ExcelFile(path).sheet_names
        raw = pd.read_excel(path, sheet_name=sec["sheet"])
        if list(raw.columns) != list(sec["columns"]):
            raise StageFailed(f"sheet {sec['sheet']!r} columns differ from config: {list(raw.columns)}")
        raw = raw.sort_values(ctx.config.mapping["id"], kind="stable").reset_index(drop=True)
        s.detail = f"{sec['sheet']}  {fmt_int(len(raw))} x {raw.shape[1]}"
    ctx.record_input({"kind": "file", "path": sec["file"], "sha256": digest, "bytes": size, "sheets": sheets,
                      "licence": sec["licence"]})
    with ctx.step("profile") as s:
        profile = build_profile(raw, label=ctx.config.mapping["label"], text_columns=sec["text_columns"])
        s.detail = (f"{fmt_int(profile['null_cells'])} null cells in {profile['null_columns']} columns, "
                    f"{fmt_int(profile['churned'])} churned")
    with ctx.step("write") as s:
        raw.to_parquet(ctx.out("raw.parquet"), index=False)
        ctx.out("raw_profile.json").write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
        ctx.add_output_file("raw.parquet", role="artifact", rows=len(raw), columns=raw.shape[1], primary=True)
        ctx.add_output_file("raw_profile.json", role="report")
        s.detail = "raw.parquet, raw_profile.json"
    ctx.metrics(rows=profile["rows"], columns=profile["columns"], bytes=size, churned=profile["churned"],
                null_cells=profile["null_cells"], null_columns=profile["null_columns"])
    ctx.set_next("stage1-data_cleaning", ["stage0-ingest/raw.parquet"])
```

- [ ] **Step 5: Run the tests**

Run: `uv run pytest tests/stage0_ingest -v`
Expected: `3 passed`.

- [ ] **Step 6: Commit**

```bash
git add src/churnguard/stages/__init__.py src/churnguard/stages/stage0_ingest tests/stage0_ingest
git commit -q -m "feat(stage0): ingest with sha256 pin and raw profile

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task B4: stage 1 `cleaning.py` (schema, aliases, clip, reject, canonical frame)

**Files:**
- Create: `src/churnguard/stages/stage1_data_cleaning/__init__.py` (empty), `.../stage1_data_cleaning/cleaning.py`
- Test: `tests/stage1_data_cleaning/test_cleaning.py`

Ports (copy the logic, rename to canonical names, drop the logging):
- `normalise_aliases`: `AGENTIC/cleaning/cleaner.py:51-63`, plus a new check that every value is in `allowed` after mapping.
- `clip_ranges`: `cleaner.py:77-87`. `reject_rows`: `cleaner.py:88-98`. `to_canonical`: `cleaner.py:110-140` plus quantization.
- `pg_numeric`: `AUDIT/common.py:42-46` verbatim.
- Do NOT port `cleaner.py:64-76` (`_impute`): imputation happens in stage 3 on the train split only.

- [ ] **Step 1: Write the failing test** `tests/stage1_data_cleaning/test_cleaning.py`

```python
import math

import pandas as pd
import pytest

from churnguard.core.config import load_model_config
from churnguard.stages.stage1_data_cleaning.cleaning import (
    UnmappedValue,
    check_schema,
    clip_ranges,
    dedupe_id,
    exact_pairs,
    normalise_aliases,
    pg_numeric,
    reject_rows,
    to_canonical,
)

CFG = load_model_config()
SEC = CFG.section("stage1-data_cleaning")


def test_pg_numeric_removes_float_noise():
    assert pg_numeric(235.91000000000003, "0.01") == 235.91
    assert pg_numeric(12.25, "0.1") == 12.2  # half to even; see the note below the test
    assert math.isnan(pg_numeric(math.nan, "0.1"))


def test_check_schema():
    cols = CFG.section("stage0-ingest")["columns"]
    check_schema(pd.DataFrame(columns=cols), cols)
    with pytest.raises(ValueError, match="missing: Churn"):
        check_schema(pd.DataFrame(columns=[c for c in cols if c != "Churn"]), cols)


def test_dedupe_id_keeps_the_first_row():
    raw = pd.DataFrame({"CustomerID": [1, 1, 2], "x": [10, 11, 12]})
    kept, removed = dedupe_id(raw, "CustomerID")
    assert removed == 1 and kept["x"].tolist() == [10, 12]


def test_aliases_are_counted_and_unknown_values_fail():
    raw = pd.DataFrame({"PreferredPaymentMode": ["CC", "UPI", "Cash on Delivery", "CC"],
                        "PreferredLoginDevice": ["Phone", "Computer", "Mobile Phone", "Phone"],
                        "PreferedOrderCat": ["Mobile Phone", "Mobile", "Grocery", "Others"],
                        "Gender": ["Male"] * 4, "MaritalStatus": ["Single"] * 4})
    out, records = normalise_aliases(raw, SEC["aliases"], SEC["allowed"])
    assert out["PreferredPaymentMode"].tolist() == ["Credit Card", "UPI", "COD", "Credit Card"]
    assert [(r["column"], r["from"], r["to"], r["rows"]) for r in records] == [
        ("PreferredPaymentMode", "CC", "Credit Card", 2), ("PreferredPaymentMode", "Cash on Delivery", "COD", 1),
        ("PreferredLoginDevice", "Phone", "Mobile Phone", 2), ("PreferedOrderCat", "Mobile Phone", "Mobile", 1)]
    raw.loc[0, "Gender"] = "Robot"
    with pytest.raises(UnmappedValue, match="Gender: 'Robot'"):
        normalise_aliases(raw, SEC["aliases"], SEC["allowed"])


def test_clip_records_one_row_per_column():
    df = pd.DataFrame({"CityTier": [0, 2, 9], "Tenure": [1.0, math.nan, 300.0]})
    out, records = clip_ranges(df, {"CityTier": [1, 3], "Tenure": [0, 200]})
    assert out["CityTier"].tolist() == [1, 2, 3] and out["Tenure"].tolist()[2] == 200.0
    assert math.isnan(out["Tenure"].tolist()[1])
    assert [(r["column"], r["rows"]) for r in records] == [("CityTier", 2), ("Tenure", 1)]


def test_reject_rows():
    df = pd.DataFrame({"CustomerID": [1, None, 3, 4], "Churn": [0, 1, None, 2]})
    kept, rejected = reject_rows(df, "CustomerID", "Churn", [0, 1])
    assert kept["CustomerID"].tolist() == [1] and len(rejected) == 3
    assert rejected["reason"].tolist() == ["null id", "null label", "label not in [0, 1]"]


def test_to_canonical_and_exact_pairs():
    raw = pd.DataFrame([{c: v for c, v in zip(CFG.section("stage0-ingest")["columns"], ROW, strict=True)}
                        for _ in range(2)])
    raw.loc[1, "CustomerID"] = 50002
    frame = to_canonical(raw, CFG.mapping)
    assert list(frame.columns) == ["customer_id", *CFG.mapping["columns"].values(), "churn"]
    assert frame["customer_id"].tolist() == [50001, 50002]
    assert frame.loc[0, "cashback_amount"] == 235.91
    assert exact_pairs(frame) == 1


ROW = [50001, 0, 4.0, "Mobile Phone", 1, 9.0, "UPI", "Male", 3.0, 3, "Fashion", 3, "Single", 2, 0, 12.0, 1.0, 2.0,
       3.0, 235.91000000000003]


@pytest.mark.data
def test_on_the_real_file():
    from churnguard.core.paths import REPO_ROOT

    raw = pd.read_excel(REPO_ROOT / "data/raw/E_Commerce_Dataset.xlsx", sheet_name="E Comm")
    out, records = normalise_aliases(raw, SEC["aliases"], SEC["allowed"])
    assert {r["from"]: r["rows"] for r in records} == {"CC": 273, "Cash on Delivery": 149, "Phone": 1231,
                                                       "Mobile Phone": 1271}
    clipped, clip_records = clip_ranges(out, SEC["clip"])
    assert len(clip_records) == 12 and sum(r["rows"] for r in clip_records) == 0
    frame = to_canonical(clipped, CFG.mapping)
    assert frame.shape == (5630, 20) and exact_pairs(frame) == 557
```

Note on `pg_numeric(12.25, "0.1")`: `Decimal.quantize` rounds half to even (12.2) while Postgres rounds half away from zero (12.3). Only float noise is removed on real data (no ties), and the stage 1 `load` step reads every row back and compares the content hash, so a tie would fail loudly; the B6 test on the real file proves there is none. The unit test only pins the Python behaviour.

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/stage1_data_cleaning/test_cleaning.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'churnguard.stages.stage1_data_cleaning'`.

- [ ] **Step 3: Write `src/churnguard/stages/stage1_data_cleaning/cleaning.py`** with exactly this public interface

```python
"""Stage 1 cleaning steps on the raw frame (raw column names until to_canonical)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import Decimal

import pandas as pd


class UnmappedValue(ValueError):
    """A text value that is neither an allowed level nor a known alias."""


def check_schema(raw: pd.DataFrame, expected: Sequence[str]) -> None:
    """Raise ValueError('missing: A, B; unexpected: C') when the columns differ from `expected` (order ignored)."""


def inspect_raw(raw: pd.DataFrame, id_col: str, text_columns: Sequence[str]) -> dict:
    """{'rows', 'duplicate_ids', 'nulls': {col: n>0}, 'levels': {col: {value: count}}}."""


def dedupe_id(raw: pd.DataFrame, id_col: str) -> tuple[pd.DataFrame, int]:
    """Drop repeated ids, keeping the first row. Returns (frame, rows removed)."""


def normalise_aliases(raw: pd.DataFrame, aliases: Mapping[str, Mapping[str, str]],
                      allowed: Mapping[str, Sequence[str]]) -> tuple[pd.DataFrame, list[dict]]:
    """Map aliases (config order: column, then alias), one record {'column','from','to','rows'} per alias.
    Then every value of every `allowed` column must be allowed; else UnmappedValue('Gender: 'Robot' (1 rows)')."""


def clip_ranges(df: pd.DataFrame, clip: Mapping[str, Sequence[float]]) -> tuple[pd.DataFrame, list[dict]]:
    """Clip each column to [lo, hi] (NaN stays NaN). One record {'column','lo','hi','rows'} per column, config order."""


def reject_rows(df: pd.DataFrame, id_col: str, label_col: str,
                label_values: Sequence[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(kept, rejected). rejected = the dropped rows plus a 'reason' column: 'null id', 'null label' or
    'label not in [0, 1]' (first reason that applies)."""


def pg_numeric(v: float, scale: str) -> float:
    """AUDIT/common.py:42-46: round like Postgres numeric(.., scale) does, so the DB round trip is exact."""
    if v != v:
        return v
    return float(Decimal(repr(float(v))).quantize(Decimal(scale)))


def to_canonical(df: pd.DataFrame, mapping: Mapping) -> pd.DataFrame:
    """customer_id, the 18 canonical columns in mapping order, churn; sorted by customer_id; RangeIndex.
    Ints for id, churn, city_tier, complain, number_of_address, number_of_device_registered, satisfaction_score;
    floats for the other numerics; `mapping['db_scale']` columns rounded with pg_numeric."""


def exact_pairs(frame: pd.DataFrame) -> int:
    """Rows that equal an earlier row on every column except customer_id (NaN equals NaN):
    int(frame.drop(columns='customer_id').duplicated().sum())."""
```

Fill each body per its docstring and the cited source lines. `pandas.DataFrame.duplicated` treats NaN as equal, which is what the audit counted.

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/stage1_data_cleaning/test_cleaning.py -v`
Expected: `8 passed` (the `data` test included).

- [ ] **Step 5: Commit**

```bash
git add src/churnguard/stages/stage1_data_cleaning tests/stage1_data_cleaning/test_cleaning.py
git commit -q -m "feat(stage1): cleaning steps and canonical frame

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task B5: stage 1 `families.py` (the duplicate-family rule, STAGE_PIPELINE_PLAN.md 9.2)

Port of `AUDIT/common.py:120-152` onto the canonical frame (canonical names from config, offsets and thresholds from `families:` config). Verified 2026-12-13: on the quantized canonical frame the partition is identical to the audit's.

**Files:**
- Create: `src/churnguard/stages/stage1_data_cleaning/families.py`
- Test: `tests/stage1_data_cleaning/test_families.py`

- [ ] **Step 1: Write the failing test** `tests/stage1_data_cleaning/test_families.py`

```python
import pandas as pd
import pytest
from fakes import CUSTOMER_ROW

from churnguard.core.config import load_model_config
from churnguard.stages.stage1_data_cleaning.families import find_families

FAM = load_model_config().section("stage1-data_cleaning")["families"]
SMALL = {**FAM, "copy_offset": 4, "near_offset": 2}


def _frame():
    """8 rows: 0-3 first half, 4-7 the copies (+4). Row 2 is a near copy of row 0 (9 of 10 numerics equal)."""
    base = {**CUSTOMER_ROW, "churn": 0}
    rows = [dict(base), {**base, "gender": "Female"}, {**base, "cashback_amount": 999.0},
            {**base, "marital_status": "Married"}]
    copies = [dict(rows[0]), {**rows[1], "cashback_amount": 151.0}, dict(rows[2]), dict(rows[3])]
    frame = pd.DataFrame(rows + copies)
    frame.insert(0, "customer_id", range(1, 9))
    return frame


def test_small_frame_families():
    r = find_families(_frame(), SMALL)
    assert r.family_id.tolist() == [1, 2, 1, 4, 1, 2, 1, 4]
    assert r.kept_mask.tolist() == [True, True, False, True, False, False, False, False]
    assert (r.links_copy, r.links_near, r.sizes) == (4, 2, {2: 2, 4: 1})
    assert list(r.removed.columns) == ["family_id", "customer_id", "kept_customer_id", "link", "family_size", "exact"]
    assert r.removed.values.tolist() == [
        [1, 3, 1, "2", 4, False], [1, 5, 1, "+4", 4, True], [2, 6, 2, "+4", 2, False],
        [1, 7, 1, "+4", 4, False], [4, 8, 4, "+4", 2, True]]


def test_too_few_shared_numerics_is_not_a_link():
    frame = _frame()
    for col in FAM["numeric"][:5]:
        frame.loc[[0, 2, 4, 6], col] = float("nan")
    r = find_families(frame, SMALL)
    assert r.links_near == 0 and r.family_id.tolist()[2] == 3


@pytest.mark.data
def test_the_real_file_gives_2077_families():
    from churnguard.core.paths import REPO_ROOT
    from churnguard.stages.stage1_data_cleaning.cleaning import clip_ranges, normalise_aliases, to_canonical

    cfg = load_model_config()
    sec = cfg.section("stage1-data_cleaning")
    raw = pd.read_excel(REPO_ROOT / "data/raw/E_Commerce_Dataset.xlsx", sheet_name="E Comm")
    frame = to_canonical(clip_ranges(normalise_aliases(raw, sec["aliases"], sec["allowed"])[0], sec["clip"])[0],
                         cfg.mapping)
    r = find_families(frame, FAM)
    assert (int(r.kept_mask.sum()), r.links_copy, r.links_near, r.sizes) == (2077, 2815, 1447, {2: 1339, 4: 738})
    assert len(r.removed) == 3553 and int(r.removed["exact"].sum()) == 274
    assert r.removed["link"].value_counts().to_dict() == {"+2815": 2815, "1470": 738}
    kept = frame[r.kept_mask]
    assert int(kept["churn"].sum()) == 336 and int(kept["customer_id"].max()) == 52776
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/stage1_data_cleaning/test_families.py -v`
Expected: FAIL with `ModuleNotFoundError ... families`.

- [ ] **Step 3: Write `src/churnguard/stages/stage1_data_cleaning/families.py`**

```python
"""Duplicate families (STAGE_PIPELINE_PLAN.md 9.2): the file stores most customers 2 or 4 times.

Rule, on the canonical frame sorted by customer_id (position i):
  1. copy link: row i and row i + copy_offset (2,815) are the same customer.
  2. near link: rows i and i + near_offset (1,470) in the same half, all 9 categoricals equal, at least
     min_shared_numeric (6) numerics non-null in both and at least min_equal_share (80%) of those equal.
Union-find joins the links. One row per family is kept: the first (lowest customer_id).
Port of number_audit_scripts/lib/common.py:120-152.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FamilyResult:
    family_id: np.ndarray      # per row: customer_id of the family's first row
    kept_mask: np.ndarray      # True on the first row of each family
    links_copy: int
    links_near: int
    sizes: dict[int, int]      # family size -> number of families
    removed: pd.DataFrame      # duplicate_families.csv


def find_families(frame: pd.DataFrame, cfg: Mapping) -> FamilyResult:
    if not frame["customer_id"].is_monotonic_increasing:
        raise ValueError("find_families needs the frame sorted by customer_id")
    frame = frame.reset_index(drop=True)
    n, k, j_off = len(frame), int(cfg["copy_offset"]), int(cfg["near_offset"])
    codes = pd.factorize(frame[list(cfg["categorical"])].astype(str).agg("|".join, axis=1))[0]
    num = frame[list(cfg["numeric"])].to_numpy(dtype=float)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    links_copy = 0
    for i in range(min(k, n - k)):
        parent[find(i + k)] = find(i)
        links_copy += 1
    links_near = 0
    for i in range(n - j_off):
        j = i + j_off
        if (i < k) != (j < k) or codes[i] != codes[j]:
            continue
        a, b = num[i], num[j]
        both = ~np.isnan(a) & ~np.isnan(b)
        if both.sum() >= cfg["min_shared_numeric"] and (a[both] == b[both]).mean() >= cfg["min_equal_share"]:
            parent[find(j)] = find(i)
            links_near += 1
    roots = np.array([find(i) for i in range(n)])
    first_pos = pd.Series(np.arange(n)).groupby(roots).transform("min").to_numpy()
    ids = frame["customer_id"].to_numpy()
    family_id = ids[first_pos]
    kept_mask = first_pos == np.arange(n)
    size_of = Counter(family_id.tolist())
    sizes = dict(sorted(Counter(size_of.values()).items()))
    values = frame.drop(columns=["customer_id"])
    removed_pos = np.flatnonzero(~kept_mask)
    removed = pd.DataFrame({
        "family_id": family_id[removed_pos],
        "customer_id": ids[removed_pos],
        "kept_customer_id": family_id[removed_pos],
        "link": [f"+{k}" if p >= k else str(j_off) for p in removed_pos],
        "family_size": [size_of[f] for f in family_id[removed_pos]],
        "exact": [bool(values.iloc[[p, first_pos[p]]].duplicated().iloc[1]) for p in removed_pos],
    })
    return FamilyResult(family_id, kept_mask, links_copy, links_near, sizes, removed)
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/stage1_data_cleaning/test_families.py -v`
Expected: `3 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/churnguard/stages/stage1_data_cleaning/families.py tests/stage1_data_cleaning/test_families.py
git commit -q -m "feat(stage1): duplicate family rule

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task B6: stage 1 `stage.py` and `reports.py`, plus the shared run fixture

**Files:**
- Create: `src/churnguard/stages/stage1_data_cleaning/reports.py`, `.../stage1_data_cleaning/stage.py`
- Modify: `tests/conftest.py` (add `training_run_factory`)
- Test: `tests/stage1_data_cleaning/test_stage1.py`

- [ ] **Step 1: Add the session fixture to `tests/conftest.py`** (append)

```python
@pytest.fixture(scope="session")
def training_run_factory(settings, test_db, tmp_path_factory):
    """Run stages 0..to_stage once per session (cached) against the test database, without MLflow.
    Returns (RunResult, terminal text)."""
    import io

    from churnguard.core.paths import Paths
    from churnguard.core.runner import RunOptions, run_training

    cache: dict[str, tuple] = {}

    def run(to_stage: int, **options):
        key = f"{to_stage}:{sorted(options.items())!r}"
        if key not in cache:
            out = io.StringIO()
            work = tmp_path_factory.mktemp(f"run_to_{to_stage}")
            opts = RunOptions(to_stage=to_stage, database="test", mlflow=False, **options)
            cache[key] = (run_training(opts, settings=settings, paths=Paths(work=work), out=out), out.getvalue())
        return cache[key]

    return run
```

- [ ] **Step 2: Write the failing test** `tests/stage1_data_cleaning/test_stage1.py`

```python
import io
import json

import pandas as pd
import pytest

from churnguard.core.manifest import read_manifest
from churnguard.core.paths import Paths
from churnguard.core.runner import RunOptions, run_training

pytestmark = [pytest.mark.db, pytest.mark.data]
LEAK = "duplicate-customer leak: 3,553 copies removed, 2,077 customers kept; 5 exact pairs remain"


def test_stage1_outputs(training_run_factory):
    result, text = training_run_factory(1)
    folder = result.run_dir / "stage1-data_cleaning"
    m = read_manifest(folder / "manifest.json")
    assert (result.exit_code, m["level"], m["warnings"]) == (0, "warn", [LEAK])
    assert {k: m["metrics"][k] for k in ("rows_in", "aliases_mapped", "rejected", "families", "copies_removed",
                                         "exact_copies_removed", "exact_pairs_all", "exact_pairs_kept", "rows_out",
                                         "train_rows", "val_rows", "test_rows")} == {
        "rows_in": 5630, "aliases_mapped": 2924, "rejected": 0, "families": 2077, "copies_removed": 3553,
        "exact_copies_removed": 274, "exact_pairs_all": 557, "exact_pairs_kept": 5, "rows_out": 2077,
        "train_rows": 1453, "val_rows": 312, "test_rows": 312}
    assert sorted(p.name for p in folder.iterdir()) == sorted(
        ["clean.parquet", "cleaning_report.json", "cleaning_steps.csv", "duplicate_families.csv",
         "split_summary.csv", "manifest.json"])
    assert pd.read_parquet(folder / "clean.parquet").shape == (2077, 21)
    steps = pd.read_csv(folder / "cleaning_steps.csv")
    assert steps["step"].value_counts().to_dict() == {"clip": 12, "aliases": 4, "dedupe_id": 1, "reject": 1,
                                                      "dedupe_families": 1}
    assert len(pd.read_csv(folder / "duplicate_families.csv")) == 3553
    split = pd.read_csv(folder / "split_summary.csv").set_index("split")
    assert split.loc[["train", "val", "test"], ["rows", "churned", "tenure_zero", "scoreable",
                                               "scoreable_churned"]].values.tolist() == [
        [1453, 235, 272, 1181, 94], [312, 51, 49, 263, 25], [312, 50, 50, 262, 25]]
    report = json.loads((folder / "cleaning_report.json").read_text())
    assert report["leak"]["copies_removed"] == 3553 and report["dedupe"] == "one_per_family"
    db = next(o for o in m["outputs"] if o["kind"] == "db")
    assert db["table"] == "training_rows" and db["verified_rows"] == 2077 and len(db["content_sha256"]) == 64
    assert "  status  WARN" in text and "training_rows" in text


def test_a_second_run_verifies_instead_of_writing(training_run_factory, settings, tmp_path):
    training_run_factory(1)
    out = io.StringIO()
    result = run_training(RunOptions(to_stage=1, database="test", mlflow=False), settings=settings,
                          paths=Paths(work=tmp_path), out=out)
    m = read_manifest(result.run_dir / "stage1-data_cleaning" / "manifest.json")
    db = next(o for o in m["outputs"] if o["kind"] == "db")
    assert (db["rows_written"], db["verified_rows"]) == (0, 2077)
    assert "training_rows verified (2,077 rows)" in out.getvalue()
```

- [ ] **Step 3: Run it to see it fail**

Run: `uv run pytest tests/stage1_data_cleaning/test_stage1.py -v`
Expected: FAIL: stage 1 ends `FAILED` with `stage1-data_cleaning is not built yet`.

- [ ] **Step 4: Write `src/churnguard/stages/stage1_data_cleaning/reports.py`** with this interface

```python
"""Stage 1 report tables."""

from __future__ import annotations

import pandas as pd

STEP_COLUMNS = ["step", "column", "action", "rows_affected", "detail"]
SPLIT_COLUMNS = ["split", "rows", "churned", "churn_rate", "tenure_zero", "scoreable", "scoreable_churned"]


def cleaning_steps_frame(*, id_removed: int, id_col: str, alias_records: list[dict], clip_records: list[dict],
                         rejected: int, families_removed: int, dedupe: str) -> pd.DataFrame:
    """19 rows for the Kaggle file: dedupe_id 1, aliases 1 per alias (4), clip 1 per column (12), reject 1,
    dedupe_families 1. action: 'drop repeated id', 'map CC -> Credit Card', 'clip [1, 3]', 'drop invalid rows',
    'keep first row per family' or 'keep all rows (golden)'."""


def split_summary_frame(parts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per split in train, val, test order (SPLIT_COLUMNS); scoreable uses
    core.contract.customers.scoreable_mask; tenure_zero counts tenure_months == 0."""


def cleaning_report(*, inspect: dict, alias_records: list[dict], clip_records: list[dict], rejected: int,
                    families: dict, dedupe: str, exact_pairs_all: int, exact_pairs_kept: int,
                    split_counts: dict[str, int], rows_out: int) -> dict:
    """JSON report: {'inspect', 'aliases', 'clip', 'rejected', 'families': {'count', 'sizes', 'links_copy',
    'links_near'}, 'dedupe', 'leak': {'copies_removed', 'exact_copies_removed', 'exact_pairs_all',
    'exact_pairs_kept', 'note'}, 'split', 'rows_out'}."""
```

- [ ] **Step 5: Write `src/churnguard/stages/stage1_data_cleaning/stage.py`**

```python
"""stage1-data_cleaning: raw.parquet -> one row per customer family -> training_rows (+ report files)."""

from __future__ import annotations

import json

import pandas as pd

from churnguard.core.contract.customers import INPUT_COLUMNS, violations
from churnguard.core.render import fmt_int
from churnguard.core.runner import StageContext, StageFailed
from churnguard.core.training_rows import FRAME_COLUMNS, assign_split, content_sha256, insert_or_verify
from churnguard.stages.stage1_data_cleaning import cleaning, reports
from churnguard.stages.stage1_data_cleaning.families import find_families


def run(ctx: StageContext) -> None:
    sec, mapping = ctx.section, ctx.config.mapping
    id_col, label = mapping["id"], mapping["label"]
    raw_cols = ctx.config.section("stage0-ingest")["columns"]
    with ctx.step("schema") as s:
        raw = pd.read_parquet(ctx.input_file("stage0-ingest", "raw.parquet"))
        cleaning.check_schema(raw, raw_cols)
        s.detail = f"{len(raw_cols)} columns present"
    with ctx.step("inspect") as s:
        inspect = cleaning.inspect_raw(raw, id_col, list(sec["allowed"]))
        s.detail = f"{fmt_int(inspect['rows'])} rows, {inspect['duplicate_ids']} duplicate ids"
    with ctx.step("dedupe_id") as s:
        df, id_removed = cleaning.dedupe_id(raw, id_col)
        s.detail = f"{id_removed} removed"
    with ctx.step("aliases") as s:
        df, alias_records = cleaning.normalise_aliases(df, sec["aliases"], sec["allowed"])
        mapped = sum(r["rows"] for r in alias_records)
        s.detail = f"{fmt_int(mapped)} values mapped (" + ", ".join(
            f"{r['from']} {fmt_int(r['rows'])}" for r in alias_records) + ")"
    with ctx.step("clip") as s:
        df, clip_records = cleaning.clip_ranges(df, sec["clip"])
        s.detail = f"{sum(r['rows'] for r in clip_records)} values clipped in {len(clip_records)} columns"
    with ctx.step("reject") as s:
        df, rejected = cleaning.reject_rows(df, id_col, label, sec["label_values"])
        if len(rejected) > sec["max_rejected_share"] * len(raw):
            raise StageFailed(f"{len(rejected)} rows rejected, more than {sec['max_rejected_share']:.0%}")
        s.detail = f"{len(rejected)} rows rejected (max {sec['max_rejected_share']:.0%})"
    with ctx.step("canonical") as s:
        frame = cleaning.to_canonical(df, mapping)
        exact_all = cleaning.exact_pairs(frame)
        s.detail = f"{frame.shape[1]} columns, numeric scales applied, {exact_all} exact pairs"
    with ctx.step("validate") as s:
        bad = violations(frame[list(INPUT_COLUMNS)])
        if not bad.empty:
            raise StageFailed(f"{len(bad)} contract violations, first: {bad.head(5).to_dict('records')}")
        s.detail = "contract rules pass"
    with ctx.step("families") as s:
        fam = find_families(frame, sec["families"])
        sizes = ", ".join(f"{fmt_int(v)} of {k}" for k, v in fam.sizes.items())
        s.detail = (f"{fmt_int(int(fam.kept_mask.sum()))} families ({sizes}); {fmt_int(fam.links_copy)} copy links, "
                    f"{fmt_int(fam.links_near)} near links")
        fam.removed.to_csv(ctx.out("duplicate_families.csv"), index=False)
        ctx.add_output_file("duplicate_families.csv", role="report", rows=len(fam.removed),
                            columns=fam.removed.shape[1])
    mode = sec["dedupe"]
    with ctx.step("dedupe_families") as s:
        removed, exact_removed = len(fam.removed), int(fam.removed["exact"].sum())
        if mode == "one_per_family":
            frame = frame[fam.kept_mask].reset_index(drop=True)
            exact_kept = cleaning.exact_pairs(frame)
            s.detail = f"{fmt_int(removed)} copies removed, {fmt_int(len(frame))} kept; {exact_kept} exact pairs remain"
            ctx.warn(f"duplicate-customer leak: {fmt_int(removed)} copies removed, {fmt_int(len(frame))} customers "
                     f"kept; {exact_kept} exact pairs remain")
        elif mode == "keep_all":
            exact_kept = exact_all
            s.warn(f"keep_all: {fmt_int(len(frame))} rows kept, {fmt_int(removed)} copies stay (golden mode only)")
            ctx.warn(f"duplicate-customer leak: {fmt_int(removed)} copies kept on purpose (dedupe: keep_all, "
                     "v1.0.0 golden mode)")
        else:
            raise StageFailed(f"unknown dedupe mode {mode!r}")
        pinned = sec["pinned"][mode]
        if len(frame) != pinned["rows"]:
            raise StageFailed(f"{len(frame)} rows after dedupe, pinned {pinned['rows']} for this dataset")
        ctx.decision("duplicate families", mode, "STAGE_PIPELINE_PLAN.md 9.2",
                     f"{removed} copies in {int(fam.kept_mask.sum())} families")
    with ctx.step("split") as s:
        frame = assign_split(frame, sec["split"])
        counts = frame["split"].value_counts().to_dict()
        sizes = [counts.get(n, 0) for n in ("train", "val", "test")]
        if sizes != pinned["split"]:
            raise StageFailed(f"split sizes {sizes} differ from pinned {pinned['split']}")
        ctx.check("split_sizes", "pass", sizes, pinned["split"])
        parts = {n: frame[frame["split"] == n] for n in ("train", "val", "test")}
        summary = reports.split_summary_frame(parts)
        summary.to_csv(ctx.out("split_summary.csv"), index=False)
        ctx.add_output_file("split_summary.csv", role="report", rows=3, columns=summary.shape[1])
        s.detail = " / ".join(fmt_int(x) for x in sizes) + f" (seed {sec['split']['seed']}, stratified on churn)"
    with ctx.step("load") as s:
        with ctx.connect() as conn:
            written, verified = insert_or_verify(conn, frame, ctx.dataset_sha256)
            conn.commit()
        s.detail = f"training_rows +{fmt_int(written)}" if written else f"training_rows verified ({fmt_int(verified)} rows)"
        ctx.add_output_db("training_rows", role="truth", rows_written=written, verified_rows=verified,
                          content_sha256=content_sha256(frame), columns=len(FRAME_COLUMNS))
        frame.to_parquet(ctx.out("clean.parquet"), index=False)
        ctx.add_output_file("clean.parquet", role="export", rows=len(frame), columns=frame.shape[1], primary=True)
        steps = reports.cleaning_steps_frame(id_removed=id_removed, id_col=id_col, alias_records=alias_records,
                                             clip_records=clip_records, rejected=len(rejected),
                                             families_removed=removed if mode == "one_per_family" else 0, dedupe=mode)
        steps.to_csv(ctx.out("cleaning_steps.csv"), index=False)
        ctx.add_output_file("cleaning_steps.csv", role="report", rows=len(steps), columns=steps.shape[1])
        report = reports.cleaning_report(
            inspect=inspect, alias_records=alias_records, clip_records=clip_records, rejected=len(rejected),
            families={"count": int(fam.kept_mask.sum()), "sizes": fam.sizes, "links_copy": fam.links_copy,
                      "links_near": fam.links_near},
            dedupe=mode, exact_pairs_all=exact_all, exact_pairs_kept=exact_kept, split_counts=counts,
            rows_out=len(frame))
        report["leak"].update(copies_removed=removed, exact_copies_removed=exact_removed)
        ctx.out("cleaning_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        ctx.add_output_file("cleaning_report.json", role="report")
    ctx.metrics(rows_in=len(raw), aliases_mapped=mapped, rejected=len(rejected), families=int(fam.kept_mask.sum()),
                copies_removed=removed, exact_copies_removed=exact_removed, exact_pairs_all=exact_all,
                exact_pairs_kept=exact_kept, rows_out=len(frame), train_rows=sizes[0], val_rows=sizes[1],
                test_rows=sizes[2], churn_rate=float(frame["churn"].mean()))
    ctx.set_next("stage2-eda", [f"training_rows (split = train, {fmt_int(sizes[0])} rows)"])
```

In `cleaning_report`, `leak` starts as `{'copies_removed': 0, 'exact_copies_removed': 0, 'exact_pairs_all': ...,
'exact_pairs_kept': ..., 'note': 'the file stores most customers 2 or 4 times; a random row split puts copies of
one customer in train and test'}` and the stage fills the two counts as shown.

- [ ] **Step 6: Run the tests**

Run: `uv run pytest tests/stage1_data_cleaning -v`
Expected: `13 passed` (8 cleaning, 3 families, 2 stage).

- [ ] **Step 7: Commit**

```bash
git add src/churnguard/stages/stage1_data_cleaning tests/conftest.py tests/stage1_data_cleaning/test_stage1.py
git commit -q -m "feat(stage1): cleaning stage with family dedupe, split and training_rows

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task B7: stage 2 analyzers (narrator, class balance, numeric, categorical)

Ports (keep the math exactly; drop plots, logging and signal loggers; em dashes in strings become colons):
- `narrator.py`: `V1:src/ml/eda/reporting/narrator.py:25-100` (bands, p verdicts at 1e-4, 0.01, 0.05, Mann-Whitney and chi-squared sentences).
- `class_balance.py`: `V1:src/ml/eda/global_analysis/class_balance.py:49-81` and `:138-175` (severity: balanced < 2, moderate < 5, heavy < 10, else severe; strategies none, algorithmic_weights, weights_plus_threshold_tuning, stack_multiple_strategies).
- `numeric.py`: `V1:src/ml/eda/analyzers/numeric.py:43-189` and `:274-320` (dropna; `scipy.stats.mannwhitneyu(..., alternative="two-sided")`; pooled Cohen's d, churned minus retained; skew `Series.skew()`; IQR 1.5 outliers; signal and transform rules; `n` = non-null count).
- `categorical.py`: `V1:src/ml/eda/analyzers/categorical.py:51-152` and `:248-end` (`scipy.stats.chi2_contingency` with its default Yates correction; Cramér's V = sqrt(chi2 / (n * (min(r, c) - 1))); per-level churn rate and lift; hotspot when lift >= `level_hotspot_lift`; min expected count flag).

**Files:**
- Create: `src/churnguard/stages/stage2_eda/__init__.py` (empty), `narrator.py`, `class_balance.py`, `numeric.py`, `categorical.py` in that folder
- Test: `tests/stage2_eda/test_analyzers.py`

- [ ] **Step 1: Write the failing test** `tests/stage2_eda/test_analyzers.py`

```python
import numpy as np
import pandas as pd
import pytest

from churnguard.stages.stage2_eda.categorical import categorical_test
from churnguard.stages.stage2_eda.class_balance import class_balance
from churnguard.stages.stage2_eda.narrator import band, numeric_sentence, p_verdict
from churnguard.stages.stage2_eda.numeric import numeric_test

D_BANDS, V_BANDS = [0.2, 0.5, 0.8], [0.1, 0.3]


def test_bands_and_verdicts():
    assert [band(x, D_BANDS, ["negligible", "small", "medium", "large"]) for x in (-0.1, 0.3, -0.6, 1.2)] == [
        "negligible", "small", "medium", "large"]
    assert [band(x, V_BANDS, ["weak", "moderate", "strong"]) for x in (0.05, 0.2, 0.31)] == [
        "weak", "moderate", "strong"]
    assert [p_verdict(p) for p in (1e-5, 0.005, 0.03, 0.2)] == [
        "highly significant", "very significant", "significant", "not significant"]
    sentence = numeric_sentence("tenure_months", -1.0095, 1e-46, "large")
    assert "tenure_months" in sentence and "\u2014" not in sentence


def test_class_balance_severity():
    y = pd.Series([0] * 1218 + [1] * 235)
    cb = class_balance(y, [2.0, 5.0, 10.0])
    assert (cb["rows"], cb["churned"], cb["retained"]) == (1453, 235, 1218)
    assert cb["churn_rate"] == pytest.approx(0.16173434273916035, abs=1e-15)
    assert cb["imbalance_ratio"] == pytest.approx(5.182978723404255, abs=1e-12)
    assert (cb["severity"], cb["strategy"]) == ("heavy", "weights_plus_threshold_tuning")
    assert class_balance(pd.Series([0] * 4 + [1]), [2.0, 5.0, 10.0])["severity"] == "heavy"
    assert class_balance(pd.Series([0] * 3 + [1]), [2.0, 5.0, 10.0])["severity"] == "moderate"


def test_numeric_test_matches_scipy():
    from scipy.stats import mannwhitneyu

    rng = np.random.default_rng(0)
    x = pd.Series(np.r_[rng.normal(10, 2, 200), [np.nan] * 5, rng.normal(8, 2, 50)])
    y = pd.Series([0] * 205 + [1] * 50)
    r = numeric_test(x, y, alpha=0.05, d_bands=D_BANDS, skew_heavy=1.5, skew_moderate=0.8, outlier_pct=5.0)
    churned, retained = x[y == 1].dropna(), x[y == 0].dropna()
    pooled = np.sqrt(((len(churned) - 1) * churned.var() + (len(retained) - 1) * retained.var())
                     / (len(churned) + len(retained) - 2))
    assert r["n"] == 250 and r["cohens_d"] == pytest.approx((churned.mean() - retained.mean()) / pooled)
    assert r["p_value"] == mannwhitneyu(churned, retained, alternative="two-sided").pvalue
    assert set(r) >= {"statistic", "churn_mean", "stay_mean", "skew", "outlier_pct", "effect_band", "signal",
                      "transform", "narrative"}


def test_categorical_test_uses_yates_on_2x2():
    from scipy.stats import chi2_contingency

    x = pd.Series(["a"] * 60 + ["b"] * 40)
    y = pd.Series([1] * 20 + [0] * 40 + [1] * 5 + [0] * 35)
    r = categorical_test(x, y, alpha=0.05, v_bands=V_BANDS, hotspot_lift=1.5, min_expected=5)
    chi2 = chi2_contingency(pd.crosstab(x, y))[0]
    assert r["statistic"] == chi2 and r["cramers_v"] == pytest.approx(np.sqrt(chi2 / 100))
    assert [lv["level"] for lv in r["levels"]] == ["a", "b"]
    assert r["levels"][0]["churn_rate"] == pytest.approx(1 / 3)
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/stage2_eda/test_analyzers.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'churnguard.stages.stage2_eda'`.

- [ ] **Step 3: Write the four modules with exactly these public functions**

`narrator.py`:
```python
def band(value: float, edges: Sequence[float], labels: Sequence[str]) -> str:
    """labels[i] for the first edge with abs(value) < edges[i]; the last label otherwise (len(labels) = len(edges) + 1)."""

def p_verdict(p: float) -> str:
    """'highly significant' p < 1e-4, 'very significant' < 0.01, 'significant' < 0.05, else 'not significant'."""

def numeric_sentence(feature: str, d: float, p: float, effect_band: str) -> str:
    """One plain sentence, e.g. 'tenure_months: churners differ from stayers with a large effect (Cohen's d -1.01),
    highly significant (p = 1.02e-46).' No em dashes."""

def categorical_sentence(feature: str, v: float, p: float, effect_band: str) -> str: ...
```

`class_balance.py`:
```python
def class_balance(y: pd.Series, bands: Sequence[float]) -> dict:
    """{'rows', 'churned', 'retained', 'churn_rate', 'imbalance_ratio' (retained / churned), 'severity',
    'strategy', 'rationale'}; severity from bands [2, 5, 10]: balanced, moderate, heavy, severe."""
```

`numeric.py`:
```python
def numeric_test(x: pd.Series, y: pd.Series, *, alpha: float, d_bands: Sequence[float], skew_heavy: float,
                 skew_moderate: float, outlier_pct: float) -> dict:
    """{'n', 'churn_mean', 'stay_mean', 'statistic' (U), 'p_value', 'cohens_d', 'effect_band', 'skew',
    'outlier_pct', 'signal', 'transform', 'narrative'}. Signal: strong |d| >= 0.8 and p < 0.01, moderate
    |d| >= 0.5 and p < 0.01, weak |d| >= 0.2 and p < 0.05, else negligible (numeric.py:285-292).
    Transform: 'log1p' |skew| >= skew_heavy; 'log1p (optional)' |skew| >= skew_moderate and outlier % >= outlier_pct;
    else 'none'."""
```

`categorical.py`:
```python
def categorical_test(x: pd.Series, y: pd.Series, *, alpha: float, v_bands: Sequence[float], hotspot_lift: float,
                     min_expected: float) -> dict:
    """{'n', 'statistic' (chi2), 'p_value', 'dof', 'cramers_v', 'effect_band', 'low_expected' (bool),
    'levels': [{'level', 'rows', 'churned', 'churn_rate', 'lift', 'hotspot'}] sorted by level as text,
    'narrative'}. Levels are formatted with str(); ints stay '1', '2'."""
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/stage2_eda/test_analyzers.py -v`
Expected: `4 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/churnguard/stages/stage2_eda tests/stage2_eda/test_analyzers.py
git commit -q -m "feat(stage2): narrator, class balance, numeric and categorical tests

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task B8: stage 2 correlation, cohorts, drop candidates

Ports:
- `correlation.py`: `V1:src/ml/eda/global_analysis/correlation.py:51-157`. LISTWISE (conflict 1 in section 0.5): drop rows with any null in the numeric columns, Pearson matrix, pairs with |r| >= `corr_moderate` (moderate) / `corr_strong` (strong), VIF = diagonal of the inverse correlation matrix (`:143-157`).
- `cohorts.py`: `V1:src/ml/eda/global_analysis/cohorts.py:86-185`. Tenure bins via `pd.cut(..., bins, labels, right=True)` on non-null tenure; plus the new `tenure_zero` cohort (tenure_months == 0).
- `drops.py`: new, the written stage 2 step 7 rule.

**Files:**
- Create: `src/churnguard/stages/stage2_eda/correlation.py`, `cohorts.py`, `drops.py`
- Test: `tests/stage2_eda/test_global.py`

- [ ] **Step 1: Write the failing test** `tests/stage2_eda/test_global.py`

```python
import numpy as np
import pandas as pd
import pytest

from churnguard.stages.stage2_eda.cohorts import cohort_table
from churnguard.stages.stage2_eda.correlation import correlation_vif
from churnguard.stages.stage2_eda.drops import drop_candidates


def test_correlation_is_listwise_and_vif_is_the_inverse_diagonal():
    rng = np.random.default_rng(1)
    a = rng.normal(size=300)
    df = pd.DataFrame({"a": a, "b": a * 0.9 + rng.normal(scale=0.3, size=300), "c": rng.normal(size=300)})
    df.loc[:9, "c"] = np.nan
    r = correlation_vif(df, ["a", "b", "c"], moderate=0.5, strong=0.85)
    assert r["sample_size"] == 290
    corr = df.dropna().corr()
    assert r["matrix"].equals(corr)
    assert r["vif"]["a"] == pytest.approx(np.linalg.inv(corr.values)[0, 0])
    assert [(p["feature_a"], p["feature_b"], p["severity"]) for p in r["pairs"]] == [("a", "b", "strong")]


def test_cohorts_tenure_bins_and_tenure_zero():
    df = pd.DataFrame({"tenure_months": [0, 0, 3, 10, 30, np.nan], "churn": [1, 1, 0, 0, 0, 1],
                       "city_tier": [1, 1, 2, 2, 3, 3]})
    spec = {"tenure": {"column": "tenure_months", "bins": [-0.1, 6, 24, 10000], "labels": ["0-6", "6-24", "24+"]},
            "city_tier": {"column": "city_tier"}}
    t = cohort_table(df, spec, hotspot_lift=2.0)
    assert list(t.columns) == ["cohort", "level", "rows", "churned", "churn_rate", "lift", "hotspot"]
    tenure = t[t["cohort"] == "tenure"].set_index("level")
    assert tenure["rows"].to_dict() == {"0-6": 3, "6-24": 1, "24+": 1}
    zero = t[t["cohort"] == "tenure_zero"].iloc[0]
    assert (zero["level"], zero["rows"], zero["churn_rate"]) == ("0", 2, 1.0)
    assert bool(zero["hotspot"]) is True  # lift 1.0 / 0.5 = 2.0


def test_drop_candidates_written_rule():
    numeric = pd.DataFrame({"feature": ["x", "y", "z"], "p_value": [0.3, 0.3, 0.01], "cohens_d": [0.1, 0.4, 0.1]})
    categorical = pd.DataFrame({"feature": ["g", "h"], "p_value": [0.33, 0.01], "cramers_v": [0.02, 0.05]})
    d = drop_candidates(numeric, categorical, alpha=0.05, d_small=0.2, v_weak=0.1)
    assert d["feature"].tolist() == ["x", "g"]
    assert list(d.columns) == ["feature", "kind", "p_value", "effect_size", "rule"]
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/stage2_eda/test_global.py -v`
Expected: FAIL with `ModuleNotFoundError ... correlation`.

- [ ] **Step 3: Write the three modules with exactly these public functions**

```python
# correlation.py
def correlation_vif(df: pd.DataFrame, columns: Sequence[str], *, moderate: float, strong: float) -> dict:
    """{'sample_size', 'matrix' (DataFrame, listwise Pearson), 'pairs': [{'feature_a', 'feature_b', 'pearson_r',
    'abs_r', 'severity'}] with abs_r >= moderate, sorted by abs_r descending, 'vif': {col: float},
    'max_vif': (col, value)}."""

# cohorts.py
def cohort_table(df: pd.DataFrame, spec: Mapping, *, hotspot_lift: float) -> pd.DataFrame:
    """Rows per cohort level, in spec order then level order; a 'tenure_zero' cohort (level '0') follows the tenure
    cohort when spec has 'tenure'. lift = churn_rate / overall churn rate of df; hotspot = lift >= hotspot_lift.
    Rows with a null cohort column are left out of that cohort."""

# drops.py
def drop_candidates(numeric: pd.DataFrame, categorical: pd.DataFrame, *, alpha: float, d_small: float,
                    v_weak: float) -> pd.DataFrame:
    """Numeric: p >= alpha and |d| < d_small (rule 'p >= 0.05 and |d| < 0.2').
    Categorical: p >= alpha and V < v_weak (rule 'p >= 0.05 and V < 0.1'). Numeric first, input order kept."""
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/stage2_eda/test_global.py -v`
Expected: `3 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/churnguard/stages/stage2_eda tests/stage2_eda/test_global.py
git commit -q -m "feat(stage2): listwise correlation and VIF, cohorts, drop candidates

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task B9: stage 2 `stage.py` and `publish.py` (feature_stats)

**Files:**
- Create: `src/churnguard/stages/stage2_eda/publish.py`, `src/churnguard/stages/stage2_eda/stage.py`
- Test: `tests/stage2_eda/test_stage2.py`

- [ ] **Step 1: Write the failing test** `tests/stage2_eda/test_stage2.py` (numbers from `../number_audit_scripts/out/s08_dedup_eda.json`)

```python
import json

import pandas as pd
import pytest

from churnguard.core.manifest import read_manifest

pytestmark = [pytest.mark.db, pytest.mark.data]
TOL = 1e-9
CAT = {  # feature: (cramers_v, p_value, chi2)
    "gender": (0.025287789783504024, 0.3350830441513344, 0.9291532695317052),
    "city_tier": (0.06653598820641764, 0.04010545542634512, 6.432485816756406),
    "marital_status": (0.17927706139927682, 7.232130635382267e-11, 46.69980467297398),
    "preferred_payment_mode": (0.09096285100017881, 0.01718494430695644, 12.022471100803301),
    "preferred_login_device": (0.04365383166158596, 0.09611100937436567, 2.7689196482264364),
    "preferred_order_cat": (0.20202212329904817, 4.067683475738467e-12, 59.30119935317771),
    "complain": (0.284078789637671, 2.5202602907448325e-27, 117.258202423072),
}
NUM = {  # feature: (cohens_d, p_value, skew, n, transform, signal)
    "tenure_months": (-1.0095135520311216, 1.0237272286344576e-46, 0.64303174895075, 1321, "none", "strong"),
    "order_count": (-0.05872350391086875, 0.3514013131554554, 2.2958394136186757, 1399, "log1p", "negligible"),
    "day_since_last_order": (-0.3999193620986318, 3.803746502187303e-12, 1.9020387304064534, 1409, "log1p", "weak"),
    "hour_spend_on_app": (0.09295710580415296, 0.267471320534718, 0.0898140715053474, 1321, "none", "negligible"),
    "number_of_address": (0.17241537180129693, 0.11153107905302743, 1.3600839067057093, 1453, "none", "negligible"),
    "number_of_device_registered": (0.3894232108967635, 2.325028878260212e-07, -0.5231065213714702, 1453, "none",
                                    "weak"),
    "coupon_used": (-0.01205405456864122, 0.7645928263251884, 2.826081645028974, 1358, "log1p", "negligible"),
    "cashback_amount": (-0.4226436429950156, 2.1985064406424313e-12, 1.1773374568129926, 1453, "log1p (optional)",
                        "weak"),
    "order_amount_hike_from_last_year": (-0.07059542759161125, 0.12913733399929997, 0.7842344393207729, 1417, "none",
                                         "negligible"),
    "warehouse_to_home": (0.1794738294504746, 0.023168285539172807, 2.1478192757170937, 1318, "log1p", "negligible"),
    "satisfaction_score": (0.20456347009376236, 0.004743068422963338, 0.030565698347662824, 1453, "none", "weak"),
}


@pytest.fixture(scope="module")
def stage2(training_run_factory):
    result, text = training_run_factory(2)
    return result, result.run_dir / "stage2-eda", text


def test_class_balance_and_manifest(stage2):
    result, folder, _ = stage2
    m = read_manifest(folder / "manifest.json")
    assert m["status"] == "completed" and m["metrics"]["rows"] == 1453
    cb = json.loads((folder / "class_balance.json").read_text())
    assert cb["churn_rate"] == pytest.approx(0.16173434273916035, abs=TOL)
    assert cb["imbalance_ratio"] == pytest.approx(5.182978723404255, abs=TOL) and cb["severity"] == "heavy"


def test_categorical_tests(stage2):
    cat = pd.read_csv(stage2[1] / "categorical_tests.csv").set_index("feature")
    for feature, (v, p, chi2) in CAT.items():
        assert cat.loc[feature, "cramers_v"] == pytest.approx(v, abs=TOL)
        assert cat.loc[feature, "p_value"] == pytest.approx(p, rel=1e-9)
        assert cat.loc[feature, "statistic"] == pytest.approx(chi2, abs=1e-7)


def test_numeric_tests(stage2):
    num = pd.read_csv(stage2[1] / "numeric_tests.csv").set_index("feature")
    for feature, (d, p, skew, n, transform, signal) in NUM.items():
        row = num.loc[feature]
        assert row["cohens_d"] == pytest.approx(d, abs=TOL) and row["p_value"] == pytest.approx(p, rel=1e-9)
        assert row["skew"] == pytest.approx(skew, abs=TOL)
        assert (row["n"], row["transform"], row["signal"]) == (n, transform, signal)


def test_correlation_cohorts_drops(stage2):
    folder = stage2[1]
    vif = pd.read_csv(folder / "vif.csv").set_index("feature")["vif"]
    assert vif.idxmax() == "order_count" and vif.max() == pytest.approx(2.535146216731291, abs=TOL)
    m = read_manifest(folder / "manifest.json")
    assert m["metrics"]["correlation_sample_size"] == 825
    assert m["metrics"]["strongest_pair_r"] == pytest.approx(0.7428, abs=5e-5)
    cohorts = pd.read_csv(folder / "cohorts.csv", dtype={"level": str})
    tenure = cohorts[cohorts["cohort"] == "tenure"].set_index("level")
    assert tenure["rows"].to_dict() == {"0-6": 556, "6-24": 667, "24+": 98}
    assert tenure.loc["0-6", "churn_rate"] == pytest.approx(0.2841726618705036, abs=TOL)
    zero = cohorts[cohorts["cohort"] == "tenure_zero"].iloc[0]
    assert (zero["rows"], round(zero["churn_rate"], 12)) == (272, round(0.5183823529411765, 12))
    cod = cohorts[(cohorts["cohort"] == "preferred_payment_mode") & (cohorts["level"] == "COD")].iloc[0]
    assert (cod["rows"], cod["churn_rate"]) == (128, 0.25)
    drops = pd.read_csv(folder / "drop_candidates.csv")
    assert drops["feature"].tolist() == ["order_count", "hour_spend_on_app", "number_of_address", "coupon_used",
                                         "order_amount_hike_from_last_year", "gender", "preferred_login_device"]


def test_feature_stats_rows(stage2, settings, test_db):
    from churnguard.core.db import connect

    with connect(settings, "app", test_db) as conn:
        rows = conn.execute("SELECT feature, kind, computed_on, effect_size FROM feature_stats "
                            "WHERE kind IN ('numeric', 'categorical') ORDER BY feature").fetchall()
    assert len(rows) == 18 and {r[2] for r in rows} == {"train"}
    complain = next(r for r in rows if r[0] == "complain")
    assert complain[1] == "categorical" and complain[3] == pytest.approx(0.284078789637671, abs=TOL)
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/stage2_eda/test_stage2.py -v`
Expected: FAIL: stage 2 ends with `stage2-eda is not built yet`.

- [ ] **Step 3: Write `publish.py`** with this interface

```python
def upsert_feature_stats(conn, dataset_sha256: str, numeric: pd.DataFrame, categorical: pd.DataFrame,
                         computed_on: str = "train") -> int:
    """INSERT ... ON CONFLICT (dataset_sha256, feature) DO UPDATE for 11 numeric rows (test 'mann_whitney',
    effect 'cohens_d') and 7 categorical rows (test 'chi2', effect 'cramers_v'); statistic, p_value, effect_size,
    effect_band, churn_mean, stay_mean (numeric only), narrative, details (Jsonb: skew, n, transform, signal or
    dof, levels). Returns rows written (18). Caller commits."""
```

- [ ] **Step 4: Write `src/churnguard/stages/stage2_eda/stage.py`**

```python
"""stage2-eda: v1's measures on the train split only; files + feature_stats."""

from __future__ import annotations

import json

import pandas as pd

from churnguard.core.render import fmt_int
from churnguard.core.runner import StageContext, StageFailed
from churnguard.stages.stage2_eda.categorical import categorical_test
from churnguard.stages.stage2_eda.class_balance import class_balance
from churnguard.stages.stage2_eda.cohorts import cohort_table
from churnguard.stages.stage2_eda.correlation import correlation_vif
from churnguard.stages.stage2_eda.drops import drop_candidates
from churnguard.stages.stage2_eda.numeric import numeric_test
from churnguard.stages.stage2_eda.publish import upsert_feature_stats

D_LABELS = ["negligible", "small", "medium", "large"]


def _csv(ctx: StageContext, name: str, frame: pd.DataFrame, primary: bool = False) -> None:
    frame.to_csv(ctx.out(name), index=False)
    ctx.add_output_file(name, role="report", rows=len(frame), columns=frame.shape[1], primary=primary)


def run(ctx: StageContext) -> None:
    sec = ctx.section
    with ctx.step("sanity") as s:
        train = ctx.training_rows(("train",))["train"]
        if train["customer_id"].duplicated().any():
            raise StageFailed("duplicate customer_id in the train split")
        s.detail = f"{fmt_int(len(train))} rows, {fmt_int(int(train.isna().sum().sum()))} null cells, 0 duplicate ids"
    y = train["churn"]
    with ctx.step("class_balance") as s:
        cb = class_balance(y, sec["imbalance_bands"])
        ctx.out("class_balance.json").write_text(json.dumps(cb, indent=2) + "\n", encoding="utf-8")
        ctx.add_output_file("class_balance.json", role="report")
        s.detail = f"churn {cb['churn_rate']:.1%}, ratio {cb['imbalance_ratio']:.2f}:1 ({cb['severity']})"
    with ctx.step("numeric_tests") as s:
        num = pd.DataFrame([{"feature": c, **numeric_test(train[c], y, alpha=sec["alpha"], d_bands=sec["d_bands"],
                                                         skew_heavy=sec["skew_heavy"],
                                                         skew_moderate=sec["skew_moderate"],
                                                         outlier_pct=sec["outlier_pct_for_moderate_skew"])}
                            for c in sec["numeric"]])
        _csv(ctx, "numeric_tests.csv", num, primary=True)
        top = num.loc[num["cohens_d"].abs().idxmax()]
        s.detail = f"{len(num)} features, strongest {top['feature']} d {top['cohens_d']:+.2f}"
    with ctx.step("categorical_tests") as s:
        results = {c: categorical_test(train[c], y, alpha=sec["alpha"], v_bands=sec["v_bands"],
                                       hotspot_lift=sec["level_hotspot_lift"], min_expected=sec["min_expected"])
                   for c in sec["categorical"]}
        cat = pd.DataFrame([{"feature": c, **{k: v for k, v in r.items() if k != "levels"}}
                            for c, r in results.items()])
        rates = pd.DataFrame([{"feature": c, **lv} for c, r in results.items() for lv in r["levels"]])
        _csv(ctx, "categorical_tests.csv", cat)
        _csv(ctx, "category_churn_rates.csv", rates)
        top = cat.loc[cat["cramers_v"].idxmax()]
        s.detail = f"{len(cat)} features, strongest {top['feature']} V {top['cramers_v']:.3f}"
    with ctx.step("correlation_vif") as s:
        corr = correlation_vif(train, sec["numeric"], moderate=sec["corr_moderate"], strong=sec["corr_strong"])
        corr["matrix"].rename_axis("feature").reset_index().to_csv(ctx.out("correlation_matrix.csv"), index=False)
        ctx.add_output_file("correlation_matrix.csv", role="report", rows=len(sec["numeric"]),
                            columns=len(sec["numeric"]) + 1)
        _csv(ctx, "vif.csv", pd.DataFrame({"feature": list(corr["vif"]), "vif": list(corr["vif"].values())}))
        best = corr["pairs"][0] if corr["pairs"] else None
        s.detail = (f"listwise sample {fmt_int(corr['sample_size'])}, max VIF {corr['max_vif'][0]} "
                    f"{corr['max_vif'][1]:.2f}")
        if max(corr["vif"].values()) > sec["vif_limit"]:
            s.warn(s.detail + f" above {sec['vif_limit']}")
    with ctx.step("cohorts") as s:
        cohorts = cohort_table(train, sec["cohorts"], hotspot_lift=sec["cohort_hotspot_lift"])
        _csv(ctx, "cohorts.csv", cohorts)
        s.detail = f"{len(cohorts)} cohort levels, {int(cohorts['hotspot'].sum())} hotspots"
    with ctx.step("drop_candidates") as s:
        drops = drop_candidates(num, cat, alpha=sec["alpha"], d_small=sec["d_bands"][0], v_weak=sec["v_bands"][0])
        _csv(ctx, "drop_candidates.csv", drops)
        s.detail = f"{len(drops)} candidates (kept for the model; stage 3 records the decision)"
    with ctx.step("publish") as s:
        with ctx.connect() as conn:
            written = upsert_feature_stats(conn, ctx.dataset_sha256, num, cat)
            conn.commit()
        ctx.add_output_db("feature_stats", role="copy", rows_written=written)
        s.detail = f"feature_stats +{written}"
    ctx.metrics(rows=len(train), churn_rate=cb["churn_rate"], imbalance_ratio=cb["imbalance_ratio"],
                correlation_sample_size=corr["sample_size"], strongest_pair_r=best["pearson_r"] if best else 0.0,
                max_vif=corr["max_vif"][1], drop_candidates=len(drops),
                complain_cramers_v=float(cat.set_index("feature").loc["complain", "cramers_v"]))
    ctx.set_next("stage3-feature_engineering", ["training_rows (all splits)", "stage2-eda/categorical_tests.csv",
                                                "stage2-eda/drop_candidates.csv"])
```

- [ ] **Step 5: Run the tests**

Run: `uv run pytest tests/stage2_eda -v`
Expected: `12 passed` (4 analyzers, 3 global, 5 stage). If a numeric value misses by more than 1e-9, diff the port against the cited v1 lines before touching the test; the test numbers come from v1's own code on the same rows.

- [ ] **Step 6: Commit**

```bash
git add src/churnguard/stages/stage2_eda tests/stage2_eda/test_stage2.py
git commit -q -m "feat(stage2): EDA stage on the train split with feature_stats

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task B10: Chunk B verification

- [ ] **Step 1: Run every check**

```bash
cd /home/marco-hanna/Desktop/Gmail/KnowledgeBase/project/churnguard/churnguard
make lint
make test
CHURNGUARD_PG_PORT=1 uv run pytest -q
make eda
make status
git status --short
```

Expected:
- `make lint`: `All checks passed!`, files already formatted.
- `make test`: `120 passed` (Chunk A 79 + B1 5 + B2 8 + B3 3 + stage1 13 + stage2 12).
- Port 1 (CI view): no failures; every `db` test skipped.
- `make eda`: three blocks. Stage 1 block ends `  status  WARN   ... duplicate-customer leak: 3,553 copies removed, 2,077 customers kept; 5 exact pairs remain`; its `wrote` line ends `training_rows +2,077` on the first main-database run and `training_rows verified (2,077 rows)` after. Stage 2 status `OK`. Footer `run <id> finished WARN, exit 0`.
- `make status`: `stage0-ingest OK`, `stage1-data_cleaning WARN ...`, `stage2-eda OK`.
- `git status --short`: empty.

Chunk B is done when every line matches.

---
## Chunk C: stages 3 to 5, MLflow, golden tests, v2.0.0 pin

Chunk C starts from a green Chunk B. It ports the feature bundle (format `churnguard.feature_bundle/2`), the training policy, SHAP, the reference profile, Optuna re-tuning and MLflow logging, then builds stages 3, 4 and 5, the v1.0.0 golden run and the v2.0.0 golden pin. Every number the tests assert is in section 0.4.

Source shorthand as in Chunk B. Additional: `AGENTIC/features/engineer.py` line map: constants 1-38, `fit` 56-63, `transform` 65-74, `_target_encoding` 78-84, `_financial_stress` 85-90, `_service_dependency` 91-97, `_engagement_decay` 98-105, `_contract_risk` 106-121, `to_dict` 122-129, `from_dict` 130-136.

---

### Task C1: stage 3 imputer, engineer, preprocessor, bundle

**Files:**
- Create: `src/churnguard/stages/stage3_feature_engineering/__init__.py` (empty), `imputer.py`, `engineer.py`, `preprocessor.py`, `bundle.py` in that folder
- Test: `tests/stage3_feature_engineering/test_bundle.py`

Ports:
- `engineer.py`: `AGENTIC/features/engineer.py:1-136` verbatim except: replace the pydantic `FeatureConfig` with the `FeatureSpec` dataclass below; keep `ENGINEERED_FEATURES` and `SINGLE_SOURCE`; keep `to_dict` storing target rates as `[key, rate]` pairs with exact floats.
- `preprocessor.py`: `AGENTIC/features/preprocessor.py:1-77` verbatim (numeric columns via `select_dtypes`, sklearn median imputer + `StandardScaler`, `OneHotEncoder` for the one-hot columns, passthrough of `city_tier`; exact-float `to_dict`/`from_dict`).
- `bundle.py`: `AGENTIC/features/bundle.py:1-78`, upgraded to format `/2`: the raw imputer runs first (fixes the crash of `_engagement_decay` on a null `hour_spend_on_app` at scoring time), and the bundle accepts frames with a `customer_id` column.
- `imputer.py`: new; logic of `AUDIT/v1pipe.py:14-24` (`impute_on_train`).

- [ ] **Step 1: Write the failing test** `tests/stage3_feature_engineering/test_bundle.py`

```python
import json
import math

import numpy as np
import pandas as pd
import pytest
from fakes import synthetic_customers

from churnguard.core.config import load_model_config
from churnguard.stages.stage3_feature_engineering.bundle import BUNDLE_FORMAT, FeatureBundle, to_model_frame
from churnguard.stages.stage3_feature_engineering.engineer import ENGINEERED_FEATURES, FeatureEngineer, FeatureSpec
from churnguard.stages.stage3_feature_engineering.imputer import RawImputer

SEC = load_model_config().section("stage3-feature_engineering")


def _train(n=400, seed=0):
    df = synthetic_customers(n=n, churners=n // 6, seed=seed)
    rng = np.random.default_rng(seed)
    df["preferred_payment_mode"] = rng.choice(["COD", "Credit Card", "Debit Card", "E wallet", "UPI"], n)
    df["preferred_login_device"] = rng.choice(["Mobile Phone", "Computer"], n)
    df["preferred_order_cat"] = rng.choice(["Grocery", "Fashion", "Mobile", "Laptop & Accessory", "Others"], n)
    df["marital_status"] = rng.choice(["Single", "Married", "Divorced"], n)
    df["complain"] = rng.integers(0, 2, n)
    df["hour_spend_on_app"] = rng.integers(0, 5, n).astype(float)
    df["number_of_address"] = rng.integers(1, 12, n)
    df.loc[rng.choice(n, 30, replace=False), "hour_spend_on_app"] = np.nan
    return df


def test_imputer_uses_train_medians_and_zero_for_coupons():
    df = _train()
    df.loc[:9, "coupon_used"] = np.nan
    imp = RawImputer.fit(df, SEC["impute_median"], SEC["impute_zero"])
    assert imp.medians["tenure_months"] == float(df["tenure_months"].median())
    out = imp.transform(df)
    assert out[SEC["impute_median"] + SEC["impute_zero"]].isna().sum().sum() == 0
    assert (out.loc[:9, "coupon_used"] == 0.0).all()
    assert RawImputer.from_dict(json.loads(json.dumps(imp.to_dict()))).medians == imp.medians


def test_model_frame_is_indexed_by_customer_id_in_mapping_order():
    frame = to_model_frame(_train())
    assert frame.index.name == "customer_id" and list(frame.columns)[-1] == "churn"
    assert "split" not in frame.columns and len(frame.columns) == 19


def test_engineer_round_trip_is_exact():
    spec = FeatureSpec.from_section(SEC)
    frame = to_model_frame(RawImputer.fit(_train(), SEC["impute_median"], SEC["impute_zero"]).transform(_train()))
    eng = FeatureEngineer(spec).fit(frame)
    again = FeatureEngineer.from_dict(spec, json.loads(json.dumps(eng.to_dict())))
    a, b = eng.transform(frame), again.transform(frame)
    assert a.equals(b) and set(ENGINEERED_FEATURES) <= set(a.columns)
    assert len(a.columns) == 32 and "churn" not in a.columns and "complain" not in a.columns


def test_bundle_has_38_inputs_and_survives_nulls():
    train = _train()
    bundle = FeatureBundle.fit(SEC, train)
    assert len(bundle.feature_names) == SEC["expected_inputs"] == 38
    raw = train.head(3).copy()
    for col in SEC["impute_median"] + SEC["impute_zero"]:
        raw[col] = math.nan
    x = bundle.transform(raw)
    assert x.shape == (3, 38) and np.isfinite(x).all()


def test_bundle_save_load_gives_identical_bytes(tmp_path):
    train = _train()
    bundle = FeatureBundle.fit(SEC, train)
    path = tmp_path / "feature_bundle.json"
    bundle.save(path)
    data = json.loads(path.read_text())
    assert data["format"] == BUNDLE_FORMAT == "churnguard.feature_bundle/2"
    assert list(data) == ["format", "spec", "imputer", "engineer", "preprocessor", "feature_names", "feature_sources",
                          "input_columns"]
    assert FeatureBundle.load(path).transform(train).tobytes() == bundle.transform(train).tobytes()
    path.write_text(json.dumps({**data, "format": "churnguard.feature_bundle/1"}))
    with pytest.raises(ValueError, match="feature_bundle/2"):
        FeatureBundle.load(path)
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/stage3_feature_engineering/test_bundle.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'churnguard.stages.stage3_feature_engineering'`.

- [ ] **Step 3: Write the modules with exactly these public interfaces**

`imputer.py`:
```python
@dataclass
class RawImputer:
    medians: dict[str, float]          # train medians, exact floats
    zero_columns: tuple[str, ...]      # filled with 0.0

    @classmethod
    def fit(cls, train: pd.DataFrame, median_columns: Sequence[str], zero_columns: Sequence[str]) -> RawImputer: ...
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:   # copy; fillna per column; other columns untouched
    def to_dict(self) -> dict:                               # {"medians": {...}, "zero_columns": [...]}
    @classmethod
    def from_dict(cls, data: dict) -> RawImputer: ...
```

`engineer.py` (the replacement for the pydantic config; every field comes from the stage 3 config section):
```python
@dataclass(frozen=True)
class FeatureSpec:
    target_encoded: dict[str, str]     # {"complain": "complain_risk", ...}
    one_hot: tuple[str, ...]
    passthrough: tuple[str, ...]
    numeric: tuple[str, ...]
    tenure_new_cutoff: float
    tenure_growing_cutoff: float
    is_new_cutoff: float
    app_bins: tuple[float, ...]
    satisfaction_dissatisfied_threshold: float

    @classmethod
    def from_section(cls, section: Mapping) -> FeatureSpec: ...
    def to_dict(self) -> dict: ...

class FeatureEngineer:          # AGENTIC/features/engineer.py:41-136 with self.cfg -> self.spec
    def __init__(self, spec: FeatureSpec) -> None: ...
    def fit(self, frame: pd.DataFrame) -> FeatureEngineer:          # returns self
    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:       # drops churn, preferred_order_cat, marital_status, complain
    def to_dict(self) -> dict: ...
    @classmethod
    def from_dict(cls, spec: FeatureSpec, data: dict) -> FeatureEngineer: ...
    complain_rates -> property: {0: rate, 1: rate} (read access for tests and fitted_transforms.json)
```

`bundle.py`:
```python
BUNDLE_FORMAT = "churnguard.feature_bundle/2"

def to_model_frame(df: pd.DataFrame) -> pd.DataFrame:
    """customer_id as the index, then INPUT_COLUMNS, then churn when present; the split column is dropped.
    This is the exact frame shape the v1 engineer was fitted on."""

class FeatureBundle:
    def __init__(self, spec: FeatureSpec, imputer: RawImputer, engineer: FeatureEngineer,
                 preprocessor: Preprocessor) -> None: ...
    @classmethod
    def fit(cls, section: Mapping, train: pd.DataFrame) -> FeatureBundle:
        """imputer.fit(train) -> engineer.fit(model frame of imputed train) -> preprocessor.fit(engineered train)."""
    def engineered(self, df: pd.DataFrame) -> pd.DataFrame:        # impute + engineer (32 columns, index customer_id)
    def transform(self, df: pd.DataFrame) -> np.ndarray:            # engineered -> preprocessor, float64 (n, 38)
    feature_names -> list[str]; feature_sources -> list[str]; input_columns -> list[str]   (bundle.py:36-55)
    def to_dict(self) -> dict:     # keys in this order: format, spec, imputer, engineer, preprocessor,
                                   # feature_names, feature_sources, input_columns
    def save(self, path: Path) -> None:      # json.dumps(indent=2), exact floats
    @classmethod
    def load(cls, path: Path) -> FeatureBundle:   # ValueError("... is not a churnguard.feature_bundle/2 file")
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/stage3_feature_engineering/test_bundle.py -v`
Expected: `5 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/churnguard/stages/stage3_feature_engineering tests/stage3_feature_engineering/test_bundle.py
git commit -q -m "feat(stage3): raw imputer, engineer, preprocessor and feature bundle format 2

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task C2: stage 3 decisions, feature dictionary, engineered feature tests

**Files:**
- Create: `src/churnguard/stages/stage3_feature_engineering/decisions.py`, `dictionary.py`, `feature_tests.py`
- Test: `tests/stage3_feature_engineering/test_decisions.py`

- [ ] **Step 1: Write the failing test** `tests/stage3_feature_engineering/test_decisions.py`

```python
import numpy as np
import pandas as pd

from churnguard.core.config import load_model_config
from churnguard.core.contract.customers import INPUT_COLUMNS
from churnguard.stages.stage3_feature_engineering.decisions import decide
from churnguard.stages.stage3_feature_engineering.dictionary import ENGINEERED_DESCRIPTIONS, feature_dictionary
from churnguard.stages.stage3_feature_engineering.engineer import ENGINEERED_FEATURES
from churnguard.stages.stage3_feature_engineering.feature_tests import engineered_feature_tests

SEC = load_model_config().section("stage3-feature_engineering")
CAT = pd.DataFrame({"feature": ["gender", "city_tier", "marital_status", "preferred_payment_mode",
                                "preferred_login_device", "preferred_order_cat", "complain"],
                    "cramers_v": [0.025, 0.067, 0.179, 0.091, 0.044, 0.202, 0.284],
                    "p_value": [0.34, 0.04, 7e-11, 0.017, 0.096, 4e-12, 2.5e-27]})
NUM = pd.DataFrame({"feature": SEC["numeric"], "cohens_d": [-1.0] * 11, "p_value": [1e-5] * 11})
DROPS = pd.DataFrame({"feature": ["order_count", "gender"], "kind": ["numeric", "categorical"]})


def test_every_input_and_engineered_feature_gets_one_decision():
    d = decide(CAT, NUM, DROPS, SEC)
    assert list(d.columns) == ["feature", "kind", "decision", "reason", "evidence"]
    assert d["feature"].tolist() == list(INPUT_COLUMNS) + ENGINEERED_FEATURES
    by = d.set_index("feature")["decision"]
    assert (by["complain"], by["gender"], by["city_tier"], by["tenure_months"], by["complain_risk"]) == (
        "target_encode", "one_hot", "passthrough", "scale", "keep_engineered")
    assert "drop candidate kept" in d.set_index("feature").loc["order_count", "reason"]


def test_a_weak_target_encoded_feature_is_flagged():
    weak = CAT.copy()
    weak.loc[weak["feature"] == "marital_status", "cramers_v"] = 0.10
    d = decide(weak, NUM, DROPS, SEC).set_index("feature")
    assert d.loc["marital_status", "decision"] == "target_encode"
    assert d.loc["marital_status", "reason"].startswith("WARN")


def test_dictionary_and_feature_tests():
    assert set(ENGINEERED_DESCRIPTIONS) == set(ENGINEERED_FEATURES)
    names = ["tenure_months", "complain_risk", "gender_Male"]
    dic = feature_dictionary(names, ["tenure_months", "complain", "gender"])
    assert dic["kind"].tolist() == ["raw_numeric", "engineered", "one_hot"] and dic["description"].str.len().min() > 0
    rng = np.random.default_rng(0)
    eng = pd.DataFrame({f: rng.normal(size=200) for f in ENGINEERED_FEATURES})
    y = pd.Series(rng.integers(0, 2, 200))
    t = engineered_feature_tests(eng, y, alpha=0.05, d_bands=[0.2, 0.5, 0.8])
    assert t["feature"].tolist() == ENGINEERED_FEATURES and {"cohens_d", "p_value", "signal"} <= set(t.columns)
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/stage3_feature_engineering/test_decisions.py -v`
Expected: FAIL with `ModuleNotFoundError ... decisions`.

- [ ] **Step 3: Write the modules**

`decisions.py`:
```python
def decide(categorical: pd.DataFrame, numeric: pd.DataFrame, drops: pd.DataFrame, section: Mapping) -> pd.DataFrame:
    """One row per INPUT_COLUMNS feature, then per ENGINEERED_FEATURES feature.
    decision: target_encode (section['target_encoded'] keys), one_hot, passthrough, scale (numeric),
    keep_engineered. reason: plain text; a target-encoded feature with V < target_encode_min_cramers_v gets a reason
    starting 'WARN: V 0.100 below 0.15; kept for v1 parity'. A drop candidate gets 'drop candidate kept: trees
    ignore weak features and v1 kept it'. evidence: 'V 0.284, p 2.5e-27' or 'd -1.01, p 1e-05' or the engineered
    feature's source columns."""
```

`dictionary.py`:
```python
ENGINEERED_DESCRIPTIONS: dict[str, str] = {
    "complain_risk": "train churn rate of the customer's complain value (target encoding)",
    "order_cat_risk": "train churn rate of the preferred order category (target encoding)",
    "marital_risk": "train churn rate of the marital status (target encoding)",
    "discount_dependency_ratio": "coupons used relative to orders (financial stress)",
    "cashback_per_order": "cashback amount per order (financial stress)",
    "order_value_declining_flag": "1 when the order amount hike from last year is low (financial stress)",
    "platform_embeddedness_score": "devices and addresses registered, combined (service dependency)",
    "is_cod_user": "1 when the preferred payment mode is cash on delivery (service dependency)",
    "address_per_tenure_ratio": "addresses per month of tenure, address count capped at the train IQR cap",
    "recency_risk_score": "days since the last order, scaled (engagement decay)",
    "order_frequency_normalized": "orders per month of tenure (engagement decay)",
    "app_engagement_tier": "hours on the app binned into tiers (engagement decay)",
    "tenure_segment": "tenure band: new, growing or loyal (contract risk)",
    "is_new_customer": "1 when tenure is below the new-customer cutoff (contract risk)",
    "silent_dissatisfaction_flag": "1 when satisfaction is low and there is no complaint (contract risk)",
    "complaint_satisfaction_interaction": "complaint times dissatisfaction (contract risk)",
    "warehouse_distance_risk": "log warehouse distance relative to the train log median (contract risk)",
}

def feature_dictionary(names: Sequence[str], sources: Sequence[str]) -> pd.DataFrame:
    """Columns feature, source, kind ('raw_numeric', 'engineered', 'one_hot', 'passthrough'), description."""
```
Check each description against the formula in `engineer.py:78-121` while porting and correct the wording where the formula says otherwise; the test only requires non-empty text for all 17.

`feature_tests.py`:
```python
def engineered_feature_tests(engineered: pd.DataFrame, y: pd.Series, *, alpha: float,
                             d_bands: Sequence[float]) -> pd.DataFrame:
    """For each ENGINEERED_FEATURES column: stage2 numeric_test (imported from stage2_eda.numeric, an earlier
    stage) -> feature, n, churn_mean, stay_mean, statistic, p_value, cohens_d, effect_band, signal."""
```
Call `numeric_test(..., skew_heavy=1.5, skew_moderate=0.8, outlier_pct=5.0)` (skew and transform are not used here).

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/stage3_feature_engineering/test_decisions.py -v`
Expected: `3 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/churnguard/stages/stage3_feature_engineering tests/stage3_feature_engineering/test_decisions.py
git commit -q -m "feat(stage3): feature decisions, dictionary and engineered feature tests

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task C3: stage 3 `stage.py`

**Files:**
- Create: `src/churnguard/stages/stage3_feature_engineering/stage.py`
- Test: `tests/stage3_feature_engineering/test_stage3.py`

- [ ] **Step 1: Write the failing test** `tests/stage3_feature_engineering/test_stage3.py`

```python
import hashlib
import json

import pandas as pd
import pytest

from churnguard.core.manifest import read_manifest
from churnguard.core.paths import REPO_ROOT
from churnguard.stages.stage3_feature_engineering.bundle import FeatureBundle

pytestmark = [pytest.mark.db, pytest.mark.data]


@pytest.fixture(scope="module")
def stage3(training_run_factory):
    result, _ = training_run_factory(3)
    return result.run_dir / "stage3-feature_engineering"


def test_fitted_values_are_the_audited_ones(stage3):
    fitted = json.loads((stage3 / "fitted_transforms.json").read_text())
    assert fitted["imputer"]["medians"] == {"tenure_months": 8.0, "warehouse_to_home": 13.0, "hour_spend_on_app": 2.0,
                                            "order_amount_hike_from_last_year": 14.0, "order_count": 1.0,
                                            "day_since_last_order": 3.0}
    assert fitted["complain_rates"] == {"0": 0.09578544061302682, "1": 0.33007334963325186}
    assert fitted["warehouse_log_median"] == 2.6390573296152584 and fitted["address_iqr_cap"] == 9.5


def test_model_inputs_keep_the_split_order_and_the_pinned_hash(stage3):
    names = json.loads((REPO_ROOT / "tests/golden/v1.0.0/feature_names.json").read_text())["feature_names"]
    fs = json.loads((stage3 / "feature_set.json").read_text())
    assert fs["names"] == names and fs["n"] == 38
    train = pd.read_parquet(stage3 / "model_inputs_train.parquet")
    assert train.shape == (1453, 40) and list(train.columns[:2]) == ["customer_id", "churn"]
    assert not train["customer_id"].is_monotonic_increasing
    x = train[names].to_numpy(dtype="float64")
    assert hashlib.sha256(x.tobytes()).hexdigest()[:16] == "81610685f4579b8a"
    m = read_manifest(stage3 / "manifest.json")
    assert m["metrics"]["x_train_sha16"] == "81610685f4579b8a"
    assert {c["name"]: c["status"] for c in m["checks"]}["x_train_hash"] == "pass"


def test_engineered_files_and_bundle_reload(stage3):
    eng = pd.read_parquet(stage3 / "engineered_val.parquet")
    assert eng.shape == (312, 34)
    bundle = FeatureBundle.load(stage3 / "feature_bundle.json")
    assert len(bundle.feature_names) == 38
    assert len(pd.read_csv(stage3 / "decisions.csv")) == 35
    assert len(pd.read_csv(stage3 / "feature_dictionary.csv")) == 38
    assert len(pd.read_csv(stage3 / "engineered_feature_tests.csv")) == 17


def test_engineered_feature_stats_are_published(stage3, settings, test_db):
    from churnguard.core.db import connect

    with connect(settings, "app", test_db) as conn:
        n = conn.execute("SELECT count(*) FROM feature_stats WHERE kind = 'engineered' AND decision = "
                         "'keep_engineered'").fetchone()[0]
    assert n == 17
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/stage3_feature_engineering/test_stage3.py -v`
Expected: FAIL: stage 3 `not built yet`.

- [ ] **Step 3: Write `src/churnguard/stages/stage3_feature_engineering/stage.py`** following this step table exactly (each row is one `with ctx.step(name) as s:` block, in this order)

| Step | Does | `s.detail` |
|---|---|---|
| `decide` | `parts = ctx.training_rows()` (split order, all three); read `stage2-eda/categorical_tests.csv`, `numeric_tests.csv`, `drop_candidates.csv` with `ctx.input_file`; `decide(...)`; write `decisions.csv` (role report) | `35 decisions: 3 target encode, 3 one hot, 1 passthrough, 11 scale, 17 engineered` |
| `impute_fit` | `RawImputer.fit(parts["train"], ...)` | `medians from train: tenure 8, warehouse 13, ...` (all six, `:g` format) |
| `engineer_fit` | `FeatureEngineer(spec).fit(to_model_frame(imputer.transform(train)))` | `complain rates 0.096 / 0.330, warehouse log median 2.639, address cap 9.5` |
| `transform` | engineered frame per split; write `engineered_{split}.parquet` = `customer_id`, `churn`, then the 32 engineered columns, in split order (role artifact) | `3 splits x 32 engineered columns` |
| `preprocess_fit` | fit the preprocessor on engineered train; build `FeatureBundle(spec, imputer, engineer, pre)`; `X_s = bundle.transform(parts[s])`; write `model_inputs_{split}.parquet` = `customer_id`, `churn`, then the 38 named columns (train is `primary=True`, role artifact) | `38 inputs (12 numeric, 17 engineered, 9 one hot)` |
| `check_inputs` | names must equal `tests/golden/v1.0.0/feature_names.json` (else StageFailed); all values finite (else StageFailed); `x_train_sha16 = sha256(X_train.tobytes())[:16]` against `pinned_x_train_sha16[<stage1 dedupe mode>]`: equal -> `ctx.check("x_train_hash", "pass", ...)`; different -> `check(..., "warn", ...)` plus `s.warn(...)` and `ctx.warn("X_train hash 1234abcd differs from the pinned 81610685: code or library change")` | `38 names = golden, all finite, X_train sha256 81610685... = pinned` |
| `test_features` | `engineered_feature_tests(engineered train, y_train, ...)` -> `engineered_feature_tests.csv`; `feature_dictionary(...)` -> `feature_dictionary.csv` | `17 engineered features tested on train` |
| `save_bundle` | `bundle.save(out("feature_bundle.json"))`; reload with `FeatureBundle.load` and require `transform(train).tobytes() == X_train.tobytes()` (else StageFailed); write `feature_set.json` = `{"names", "sources", "n", "sha256": feature_set_sha256(names)}` and `fitted_transforms.json` = `{"imputer": imputer.to_dict(), "complain_rates": {"0": r0, "1": r1}, "warehouse_log_median", "address_iqr_cap", "engineer": engineer.to_dict()}` | `feature_bundle.json reloads to identical bytes` |
| `publish` | upsert 17 `feature_stats` rows: kind `engineered`, computed_on `train`, test `mann_whitney`, effect `cohens_d`, decision `keep_engineered` (same upsert SQL shape as `stage2_eda/publish.py`; import its helper if you made one generic, else write a 20-line local function) | `feature_stats +17` |

The dedupe mode comes from `ctx.config.section("stage1-data_cleaning")["dedupe"]`. Metrics: `inputs=38`, `engineered=17`, `train_rows`, `val_rows`, `test_rows`, `x_train_sha16`, `complain_rate_0`, `complain_rate_1`. `ctx.set_next("stage4-training", ["stage3-feature_engineering/model_inputs_train.parquet", "model_inputs_val.parquet", "feature_set.json", "feature_bundle.json"])`.

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/stage3_feature_engineering -v`
Expected: `12 passed` (5 bundle, 3 decisions, 4 stage). If the X hash differs, compare the medians and complain rates first (test 1), then the train row order (section 0.3), then dtypes of `to_model_frame`.

- [ ] **Step 5: Commit**

```bash
git add src/churnguard/stages/stage3_feature_engineering/stage.py tests/stage3_feature_engineering/test_stage3.py
git commit -q -m "feat(stage3): feature engineering stage with readable and model-input parquet files

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task C4: stage 4 `policy.py` (threshold, metrics, curve, tiers, version)

**Files:**
- Create: `src/churnguard/stages/stage4_training/__init__.py` (empty), `src/churnguard/stages/stage4_training/policy.py`
- Test: `tests/stage4_training/test_policy.py`

Ports: `ThresholdChoice` + `ThresholdSelector` = `AGENTIC/training/policy.py:41-73` verbatim (best recall among thresholds meeting both the recall target and the precision floor: `recall_target_and_precision_floor`; else the best recall meeting the floor: `precision_floor_only`; else `default_0.5`). `MetricSet.compute` = `policy.py:75-101` with two cost fields (below) and `flagged`.

- [ ] **Step 1: Write the failing test** `tests/stage4_training/test_policy.py`

```python
import numpy as np
import pytest

from churnguard.stages.stage4_training.policy import (
    METRIC_KEYS,
    MetricSet,
    ThresholdSelector,
    medium_floor,
    next_version,
    threshold_curve,
)

COST = {"false_negative": 150, "false_positive": 15}
LEGACY = {"false_negative": 5, "false_positive": 1}


def _data(seed=0, n=400):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.2).astype(int)
    proba = np.clip(0.55 * y + rng.normal(0.25, 0.15, n), 0.001, 0.999)
    return y, proba


def test_threshold_meets_recall_and_precision_when_possible():
    y, p = _data()
    choice = ThresholdSelector(recall_target=0.80, precision_floor=0.60).select(y, p)
    pred = p >= choice.threshold
    recall, precision = pred[y == 1].mean(), y[pred].mean()
    assert choice.method == "recall_target_and_precision_floor"
    assert recall >= 0.80 and precision >= 0.60 and 0 < choice.threshold < 1


def test_fallback_methods():
    sel = ThresholdSelector(recall_target=0.99, precision_floor=0.95)
    y = np.array([1, 0, 0, 0, 0, 1, 1, 1])
    p = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.3, 0.2, 0.1])
    choice = sel.select(y, p)
    assert (choice.method, choice.threshold, choice.met_target) == ("precision_floor_only", 0.9, False)
    none = sel.select(np.array([0, 0, 1, 1]), np.array([0.9, 0.8, 0.2, 0.1]))
    assert (none.method, none.threshold) == ("default_0.5", 0.5)


def test_metric_set_keys_and_costs():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.1, 0.7, 0.2, 0.1, 0.1, 0.05])
    m = MetricSet.compute("val", y, p, 0.5, COST, LEGACY)
    assert list(m) == METRIC_KEYS
    assert (m["true_positives"], m["false_positives"], m["false_negatives"], m["true_negatives"]) == (2, 1, 1, 4)
    assert (m["cost_eur"], m["business_cost_score"], m["flagged"]) == (165, 6, 3)
    assert m["recall"] == pytest.approx(2 / 3) and m["precision"] == pytest.approx(2 / 3)
    assert m["n_samples"] == 8 and m["n_churned"] == 3 and m["set"] == "val"


def test_curve_and_medium_floor():
    y, p = _data()
    curve = threshold_curve(y, p)
    assert list(curve.columns) == ["threshold", "precision", "recall", "flagged"]
    assert curve["threshold"].is_monotonic_increasing
    assert medium_floor(0.25968611240386963, 0.15, 0.05) == pytest.approx(0.10968611240386963, abs=1e-15)
    assert medium_floor(0.12, 0.15, 0.05) == 0.05


def test_next_version():
    assert next_version("v2.0.0", [], tune=False) == "v2.0.0"
    assert next_version("v2.0.0", ["v2.0.0"], tune=False) == "v2.0.0"
    assert next_version("v2.0.0", ["v2.0.0"], tune=True) == "v2.1.0"
    assert next_version("v2.0.0", ["v2.0.0", "v2.1.0", "v1.0.0"], tune=True) == "v2.2.0"
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/stage4_training/test_policy.py -v`
Expected: FAIL with `ModuleNotFoundError ... stage4_training`.

- [ ] **Step 3: Write `policy.py` with exactly this public interface**

```python
METRIC_KEYS = ["set", "n_samples", "n_churned", "auc_roc", "pr_auc", "brier_score", "threshold", "recall",
               "precision", "f1", "true_positives", "false_positives", "true_negatives", "false_negatives",
               "cost_eur", "business_cost_score", "flagged"]

@dataclass(frozen=True)
class ThresholdChoice:            # policy.py:41-46
    threshold: float
    recall: float
    met_target: bool
    method: str                   # recall_target_and_precision_floor | precision_floor_only | default_0.5

class ThresholdSelector:          # policy.py:48-73; constructor takes the two numbers instead of a pydantic config
    def __init__(self, recall_target: float, precision_floor: float) -> None: ...
    def select(self, y: np.ndarray, proba: np.ndarray) -> ThresholdChoice: ...

class MetricSet:                  # policy.py:75-101
    @staticmethod
    def compute(name: str, y: np.ndarray, proba: np.ndarray, threshold: float, cost: Mapping,
                legacy_cost: Mapping) -> dict:
        """Keys in METRIC_KEYS order. auc_roc roc_auc_score, pr_auc average_precision_score, brier_score
        brier_score_loss, prediction = proba >= threshold. cost_eur = FN*150 + FP*15 (int);
        business_cost_score = FN*5 + FP*1 (int, v1's field); flagged = TP + FP. Floats as Python floats."""

def threshold_curve(y: np.ndarray, proba: np.ndarray) -> pd.DataFrame:
    """precision_recall_curve; one row per threshold, ascending; flagged = count(proba >= threshold)."""

def medium_floor(threshold: float, offset: float, minimum: float) -> float:
    return max(threshold - offset, minimum)

def next_version(base: str, registered: Sequence[str], *, tune: bool) -> str:
    """Frozen run: base. Tune: same major as base, minor = 1 + the highest registered minor of that major
    (base's minor when nothing is registered), patch 0."""
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/stage4_training/test_policy.py -v`
Expected: `5 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/churnguard/stages/stage4_training tests/stage4_training/test_policy.py
git commit -q -m "feat(stage4): threshold policy, metric set, curve and versioning

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task C5: stage 4 `explain.py` (global SHAP) and `reference.py` (drift reference profile)

**Files:**
- Create: `src/churnguard/stages/stage4_training/explain.py`, `src/churnguard/stages/stage4_training/reference.py`
- Test: `tests/stage4_training/test_explain_reference.py`

Ports:
- `global_importance`: `AGENTIC/explain/reasons.py:162-178` (`pred_contribs=True` on a DMatrix, bias column dropped, mean absolute contribution over a sample of 500 train rows). Use `np.random.RandomState(seed).choice(n, sample, replace=False)`; it draws the same rows as the original `np.random.seed(seed); np.random.choice(...)` without touching global state. No `shap` package.
- `ReferenceProfile`: `AGENTIC/drift/psi.py:35-85`, changed: drop NaN before computing edges and shares, add `null_share` per column, add the score column `__score__`.

- [ ] **Step 1: Write the failing test** `tests/stage4_training/test_explain_reference.py`

```python
import json

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from churnguard.stages.stage4_training.explain import global_importance
from churnguard.stages.stage4_training.reference import PROFILE_FORMAT, ReferenceProfile


def _model():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(800, 4))
    y = (x[:, 0] + 0.3 * x[:, 1] > 0).astype(int)
    model = xgb.XGBClassifier(n_estimators=20, max_depth=3, random_state=42, n_jobs=1).fit(x, y)
    return model, x


def test_global_importance_matches_pred_contribs_on_the_same_sample():
    model, x = _model()
    imp = global_importance(model.get_booster(), x, ["a", "b", "c", "d"], sample=500, seed=42)
    idx = np.random.RandomState(42).choice(800, 500, replace=False)
    contrib = model.get_booster().predict(xgb.DMatrix(x[idx], feature_names=["a", "b", "c", "d"]),
                                          pred_contribs=True)[:, :-1]
    expected = np.abs(contrib).mean(axis=0)
    assert list(imp) == sorted(imp, key=imp.get, reverse=True)
    assert imp["a"] == pytest.approx(float(expected[0]), abs=1e-12)
    assert list(imp)[0] == "a"
    assert global_importance(model.get_booster(), x[:100], ["a", "b", "c", "d"], sample=500, seed=42)


def test_reference_profile_ignores_nulls_and_records_their_share():
    df = pd.DataFrame({"tenure_months": [1.0, 2.0, np.nan, 4.0, 5.0, np.nan], "gender": ["M", "F", "M", "M", "F", "M"]})
    prof = ReferenceProfile.fit(df, numeric=["tenure_months"], categorical=["gender"], bins=2,
                                scores=np.array([0.1, 0.2, 0.9]))
    col = prof.columns["tenure_months"]
    assert col["null_share"] == pytest.approx(2 / 6) and abs(sum(col["shares"]) - 1.0) < 1e-12
    assert prof.columns["gender"]["shares"] == {"F": pytest.approx(1 / 3), "M": pytest.approx(2 / 3)}
    assert "__score__" in prof.columns and prof.n_rows == 6


def test_reference_profile_round_trip(tmp_path):
    df = pd.DataFrame({"x": np.arange(20, dtype=float), "c": ["a", "b"] * 10})
    prof = ReferenceProfile.fit(df, numeric=["x"], categorical=["c"], bins=4, scores=np.linspace(0, 1, 20))
    path = tmp_path / "reference_profile.json"
    prof.save(path)
    data = json.loads(path.read_text())
    assert data["format"] == PROFILE_FORMAT == "churnguard.reference_profile/1"
    assert ReferenceProfile.load(path).to_dict() == prof.to_dict()
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/stage4_training/test_explain_reference.py -v`
Expected: FAIL with `ModuleNotFoundError ... explain`.

- [ ] **Step 3: Write the two modules with exactly these public interfaces**

```python
# explain.py
def global_importance(booster: xgb.Booster, x_train: np.ndarray, feature_names: Sequence[str], *, sample: int = 500,
                      seed: int = 42) -> dict[str, float]:
    """Mean |SHAP| per feature over min(sample, n) train rows (all rows when n <= sample), sorted descending."""

def shap_summary(importance: Mapping[str, float], *, sample: int, seed: int, top: int = 10) -> dict:
    """{'method': 'xgboost pred_contribs (TreeSHAP)', 'sample': 500, 'seed': 42, 'importance': {...},
    'top': [{'feature', 'mean_abs_shap'} x top]}"""

# reference.py
PROFILE_FORMAT = "churnguard.reference_profile/1"

class ReferenceProfile:
    def __init__(self, columns: dict, n_rows: int) -> None: ...
    @classmethod
    def fit(cls, df: pd.DataFrame, *, numeric: Sequence[str], categorical: Sequence[str], bins: int,
            scores: np.ndarray | None = None) -> ReferenceProfile:
        """Numeric: quantile inner edges on non-null values (psi.py:45-63), 'shares' list, 'null_share'.
        Categorical: 'shares' {level as str: share} on non-null values, 'null_share'.
        scores: the column '__score__' (numeric, same binning)."""
    def to_dict(self) -> dict:        # {'format', 'n_rows', 'columns'}
    def save(self, path: Path) -> None: ...
    @classmethod
    def load(cls, path: Path) -> ReferenceProfile: ...
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/stage4_training/test_explain_reference.py -v`
Expected: `3 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/churnguard/stages/stage4_training tests/stage4_training/test_explain_reference.py
git commit -q -m "feat(stage4): global SHAP importance and drift reference profile

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task C6: stage 4 `tune.py` (optional Optuna re-tune)

Port of `V1:src/ml/training/trainer.py:69-213` (`OptunaTuner`): `TPESampler(seed)`, `MedianPruner(n_startup_trials, n_warmup_steps)`, `StratifiedKFold(n_folds, shuffle=True, random_state=seed)`; objective = mean recall at `predict()` over folds, a fold scores 0 when its precision is below the floor, `trial.report` after each fold and prune. Changed: the feature bundle is refit on each fold's train rows (no leak from the fold's val rows), and the space comes from config.

**Files:**
- Create: `src/churnguard/stages/stage4_training/tune.py`
- Test: `tests/stage4_training/test_tune.py`

- [ ] **Step 1: Write the failing test** `tests/stage4_training/test_tune.py`

```python
import numpy as np
from fakes import synthetic_customers

from churnguard.core.config import load_model_config
from churnguard.stages.stage4_training.tune import tune_hyperparameters

CFG = load_model_config()


def test_two_trials_are_deterministic_and_inside_the_space():
    train = synthetic_customers(n=300, churners=60, seed=3)
    rng = np.random.default_rng(3)
    train["preferred_payment_mode"] = rng.choice(["COD", "Credit Card", "Debit Card", "E wallet", "UPI"], 300)
    tune = {**CFG.section("stage4-training")["tune"], "n_trials": 2, "n_folds": 2}
    fixed = {"random_state": 42, "eval_metric": "logloss"}
    a = tune_hyperparameters(train, CFG.section("stage3-feature_engineering"), tune, fixed, n_jobs=1)
    b = tune_hyperparameters(train, CFG.section("stage3-feature_engineering"), tune, fixed, n_jobs=1)
    assert a == b
    assert set(a["params"]) == set(tune["space"]) | set(fixed)
    for name, spec in tune["space"].items():
        assert spec["low"] <= a["params"][name] <= spec["high"]
    assert a["n_trials"] == 2 and 0.0 <= a["best_value"] <= 1.0
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/stage4_training/test_tune.py -v`
Expected: FAIL with `ModuleNotFoundError ... tune`.

- [ ] **Step 3: Write `tune.py` with exactly this public interface**

```python
def tune_hyperparameters(train: pd.DataFrame, feature_section: Mapping, tune: Mapping, fixed: Mapping, *,
                         n_jobs: int) -> dict:
    """train = the raw train split in split order (customer_id, inputs, churn).
    Returns {'params': best space params + fixed, 'best_value', 'n_trials', 'n_pruned', 'trials':
    [{'number', 'value', 'state', 'params'}]}. Each fold: FeatureBundle.fit(feature_section, fold_train),
    X = bundle.transform(...), scale_pos_weight from the fold's labels. Optuna logging set to WARNING."""
```

- [ ] **Step 4: Run the test**

Run: `uv run pytest tests/stage4_training/test_tune.py -v`
Expected: `1 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/churnguard/stages/stage4_training/tune.py tests/stage4_training/test_tune.py
git commit -q -m "feat(stage4): optional Optuna re-tune with the bundle refit per fold

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task C7: stage 4 `tracking.py` (MLflow client wrapper)

**Files:**
- Create: `src/churnguard/stages/stage4_training/tracking.py`
- Test: `tests/stage4_training/test_tracking.py`

- [ ] **Step 1: Write the failing test** `tests/stage4_training/test_tracking.py`

```python
import time

import pytest

from churnguard.stages.stage4_training.tracking import MlflowTracker


def test_an_unreachable_server_is_reported_fast():
    tracker = MlflowTracker("http://127.0.0.1:9", "churnguard-test", timeout_s=1.0)
    t0 = time.monotonic()
    assert tracker.healthy() is False
    assert time.monotonic() - t0 < 3


@pytest.mark.mlflow
def test_log_training_creates_a_run(tmp_path):
    from mlflow.tracking import MlflowClient

    artifact = tmp_path / "thresholds.json"
    artifact.write_text('{"decision_threshold": 0.26}')
    tracker = MlflowTracker("http://127.0.0.1:5000", "churnguard-test", timeout_s=5.0)
    assert tracker.healthy()
    run_id = tracker.log_training(run_name="test", params={"max_depth": 7}, metrics={"val_auc": 0.93},
                                  tags={"run_kind": "training"}, artifacts=[artifact])
    tracker.log_to_existing(run_id, {"test_auc": 0.91})
    run = MlflowClient("http://127.0.0.1:5000").get_run(run_id)
    assert run.data.params["max_depth"] == "7" and run.data.metrics["test_auc"] == 0.91
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/stage4_training/test_tracking.py -v`
Expected: FAIL with `ModuleNotFoundError ... tracking`.

- [ ] **Step 3: Write `tracking.py`**

```python
"""MLflow logging for stage 4 (training run) and stage 5 (test metrics on the same MLflow run).

The server's backend store is schema `mlflow` in the project Postgres; artifacts are served by the server
(`--serve-artifacts`), so the client needs only the tracking URI. No retries: an unreachable server is a WARN.
"""

from __future__ import annotations

import os
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path


class MlflowTracker:
    def __init__(self, uri: str, experiment: str, timeout_s: float = 3.0) -> None:
        self.uri = uri.rstrip("/")
        self.experiment = experiment
        self.timeout_s = timeout_s

    def healthy(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.uri}/health", timeout=self.timeout_s) as resp:
                return resp.status == 200
        except OSError:
            return False

    def _mlflow(self):
        os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"] = "0"
        os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] = str(int(max(1, self.timeout_s)))
        import mlflow

        mlflow.set_tracking_uri(self.uri)
        mlflow.set_experiment(self.experiment)
        return mlflow

    def log_training(self, *, run_name: str, params: Mapping, metrics: Mapping[str, float], tags: Mapping[str, str],
                     artifacts: Sequence[Path]) -> str:
        mlflow = self._mlflow()
        with mlflow.start_run(run_name=run_name, tags=dict(tags)) as run:
            mlflow.log_params({k: v for k, v in params.items()})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
            for path in artifacts:
                mlflow.log_artifact(str(path))
            return run.info.run_id

    def log_to_existing(self, run_id: str, metrics: Mapping[str, float], artifacts: Sequence[Path] = ()) -> None:
        mlflow = self._mlflow()
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
            for path in artifacts:
                mlflow.log_artifact(str(path))
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/stage4_training/test_tracking.py -v`
Expected: `2 passed` with `make up`; `1 passed, 1 skipped` without MLflow.

- [ ] **Step 5: Commit**

```bash
git add src/churnguard/stages/stage4_training/tracking.py tests/stage4_training/test_tracking.py
git commit -q -m "feat(stage4): MLflow tracker with a fast health check

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---
### Task C8: stage 4 `stage.py`

**Files:**
- Create: `src/churnguard/stages/stage4_training/stage.py`
- Test: `tests/stage4_training/test_stage4.py`

- [ ] **Step 1: Write the failing test** `tests/stage4_training/test_stage4.py`

```python
import json

import pandas as pd
import pytest

from churnguard.core.manifest import read_manifest

pytestmark = [pytest.mark.db, pytest.mark.data]
TOL = 1e-12


@pytest.fixture(scope="module")
def stage4(training_run_factory):
    result, text = training_run_factory(4)
    return result.run_dir / "stage4-training", text


def test_threshold_and_params(stage4):
    folder, _ = stage4
    t = json.loads((folder / "thresholds.json").read_text())
    assert t["decision_threshold"] == pytest.approx(0.25968611240386963, abs=TOL)
    assert t["method"] == "recall_target_and_precision_floor"
    assert t["medium_floor"] == pytest.approx(0.10968611240386963, abs=TOL)
    p = json.loads((folder / "params.json").read_text())
    assert p["source"] == "frozen" and p["params"]["max_depth"] == 7
    assert p["params"]["scale_pos_weight"] == pytest.approx(5.182978723404255, abs=TOL)


def test_val_metrics(stage4):
    m = json.loads((stage4[0] / "train_val_metrics.json").read_text())
    assert m["train_auc"] == pytest.approx(0.9990077909373581, abs=1e-10)
    v = m["val"]
    assert v["auc_roc"] == pytest.approx(0.9355420329051161, abs=1e-10)
    assert (v["recall"], v["precision"]) == (pytest.approx(0.8823529411764706), pytest.approx(0.6))
    assert v["pr_auc"] == pytest.approx(0.7980414745875145, abs=1e-10)
    assert v["brier_score"] == pytest.approx(0.0675040136981669, abs=1e-10)
    assert (v["true_positives"], v["false_positives"], v["false_negatives"], v["true_negatives"]) == (45, 30, 6, 231)
    assert (v["flagged"], v["cost_eur"], v["business_cost_score"]) == (75, 1350, 60)
    s = m["val_scoreable"]
    assert (s["n_samples"], s["n_churned"], s["flagged"]) == (263, 25, 35)
    assert s["auc_roc"] == pytest.approx(0.914453781512605, abs=1e-10) and s["recall"] == pytest.approx(0.76)
    assert s["precision"] == pytest.approx(0.5428571428571428, abs=1e-12)


def test_shap_reference_predictions(stage4):
    folder, _ = stage4
    top = json.loads((folder / "shap_summary.json").read_text())["top"][:3]
    assert [(t["feature"], round(t["mean_abs_shap"], 3)) for t in top] == [
        ("tenure_months", 0.897), ("complain_risk", 0.521), ("address_per_tenure_ratio", 0.485)]
    ref = json.loads((folder / "reference_profile.json").read_text())
    assert "__score__" in ref["columns"] and ref["n_rows"] == 1453
    preds = pd.read_parquet(folder / "val_predictions.parquet")
    assert list(preds.columns) == ["customer_id", "churn", "probability", "flagged", "scoreable"]
    assert len(preds) == 312 and int(preds["scoreable"].sum()) == 263


def test_manifest_mlflow_off_and_version(stage4):
    folder, text = stage4
    m = read_manifest(folder / "manifest.json")
    assert m["model_version"] == "v2.0.0" and m["status"] == "completed"
    assert json.loads((folder / "mlflow_run.json").read_text())["status"] == "skipped"
    assert next(s for s in m["steps"] if s["name"] == "mlflow_log")["status"] == "skipped"
    assert (folder / "model.ubj").stat().st_size > 10_000
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/stage4_training/test_stage4.py -v`
Expected: FAIL: stage 4 `not built yet`.

- [ ] **Step 3: Write `src/churnguard/stages/stage4_training/stage.py`** following this step table exactly

| Step | Does | `s.detail` |
|---|---|---|
| `scale_pos_weight` | read `model_inputs_train.parquet`, `model_inputs_val.parquet`, `feature_set.json` with `ctx.input_file("stage3-feature_engineering", ...)`; `X = np.ascontiguousarray(df[names].to_numpy("float64"))`, `y = df["churn"].to_numpy(int)`; `spw = (y==0).sum() / (y==1).sum()` as float | `5.18 (1,218 stay / 235 churn)` |
| `hyperparameters` | version: with `ctx.connect()` read `SELECT version FROM model_versions`, then `next_version(section["version"], registered, tune=ctx.options.tune)`; set `ctx.manifest.model_version`. Params: frozen `section["hyperparameters"]`, or with `--tune` `tune_hyperparameters(raw train from ctx.training_rows(("train", "val"))["train"], stage 3 section, section["tune"], {"random_state": 42, "eval_metric": "logloss"}, n_jobs=section["n_jobs"])["params"]`; add `scale_pos_weight`. Write `params.json` = `{"source": "frozen" or "optuna", "version", "params", "tuning": null or the tune result}` | `frozen v1 params (max_depth 7, 222 trees), version v2.0.0` |
| `fit` | `xgb.XGBClassifier(**params, n_jobs=section["n_jobs"]).fit(X_train, y_train)`; `model.save_model(str(out("model.ubj")))` (role artifact, `primary=True`) | `222 trees, model.ubj sha256 xxxx...` |
| `predict` | `p_train`, `p_val` with `predict_proba(...)[:, 1]` | `train AUC 0.9990, val AUC 0.9355` |
| `threshold` | `ThresholdSelector(**section["threshold"]).select(y_val, p_val)`; method `default_0.5` -> StageFailed(`no threshold reaches the precision floor 0.60 on val`) (the DB allows only the two real methods); `precision_floor_only` -> `s.warn(...)` | `0.2597 (recall_target_and_precision_floor)` |
| `threshold_curve` | `threshold_curve(y_val, p_val)` -> `threshold_curve.csv` (report) | `N thresholds on val` |
| `medium_floor` | `medium_floor(t, tiers.medium_offset, tiers.medium_floor_min)`; write `thresholds.json` = `{"decision_threshold", "method", "medium_floor", "recall_target", "precision_floor", "tiers": {"high": ">= decision_threshold", "medium": ">= medium_floor", "low": "below medium_floor"}}` (artifact) | `0.1097` |
| `val_metrics` | `MetricSet.compute("val", ...)` and `("val_scoreable", ...)` on the rows where `scoreable_mask(raw val)` (raw val from `ctx.training_rows`; same split order as the parquet: assert the customer_id lists are equal, else StageFailed); `train_val_metrics.json` = `{"train_auc", "auc_gap", "val", "val_scoreable"}`; `val_predictions.parquet` = customer_id, churn, probability, flagged (`p >= t`), scoreable | `val AUC 0.936, recall 0.882, precision 0.600` |
| `shap_global` | `global_importance(model.get_booster(), X_train, names, **section["shap"])` -> `shap_summary.json` via `shap_summary(...)` (artifact) | `top: tenure_months 0.897, complain_risk 0.521, address_per_tenure_ratio 0.485` |
| `reference_profile` | `ReferenceProfile.fit(raw train, numeric=mapping numeric + integer, categorical=mapping text, bins=section["reference"]["bins"], scores=p_val[scoreable])` -> `reference_profile.json` (artifact) | `18 columns + __score__ (263 val rows)` |
| `mlflow_log` | `--no-mlflow`: `s.skip("MLflow off (--no-mlflow)")`, `mlflow_run.json` = `{"status": "skipped"}`. Else `MlflowTracker(ctx.settings.mlflow_uri, section["mlflow"]["experiment"])`: not healthy -> `s.warn(...)`, `ctx.warn("MLflow not reachable at http://127.0.0.1:5000: run not logged")`, `{"status": "not logged", "reason": ...}`; healthy -> `log_training(run_name=ctx.run.run_id, params, metrics={val_auc, val_recall, val_precision, train_auc, threshold}, tags={"run_id", "batch_run_id", "version", "git_sha"}, artifacts=[model.ubj, thresholds.json, shap_summary.json, params.json])` -> `{"status": "logged", "run_id", "experiment", "uri"}` | `logged run 1a2b3c4d` / `skipped` / `not logged` |

Metrics: `scale_pos_weight`, `threshold`, `medium_floor`, `train_auc`, `val_auc`, `val_recall`, `val_precision`, `val_pr_auc`, `val_brier`, `auc_gap`, `n_trees`. `ctx.set_next("stage5-evaluation_registry", ["stage4-training/ (all files)", "model_inputs_test.parquet"])`.

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/stage4_training -v`
Expected: `15 passed` (5 policy, 3 explain/reference, 1 tune, 2 tracking, 4 stage) with `make up`. If the threshold is 0.2878 the train rows were sorted somewhere (section 0.3).

- [ ] **Step 5: Commit**

```bash
git add src/churnguard/stages/stage4_training/stage.py tests/stage4_training/test_stage4.py
git commit -q -m "feat(stage4): training stage with cost threshold, SHAP, reference profile and MLflow

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task C9: stage 5 gates, evaluation, golden comparison, model card

**Files:**
- Create: `src/churnguard/stages/stage5_evaluation_registry/__init__.py` (empty), `gates.py`, `evaluate.py`, `golden.py`, `model_card.py`
- Test: `tests/stage5_evaluation_registry/test_gates_golden.py`

Ports: `evaluate_gates` = `AGENTIC/training/policy.py:103-147` (GateResult, GateEvaluator) with the gap check moved out of the gates into `warn_checks`.

- [ ] **Step 1: Write the failing test** `tests/stage5_evaluation_registry/test_gates_golden.py`

```python
import json

import numpy as np
import pandas as pd
import pytest

from churnguard.stages.stage5_evaluation_registry.evaluate import cost_report, fairness_table
from churnguard.stages.stage5_evaluation_registry.gates import evaluate_gates
from churnguard.stages.stage5_evaluation_registry.golden import GoldenMismatch, compare_golden, golden_block
from churnguard.stages.stage5_evaluation_registry.model_card import render_model_card

GATES = {"auc_roc_gte": 0.85, "recall_gte": 0.80, "precision_gte": 0.60}
VAL = {"auc_roc": 0.9355420329051161, "recall": 0.8823529411764706, "precision": 0.6}


def test_gates_pass_and_the_gap_is_only_a_warning():
    r = evaluate_gates(VAL, train_auc=0.9990077909373581, gates=GATES, warn_checks={"train_val_auc_gap_lt": 0.05})
    assert r["passed"] is True and [g["name"] for g in r["gates"]] == ["auc_roc", "recall", "precision"]
    assert r["warnings"] == [{"name": "train_val_auc_gap", "value": pytest.approx(0.0634657580322420, abs=1e-12),
                              "limit": 0.05, "message": "train-val AUC gap 0.063 >= 0.05 (a WARN, not a gate)"}]
    failed = evaluate_gates({**VAL, "precision": 0.59}, train_auc=0.96, gates=GATES,
                            warn_checks={"train_val_auc_gap_lt": 0.05})
    assert failed["passed"] is False and failed["warnings"] == []


def test_cost_and_fairness():
    blocks = {"val": {"cost_eur": 1350, "business_cost_score": 60, "n_churned": 51},
              "test": {"cost_eur": 1995, "business_cost_score": 83, "n_churned": 50}}
    c = cost_report(blocks, false_negative_eur=150)
    assert c.set_index("split").loc["test", ["cost_eur", "nobody_flagged_eur"]].tolist() == [1995, 7500]
    frame = pd.DataFrame({"gender": ["Male", "Male", "Female", "Female"], "churn": [1, 0, 1, 0],
                          "flagged": [True, True, False, True]})
    f = fairness_table(frame, ["gender"])
    assert list(f.columns) == ["group", "level", "n", "churned", "flagged", "recall", "precision"]
    assert f.set_index("level").loc["Male", ["recall", "precision"]].tolist() == [1.0, 0.5]


def test_golden_compare(tmp_path):
    golden = {"version": "v9.0.0", "threshold": 0.25, "val": {"auc_roc": 0.9, "recall": 0.8, "precision": 0.6,
                                                            "set": "val"},
              "test": {"auc_roc": 0.91, "recall": 0.8, "precision": 0.55}}
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(golden))
    ours = {"threshold": 0.25, "val": {"auc_roc": 0.9, "recall": 0.8, "precision": 0.6, "flagged": 3},
            "test": {"auc_roc": 0.91 + 1e-12, "recall": 0.8, "precision": 0.55}}
    assert compare_golden(ours, path, abs_tol=1e-8)["compared"] == 7
    with pytest.raises(GoldenMismatch, match="2 metrics differ from"):
        compare_golden({**ours, "threshold": 0.3, "test": {**ours["test"], "recall": 0.7}}, path, abs_tol=1e-8)
    block = golden_block("v9.0.0", "xgboost", 0.25, ours["val"], ours["test"], {"passed": True})
    assert list(block) == ["version", "algorithm", "threshold", "val", "test", "gates"]


def test_model_card_has_no_em_dash_and_names_the_leak():
    text = render_model_card(version="v2.0.0", run_id="r1", metrics={"val": VAL, "test": VAL}, threshold=0.26,
                             medium_floor=0.11, leak="3,553 copies removed, 2,077 customers kept",
                             attribution="Dataset: ...", top_features=["tenure_months"], stage="staging")
    assert text.startswith("# ChurnGuard model v2.0.0") and "3,553 copies removed" in text and "\u2014" not in text
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/stage5_evaluation_registry/test_gates_golden.py -v`
Expected: FAIL with `ModuleNotFoundError ... stage5_evaluation_registry`.

- [ ] **Step 3: Write the modules with exactly these public interfaces**

```python
# gates.py
def evaluate_gates(val: Mapping, *, train_auc: float, gates: Mapping, warn_checks: Mapping) -> dict:
    """{'passed': bool, 'gates': [{'name', 'value', 'limit', 'passed'}] for auc_roc, recall, precision (>=),
    'warnings': [{'name': 'train_val_auc_gap', 'value', 'limit', 'message'}] when gap >= limit}.
    Message format: f'train-val AUC gap {gap:.3f} >= {limit} (a WARN, not a gate)'."""

# evaluate.py
def cost_report(blocks: Mapping[str, Mapping], *, false_negative_eur: float) -> pd.DataFrame:
    """Rows val, test: split, cost_eur, nobody_flagged_eur (n_churned * FN cost), reduction_pct (2 decimals),
    business_cost_score."""
def fairness_table(frame: pd.DataFrame, groups: Sequence[str]) -> pd.DataFrame:
    """frame: test rows with the group columns, churn, flagged. One row per group level (groups in order, levels
    sorted): group, level, n, churned, flagged, recall (TP / churned), precision (TP / flagged, 0 when none)."""

# golden.py
class GoldenMismatch(AssertionError): ...
def golden_block(version: str, algorithm: str, threshold: float, val: Mapping, test: Mapping, gates: Mapping) -> dict:
    """The golden metrics.json shape: version, algorithm, threshold, val, test, gates (v1 file shape)."""
def compare_golden(ours: Mapping, golden_path: Path, *, abs_tol: float) -> dict:
    """Compares 'threshold' and every numeric key present in both val blocks and both test blocks (bools and
    strings skipped). Returns {'status': 'match', 'golden': path, 'compared': n, 'diffs': []}; raises
    GoldenMismatch(f'{n} metrics differ from {golden_dir_relative}: key ours != golden, ...') otherwise."""

# model_card.py
def render_model_card(*, version: str, run_id: str, metrics: Mapping, threshold: float, medium_floor: float,
                      leak: str, attribution: str, top_features: Sequence[str], stage: str) -> str:
    """Markdown: title '# ChurnGuard model vX.Y.Z', stage, run, data (attribution + leak), threshold and tiers,
    val and test tables (AUC, recall, precision, PR AUC, Brier, flagged, cost), top features, limits
    (cost figures are an assumption: 150 EUR per missed churner, 15 EUR per offer)."""
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/stage5_evaluation_registry/test_gates_golden.py -v`
Expected: `4 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/churnguard/stages/stage5_evaluation_registry tests/stage5_evaluation_registry/test_gates_golden.py
git commit -q -m "feat(stage5): gates, cost and fairness tables, golden comparison, model card

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task C10: stage 5 `registry.py` and `stage.py`

**Files:**
- Create: `src/churnguard/stages/stage5_evaluation_registry/registry.py`, `.../stage.py`
- Test: `tests/stage5_evaluation_registry/test_registry.py`, `tests/stage5_evaluation_registry/test_stage5.py`

- [ ] **Step 1: Write the failing unit test** `tests/stage5_evaluation_registry/test_registry.py`

```python
import json

import pytest

from churnguard.stages.stage5_evaluation_registry.registry import (
    REGISTRY_FILES,
    RegistryError,
    finalize_staging,
    stage_files,
)


def _sources(tmp_path):
    src = {}
    for name in REGISTRY_FILES[:-1]:
        p = tmp_path / "src" / name
        p.parent.mkdir(exist_ok=True)
        p.write_text(name)
        src[name] = p
    return src


def test_stage_files_copies_and_writes_the_registry_manifest(tmp_path):
    staging = stage_files(_sources(tmp_path), tmp_path / "registry", "v2.0.0", "abcd1234", {"run_id": "r1"})
    assert sorted(p.name for p in staging.iterdir()) == sorted(REGISTRY_FILES)
    manifest = json.loads((staging / "manifest.json").read_text())
    assert manifest["format"] == "churnguard.registry_manifest/1" and len(manifest["files"]) == 6


def test_finalize_renames_and_refuses_an_existing_folder(tmp_path):
    reg = tmp_path / "registry"
    staging = stage_files(_sources(tmp_path), reg, "v2.0.0", "abcd1234", {})
    final = finalize_staging(staging, reg, "v2.0.0")
    assert final == reg / "v2.0.0" and final.is_dir() and not staging.exists()
    staging2 = stage_files(_sources(tmp_path), reg, "v2.0.0", "ef567890", {})
    with pytest.raises(RegistryError, match="already exists"):
        finalize_staging(staging2, reg, "v2.0.0")


def test_a_tampered_source_is_refused(tmp_path):
    src = _sources(tmp_path)
    expected = {name: "0" * 64 for name in src}
    with pytest.raises(RegistryError, match="sha256"):
        stage_files(src, tmp_path / "registry", "v2.0.0", "abcd1234", {}, expected_sha256=expected)
```

- [ ] **Step 2: Write the failing integration test** `tests/stage5_evaluation_registry/test_stage5.py`

```python
import io
import json

import pandas as pd
import pytest

from churnguard.core.manifest import read_manifest
from churnguard.core.paths import Paths
from churnguard.core.runner import RunOptions, run_training

pytestmark = [pytest.mark.db, pytest.mark.data]
TOL = 1e-10


@pytest.fixture(scope="module")
def stage5(training_run_factory):
    result, text = training_run_factory(5)
    return result, result.run_dir / "stage5-evaluation_registry", text


def test_test_metrics_once(stage5):
    result, folder, _ = stage5
    t = json.loads((folder / "test_metrics.json").read_text())["test"]
    assert t["auc_roc"] == pytest.approx(0.914351145038168, abs=TOL)
    assert (t["recall"], t["precision"]) == (pytest.approx(0.8), pytest.approx(0.547945205479452, abs=1e-12))
    assert t["pr_auc"] == pytest.approx(0.7456866383725225, abs=TOL)
    assert t["brier_score"] == pytest.approx(0.07099301030835858, abs=TOL)
    assert (t["true_positives"], t["false_positives"], t["false_negatives"], t["true_negatives"]) == (40, 33, 10, 229)
    assert (t["flagged"], t["cost_eur"], t["business_cost_score"]) == (73, 1995, 83)
    s = json.loads((folder / "test_metrics.json").read_text())["test_scoreable"]
    assert (s["n_samples"], s["n_churned"], s["flagged"], s["recall"], s["precision"]) == (262, 25, 36, 0.72, 0.5)
    assert s["auc_roc"] == pytest.approx(0.9083544303797468, abs=TOL)
    cost = pd.read_csv(folder / "cost_report.csv").set_index("split")
    assert cost.loc["test", "nobody_flagged_eur"] == 7500


def test_fairness(stage5):
    f = pd.read_csv(stage5[1] / "fairness.csv").set_index("level")
    expected = {"Female": (128, 0.75, 0.5172), "Male": (184, 0.8333, 0.5682), "Divorced": (64, 0.7692, 0.625),
                "Married": (169, 0.8421, 0.4848), "Single": (79, 0.7778, 0.5833)}
    for level, (n, recall, precision) in expected.items():
        assert f.loc[level, "n"] == n
        assert round(f.loc[level, "recall"], 4) == recall and round(f.loc[level, "precision"], 4) == precision


def test_registered_as_staging_with_a_warn(stage5, settings, test_db):
    result, folder, text = stage5
    m = read_manifest(folder / "manifest.json")
    assert (result.exit_code, m["level"]) == (0, "warn")
    assert m["warnings"][0].startswith("train-val AUC gap 0.063")
    gates = json.loads((folder / "gate_results.json").read_text())
    assert gates["passed"] is True
    assert json.loads((folder / "golden_check.json").read_text())["status"] in ("match", "no_golden")
    final = result.run_dir.parents[1] / "models" / "registry" / "v2.0.0"
    from churnguard.core.db import connect

    with connect(settings, "app", test_db) as conn:
        row = conn.execute("SELECT stage::text, gates_passed, artifact_dir, trained_by_run_id::text, "
                           "decision_threshold FROM model_versions WHERE version = 'v2.0.0'").fetchone()
        events = conn.execute("SELECT count(*) FROM pipeline_events WHERE step = 'registry'").fetchone()[0]
    assert row[:3] == ("staging", True, "models/registry/v2.0.0/") and row[4] == pytest.approx(0.25968611240386963)
    assert events >= 1
    if final.exists():  # the first stage-5 run of the session copied the files
        assert sorted(p.name for p in final.iterdir()) == sorted(
            ["model.ubj", "feature_bundle.json", "reference_profile.json", "thresholds.json", "metrics.json",
             "shap_summary.json", "manifest.json"])
    assert "  status  WARN" in text and "model_versions" in text


def test_a_second_run_reports_the_same_model(stage5, settings, tmp_path):
    out = io.StringIO()
    result = run_training(RunOptions(database="test", mlflow=False), settings=settings, paths=Paths(work=tmp_path),
                          out=out)
    assert result.exit_code == 0
    assert "same sha256 as registered v2.0.0" in out.getvalue()


def test_a_tuned_run_registers_the_next_minor(stage5, settings, tmp_path):
    overrides = {"stage4-training": {"tune": {"n_trials": 2, "n_folds": 2}}}
    result = run_training(RunOptions(tune=True, database="test", mlflow=False, config_overrides=overrides),
                          settings=settings, paths=Paths(work=tmp_path), out=io.StringIO())
    assert result.exit_code in (0, 2)  # 2 when the 2-trial model misses a gate (registered as rejected)
    m = read_manifest(result.run_dir / "stage4-training" / "manifest.json")
    assert m["model_version"] == "v2.1.0"
    from churnguard.core.db import connect

    with connect(settings, "app", settings.test_db) as conn:
        stage = conn.execute("SELECT stage::text FROM model_versions WHERE version = 'v2.1.0'").fetchone()[0]
    assert stage == ("staging" if result.exit_code == 0 else "rejected")
```

- [ ] **Step 3: Run both to see them fail**

Run: `uv run pytest tests/stage5_evaluation_registry/test_registry.py tests/stage5_evaluation_registry/test_stage5.py -v`
Expected: FAIL with `ModuleNotFoundError ... registry`.

- [ ] **Step 4: Write `registry.py` with exactly this public interface**

```python
REGISTRY_FILES = ("model.ubj", "feature_bundle.json", "reference_profile.json", "thresholds.json", "metrics.json",
                  "shap_summary.json", "manifest.json")

class RegistryError(RuntimeError): ...

def stage_files(sources: Mapping[str, Path], registry_dir: Path, version: str, id8: str, meta: Mapping, *,
                expected_sha256: Mapping[str, str] | None = None) -> Path:
    """Copy the 6 source files to registry_dir/.staging-<version>-<id8>/, check each copy's sha256 against
    expected_sha256 (the producing stage manifests) and against the source, then write manifest.json =
    {'format': 'churnguard.registry_manifest/1', 'version', 'files': {name: sha256}, **meta}. RegistryError on
    any mismatch (message names the file and both sha256 prefixes)."""

def finalize_staging(staging: Path, registry_dir: Path, version: str) -> Path:
    """os.rename to registry_dir/<version>; RegistryError('models/registry/v2.0.0 already exists') if present."""

def find_version(conn, version: str) -> dict | None:
    """model_versions row (model_version_id, stage, model_sha256, artifact_dir) or None."""

def register(conn, row: Mapping, *, passed: bool) -> int:
    """INSERT the row with stage 'candidate', then UPDATE stage to 'staging' (passed) or 'rejected'; returns the
    model_version_id. One transaction: the caller commits after finalize_staging succeeds."""
```

- [ ] **Step 5: Write `src/churnguard/stages/stage5_evaluation_registry/stage.py`** following this step table exactly

| Step | Does | `s.detail` |
|---|---|---|
| `gates` | read stage 4 `train_val_metrics.json`, `thresholds.json` (via `ctx.input_file`); `evaluate_gates(...)` -> `gate_results.json`; for each warning `ctx.check(name, "warn", value, limit)` + `ctx.warn(message)`; failed gates: `ctx.alert = True` and `ctx.critical("gates failed: ...")` | `AUC 0.936 >= 0.85, recall 0.882 >= 0.80, precision 0.600 >= 0.60: pass` |
| `test_once` | load `model.ubj` into `xgb.XGBClassifier()`; read `model_inputs_test.parquet`; raw test from `ctx.training_rows(("test",))` (customer_id lists must match); `MetricSet.compute("test", ...)` and `("test_scoreable", ...)`; `test_predictions.parquet` (same columns as val_predictions); `test_metrics.json` = `{"test", "test_scoreable"}` | `test AUC 0.914, recall 0.800, precision 0.548 (one look)` |
| `cost` | `cost_report({"val": val, "test": test}, false_negative_eur=cost.false_negative)` -> `cost_report.csv` | `test 1,995 EUR vs 7,500 EUR if nobody is flagged` |
| `fairness` | test rows + `flagged` -> `fairness_table(frame, section["fairness_groups"])` -> `fairness.csv` | `5 groups on test` |
| `golden_check` | `golden = paths.golden_dir / version / "metrics.json"`; missing -> `s.skip("no golden file for v2.0.0")`, `golden_check.json` `{"status": "no_golden"}`; present -> `compare_golden(golden_block(...), golden, abs_tol=section["golden_abs_tol"])`; `GoldenMismatch` -> write `golden_check.json` with the diffs first, then raise `StageFailed(str(exc), error_type="GoldenMismatch")` | `12 values = tests/golden/v2.0.0` |
| `registry_copy` | `register: false` -> skip (`register: false (golden run)`). Existing DB row for the version: same `model_sha256` -> `s.detail = "same sha256 as registered v2.0.0"`, `ctx.model_version_id = row id`, skip copy and register; different -> StageFailed(`v2.0.0 is already registered with another model (sha256 1a2b...): bump stage4-training.version or use --tune`). No DB row but `models/registry/<version>/` exists -> StageFailed(`models/registry/v2.0.0 exists without a model_versions row: move it away, then rerun`). Gates passed -> `stage_files(...)` with sources model.ubj, reference_profile.json, thresholds.json, shap_summary.json (stage 4), feature_bundle.json (stage 3), metrics.json (written now: `golden_block(...)` plus `train_auc`) and expected sha256 from the stage manifests. Gates failed -> no copy (artifact_dir = `runs/<run_id>/stage4-training/`) | `7 files staged, sha256 checked` |
| `register` | skipped when registry_copy skipped. `with ctx.connect() as conn:` `register(conn, row, passed=...)`; `finalize_staging` (when staged); `conn.commit()`; `ctx.events.registry(stage, id, "v2.0.0 candidate -> staging", {...})`; `ctx.model_version_id = id`; `ctx.add_output_db("model_versions", role="truth", rows_written=1)`; `ctx.add_output_external(final_dir, role="copy")`. Row fields: every NOT NULL column of `model_versions` (A8), `artifact_dir = "models/registry/v2.0.0/"`, `trained_by_run_id = batch_run_id`, `trained_at` = stage 4 `finished_at`, `data_source_sha256 = ctx.dataset_sha256`, `mlflow_run_id` from `mlflow_run.json` when logged, `git_sha` from the run code info, train/val/test rows from the split | `model_versions +1 (v2.0.0 staging)` |
| `model_card` | `render_model_card(...)` -> `model_card.md` (report; leak text from `stage1-data_cleaning/cleaning_report.json`, attribution from the stage 0 config) | `model_card.md` |
| `finish` | when `mlflow_run.json` says logged: `MlflowTracker.log_to_existing(run_id, test metrics, [model_card.md])`, unreachable -> `s.warn` and `ctx.warn`; metrics `test_auc`, `test_recall`, `test_precision`, `test_cost_eur`, `gates_passed`, `registered_stage`; `ctx.set_next("stage6-batch_scoring", ["model_versions (production)", "models/registry/v2.0.0/"])` | `test metrics logged to MLflow run 1a2b3c4d` / `MLflow off` |

`register` uses `TerminalRenderer` text through `s.detail` only; the `wrote` line then shows `model_versions +1` and `models/registry/v2.0.0/ (copy)`.

- [ ] **Step 6: Run the tests**

Run: `uv run pytest tests/stage5_evaluation_registry -v`
Expected: `12 passed` (4 gates/golden, 3 registry, 5 stage). The tune test takes about a minute.

- [ ] **Step 7: Commit**

```bash
git add src/churnguard/stages/stage5_evaluation_registry tests/stage5_evaluation_registry
git commit -q -m "feat(stage5): test once, gates, golden check and staged model registry

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task C11: v1.0.0 golden run (`make test-golden`)

**Files:**
- Create: `tests/golden/v1.0.0/config_overrides.yaml`, `tests/golden/test_v1_golden.py`
- Modify: `src/churnguard/core/runner.py` (add `run_golden`), `src/churnguard/cli.py` (add `test-golden`), `tests/core/test_cli.py` (one test)

- [ ] **Step 1: Write `tests/golden/v1.0.0/config_overrides.yaml`**

```yaml
# v1.0.0 golden: v1's path on all 5,630 rows (copies kept), never registered.
stage1-data_cleaning:
  dedupe: keep_all
stage4-training:
  version: v1.0.0
stage5-evaluation_registry:
  register: false
```

- [ ] **Step 2: Write the failing golden test** `tests/golden/test_v1_golden.py`

```python
import hashlib
import io
import json

import numpy as np
import pandas as pd
import pytest

from churnguard.core.config import load_model_config
from churnguard.core.paths import REPO_ROOT, Paths
from churnguard.core.runner import run_golden
from churnguard.stages.stage2_eda.categorical import categorical_test
from churnguard.stages.stage2_eda.class_balance import class_balance
from churnguard.stages.stage2_eda.cohorts import cohort_table
from churnguard.stages.stage2_eda.correlation import correlation_vif
from churnguard.stages.stage2_eda.numeric import numeric_test
from churnguard.stages.stage3_feature_engineering.imputer import RawImputer

pytestmark = [pytest.mark.golden, pytest.mark.db, pytest.mark.data]
GOLDEN = REPO_ROOT / "tests" / "golden" / "v1.0.0"


@pytest.fixture(scope="module")
def golden_run(settings, tmp_path_factory):
    out = io.StringIO()
    result = run_golden("v1.0.0", settings=settings, paths=Paths(work=tmp_path_factory.mktemp("golden")), out=out)
    return result, out.getvalue()


def test_v1_metrics_bit_for_bit(golden_run):
    result, text = golden_run
    assert result.exit_code == 0, text
    run = result.run_dir
    assert json.loads((run / "stage5-evaluation_registry/golden_check.json").read_text())["status"] == "match"
    t = json.loads((run / "stage4-training/thresholds.json").read_text())["decision_threshold"]
    assert t == pytest.approx(0.20968244969844818, abs=1e-15)
    tv = json.loads((run / "stage4-training/train_val_metrics.json").read_text())
    assert tv["train_auc"] == pytest.approx(0.9989780550774527, abs=1e-12)
    assert tv["val"]["cost_eur"] == 1965
    test = json.loads((run / "stage5-evaluation_registry/test_metrics.json").read_text())["test"]
    assert test["cost_eur"] == 1575 and test["auc_roc"] == pytest.approx(0.9901027788351732, abs=1e-8)
    s1 = json.loads((run / "stage1-data_cleaning/manifest.json").read_text())["metrics"]
    assert (s1["train_rows"], s1["val_rows"], s1["test_rows"]) == (3940, 845, 845)


def test_v1_features_and_shap(golden_run):
    run = golden_run[0].run_dir
    fitted = json.loads((run / "stage3-feature_engineering/fitted_transforms.json").read_text())
    assert fitted["imputer"]["medians"] == {"tenure_months": 9.0, "warehouse_to_home": 14.0, "hour_spend_on_app": 3.0,
                                            "order_amount_hike_from_last_year": 15.0, "order_count": 2.0,
                                            "day_since_last_order": 3.0}
    assert fitted["complain_rates"] == {"0": 0.11224849982350865, "1": 0.31255645889792233}
    assert (fitted["warehouse_log_median"], fitted["address_iqr_cap"]) == (2.70805020110221, 12.0)
    names = json.loads((GOLDEN / "feature_names.json").read_text())["feature_names"]
    train = pd.read_parquet(run / "stage3-feature_engineering/model_inputs_train.parquet")
    assert hashlib.sha256(train[names].to_numpy("float64").tobytes()).hexdigest()[:16] == "85236f63b25a6bf4"
    top = json.loads((run / "stage4-training/shap_summary.json").read_text())["top"][:3]
    assert [(x["feature"], round(x["mean_abs_shap"], 3)) for x in top] == [
        ("tenure_months", 0.903), ("address_per_tenure_ratio", 0.717), ("complain_risk", 0.482)]


def test_v1_eda_on_all_rows(golden_run):
    """v1 ran EDA on all 5,630 rows after full-file median imputation (AGENTIC/cleaning/cleaner.py:64-76)."""
    cfg = load_model_config()
    s2, s3 = cfg.section("stage2-eda"), cfg.section("stage3-feature_engineering")
    clean = pd.read_parquet(golden_run[0].run_dir / "stage1-data_cleaning/clean.parquet")
    df = RawImputer.fit(clean, s3["impute_median"], s3["impute_zero"]).transform(clean)
    want = json.loads((GOLDEN / "eda_all_rows.json").read_text())
    cb = class_balance(df["churn"], s2["imbalance_bands"])
    assert cb["churn_rate"] == pytest.approx(want["class_balance"]["churn_rate"], abs=1e-12)
    assert cb["severity"] == want["class_balance"]["severity"]
    for f, w in want["categorical"].items():
        r = categorical_test(df[f], df["churn"], alpha=0.05, v_bands=s2["v_bands"], hotspot_lift=1.5, min_expected=5)
        assert r["cramers_v"] == pytest.approx(w["cramers_v"], abs=1e-9)
        assert r["p_value"] == pytest.approx(w["p_value"], rel=1e-9)
    for f, w in want["numeric"].items():
        r = numeric_test(df[f], df["churn"], alpha=0.05, d_bands=s2["d_bands"], skew_heavy=1.5, skew_moderate=0.8,
                         outlier_pct=5.0)
        assert r["cohens_d"] == pytest.approx(w["cohens_d"], abs=1e-9)
        assert r["p_value"] == pytest.approx(w["p_value"], rel=1e-9)
    corr = correlation_vif(df, s2["numeric"], moderate=0.5, strong=0.85)
    assert corr["sample_size"] == 5630
    for f, v in want["vif"].items():
        assert corr["vif"][f] == pytest.approx(v, abs=1e-9)
    tenure = cohort_table(df, {"tenure": s2["cohorts"]["tenure"]}, hotspot_lift=2.0)
    got = tenure[tenure["cohort"] == "tenure"].set_index("level")
    for level, w in want["cohorts_tenure"].items():
        assert got.loc[level, "rows"] == w["count"]
        assert got.loc[level, "churn_rate"] == pytest.approx(w["churn_rate"], abs=1e-12)
    assert np.isclose(round(corr["pairs"][0]["pearson_r"], 4), 0.6155)
```

- [ ] **Step 3: Add the CLI parser test to `tests/core/test_cli.py`** (append)

```python
def test_test_golden_parses_a_version():
    args = build_parser().parse_args(["test-golden", "--version", "v1.0.0"])
    assert (args.command, args.version) == ("test-golden", "v1.0.0")
```

- [ ] **Step 4: Run them to see them fail**

Run: `uv run pytest -m golden tests/golden -v; uv run pytest tests/core/test_cli.py -v`
Expected: golden: `ImportError: cannot import name 'run_golden'`; CLI: 1 failed (`invalid choice: 'test-golden'`).

- [ ] **Step 5: Add `run_golden` to `src/churnguard/core/runner.py`**

```python
def run_golden(version: str = "v1.0.0", *, settings: Settings | None = None, paths: Paths | None = None,
               out: TextIO | None = None) -> RunResult:
    """Golden run: stages 0 to 5 with tests/golden/<version>/config_overrides.yaml, on the golden database,
    without MLflow and without registering. The golden database is created and migrated when missing."""
    import yaml

    from churnguard.core.db import apply_migrations, ensure_database

    paths = paths or Paths()
    settings = settings or load_settings()
    overrides_file = paths.golden_dir / version / "config_overrides.yaml"
    if not overrides_file.exists():
        raise ValueError(f"no golden overrides for {version}: {paths.rel(overrides_file)}")
    ensure_database(settings, settings.golden_db)
    apply_migrations(settings, settings.golden_db, paths.migrations_dir)
    overrides = yaml.safe_load(overrides_file.read_text(encoding="utf-8"))
    options = RunOptions(database="golden", mlflow=False, config_overrides=overrides, command="test-golden")
    return run_training(options, settings=settings, paths=paths, out=out)
```

- [ ] **Step 6: Add the `test-golden` command to `src/churnguard/cli.py`**

In `build_parser()` after the `status` parser:
```python
    golden = sub.add_parser("test-golden", help="golden run: v1.0.0 on all 5,630 rows, bit for bit")
    golden.add_argument("--version", default="v1.0.0")
```
In `main()` inside the `try` block:
```python
        if args.command == "test-golden":
            from churnguard.core.runner import run_golden

            return run_golden(args.version, out=out, paths=paths).exit_code
```

- [ ] **Step 7: Run the golden suite and the CLI tests**

Run:
```bash
make test-golden
uv run pytest tests/core/test_cli.py -v
```
Expected: `3 passed` for golden (about 30 s; the first run writes 5,630 rows to `<db>_golden`, later runs verify them); CLI `7 passed`. If a golden metric differs: compare the X hash first (stage 3), then the split counts, then the threshold; never edit `tests/golden/v1.0.0/*`.

- [ ] **Step 8: Commit**

```bash
git add tests/golden src/churnguard/core/runner.py src/churnguard/cli.py tests/core/test_cli.py
git commit -q -m "test(golden): v1.0.0 reproduced bit for bit on all 5,630 rows

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task C12: train v2.0.0 for real and pin its golden file

**Files:**
- Modify: `src/churnguard/cli.py` (add `pin-golden`), `Makefile` (add `pin-golden`), `tests/core/test_cli.py` (two tests)
- Create: `tests/golden/v2.0.0/metrics.json` (written by the command, then committed)

- [ ] **Step 1: Write the failing CLI tests** (append to `tests/core/test_cli.py`)

```python
import json as _json


def _fake_run(tmp_path):
    run = tmp_path / "runs" / "20261220-101500_training_3f9a2c1d"
    (run / "stage4-training").mkdir(parents=True)
    (run / "stage5-evaluation_registry").mkdir(parents=True)
    (run / "stage4-training" / "thresholds.json").write_text(_json.dumps({"decision_threshold": 0.26}))
    (run / "stage4-training" / "train_val_metrics.json").write_text(
        _json.dumps({"train_auc": 0.999, "val": {"auc_roc": 0.93}}))
    (run / "stage5-evaluation_registry" / "test_metrics.json").write_text(_json.dumps({"test": {"auc_roc": 0.91}}))
    (run / "stage5-evaluation_registry" / "gate_results.json").write_text(_json.dumps({"passed": True}))
    return run


def test_pin_golden_writes_the_file_once(tmp_path):
    from churnguard.core.paths import Paths

    _fake_run(tmp_path)
    paths = Paths(repo=tmp_path, work=tmp_path)
    out = StringIO()
    assert main(["pin-golden", "v2.0.0"], out=out, paths=paths) == 0
    pinned = _json.loads((tmp_path / "tests/golden/v2.0.0/metrics.json").read_text())
    assert list(pinned) == ["version", "algorithm", "threshold", "val", "test", "gates", "train_auc", "pinned_from"]
    assert pinned["threshold"] == 0.26 and pinned["pinned_from"] == "20261220-101500_training_3f9a2c1d"
    assert main(["pin-golden", "v2.0.0"], out=StringIO(), paths=paths) == 1


def test_pin_golden_needs_a_finished_run(tmp_path):
    from churnguard.core.paths import Paths

    out = StringIO()
    assert main(["pin-golden", "v2.0.0"], out=out, paths=Paths(repo=tmp_path, work=tmp_path)) == 1
    assert "no finished training run" in out.getvalue()
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/core/test_cli.py -v`
Expected: 2 failed (`invalid choice: 'pin-golden'`).

- [ ] **Step 3: Add the `pin-golden` command to `src/churnguard/cli.py`**

Parser:
```python
    pin = sub.add_parser("pin-golden", help="write tests/golden/<version>/metrics.json from a finished run")
    pin.add_argument("version")
    pin.add_argument("--run", dest="run_id", default=None, help="run id (default: newest run with stage 5)")
    pin.add_argument("--force", action="store_true", help="overwrite an existing golden file")
```
Handler (call it from `main()` like the others):
```python
def _cmd_pin_golden(args: argparse.Namespace, out: TextIO, paths: Paths) -> int:
    import json

    from churnguard.stages.stage5_evaluation_registry.golden import golden_block

    runs = sorted(p for p in paths.runs_dir.glob("*_training_*")
                  if (p / "stage5-evaluation_registry" / "test_metrics.json").exists()) if paths.runs_dir.exists() else []
    if args.run_id:
        runs = [paths.runs_dir / args.run_id] if (paths.runs_dir / args.run_id).exists() else []
    if not runs:
        print("no finished training run with stage5-evaluation_registry: run `make train` first", file=out)
        return 1
    run = runs[-1]
    target = paths.golden_dir / args.version / "metrics.json"
    if target.exists() and not args.force:
        print(f"{paths.rel(target)} exists; pass --force to overwrite", file=out)
        return 1
    s4, s5 = run / "stage4-training", run / "stage5-evaluation_registry"
    tv = json.loads((s4 / "train_val_metrics.json").read_text())
    block = golden_block(args.version, "xgboost", json.loads((s4 / "thresholds.json").read_text())["decision_threshold"],
                         tv["val"], json.loads((s5 / "test_metrics.json").read_text())["test"],
                         json.loads((s5 / "gate_results.json").read_text()))
    block.update(train_auc=tv["train_auc"], pinned_from=run.name)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(block, indent=2) + "\n", encoding="utf-8")
    print(f"pinned {paths.rel(target)} from run {run.name}", file=out)
    return 0
```
Makefile: add `pin-golden` to `.PHONY` and
```make
pin-golden:
	$(CG) pin-golden $(VERSION)
```

- [ ] **Step 4: Run the CLI tests**

Run: `uv run pytest tests/core/test_cli.py -v`
Expected: `9 passed`.

- [ ] **Step 5: Train v2.0.0 on the main database with MLflow**

Run:
```bash
make up
make train
```
Expected: six blocks. Stage 1 `WARN` (duplicate-customer leak: 3,553 copies removed, 2,077 customers kept; 5 exact pairs remain). Stage 4 `.. threshold  0.2597 (recall_target_and_precision_floor)` and `.. mlflow_log  logged run ...`. Stage 5 `.. golden_check  no golden file for v2.0.0`, `.. register  model_versions +1 (v2.0.0 staging)`, status `WARN ... train-val AUC gap 0.063 >= 0.05 (a WARN, not a gate)`. Footer `run <id> finished WARN, exit 0`. `models/registry/v2.0.0/` holds 7 files. Open http://127.0.0.1:5000: experiment `churnguard` has the run with val and test metrics.

Check the numbers before pinning (all must match section 0.4):
```bash
RUN=$(ls -d runs/*_training_* | tail -1)
uv run python -c "
import json,sys; r=sys.argv[1]
v=json.load(open(f'{r}/stage4-training/train_val_metrics.json'))['val']; t=json.load(open(f'{r}/stage5-evaluation_registry/test_metrics.json'))['test']
print(round(v['auc_roc'],4), round(v['recall'],4), round(v['precision'],4), round(t['auc_roc'],4), round(t['recall'],4), round(t['precision'],4))
print(json.load(open(f'{r}/stage4-training/thresholds.json'))['decision_threshold'])" $RUN
```
Expected: `0.9355 0.8824 0.6 0.9144 0.8 0.5479` and `0.25968611240386963`. Stop if any differs.

- [ ] **Step 6: Pin and prove the pin**

Run:
```bash
make pin-golden VERSION=v2.0.0
make train
```
Expected: `pinned tests/golden/v2.0.0/metrics.json from run <id>`. The second `make train` shows `.. golden_check  ... = tests/golden/v2.0.0` and `.. registry_copy  same sha256 as registered v2.0.0`, footer `finished WARN, exit 0`.

- [ ] **Step 7: Commit**

```bash
git add src/churnguard/cli.py Makefile tests/core/test_cli.py tests/golden/v2.0.0/metrics.json
git commit -q -m "test(golden): pin v2.0.0 from the first good deduplicated run

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task C13: Chunk C verification (the P1 acceptance checks)

- [ ] **Step 1: Run every check**

```bash
cd /home/marco-hanna/Desktop/Gmail/KnowledgeBase/project/churnguard/churnguard
uv sync --frozen
make lint
make test
CHURNGUARD_PG_PORT=1 uv run pytest -q
make test-golden
make train
make status
ls models/registry/v2.0.0/
git status --short
git log --oneline restructure-local --not main | wc -l
```

Expected:
- `make lint`: clean.
- `make test`: `162 passed, 3 deselected` (Chunk B total 120 + C1 5 + C2 3 + C3 4 + C4 5 + C5 3 + C6 1 + C7 2 + C8 4 + C9 4 + C10 8 + C11 CLI 1 + C12 CLI 2). Any skip means Postgres, MLflow or the data file is missing.
- Port 1: no failures, all `db` tests skipped.
- `make test-golden`: `3 passed`.
- `make train`: footer `finished WARN, exit 0`; stage 5 golden check matches `tests/golden/v2.0.0`; `same sha256 as registered v2.0.0`.
- `make status`: six rows: stage0 OK, stage1 WARN, stage2 OK, stage3 OK, stage4 OK, stage5 WARN.
- `ls`: `feature_bundle.json  manifest.json  metrics.json  model.ubj  reference_profile.json  shap_summary.json  thresholds.json`.
- `git status --short`: empty (runs/, models/registry/, mlartifacts/ are ignored).
- Never `git push`.

P1 is done when every expected line matches.
