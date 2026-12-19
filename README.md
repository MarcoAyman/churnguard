<p align="center">
  <img src="docs/media/banner.svg" alt="ChurnGuard: churn prediction with the full MLOps loop, running locally" width="100%">
</p>

<p align="center">
  <a href="https://github.com/MarcoAyman/churnguard/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/MarcoAyman/churnguard/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white">
  <img alt="XGBoost 3.2" src="https://img.shields.io/badge/XGBoost-3.2-EC6B23">
  <img alt="MLflow 3.12" src="https://img.shields.io/badge/MLflow-3.12-0194E2?logo=mlflow&logoColor=white">
  <img alt="PostgreSQL 16" src="https://img.shields.io/badge/PostgreSQL-16-4169E1?logo=postgresql&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white">
  <img alt="React" src="https://img.shields.io/badge/React-20232A?logo=react&logoColor=61DAFB">
  <img alt="Docker Compose" src="https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white">
  <a href="LICENSE"><img alt="Licence: MIT" src="https://img.shields.io/badge/Licence-MIT-2ea44f"></a>
</p>

<p align="center">
  <a href="docs/media/churnguard-demo.mp4">
    <img src="docs/media/churnguard-demo.gif" alt="Walkthrough of the ChurnGuard console: the overview, a recorded Run project replayed stage by stage, the training story, who to call, monitoring and the database" width="960">
  </a>
</p>
<p align="center"><sub>Click the preview for the full walkthrough (<a href="docs/media/churnguard-demo.mp4">MP4, 1 min 44 s</a>), recorded from the live console on 127.0.0.1:8000.</sub></p>

## What it is and why

Customers who are about to leave rarely say so, and a retention team can only call so many of them. ChurnGuard
scores each month's customers for churn risk, gives the top-3 reasons behind every score and writes the list of
who to call first with which offer. It then keeps checking that the model can still be trusted: it watches the
incoming data for drift and grades its own predictions once the real outcomes arrive.

It is churn prediction with the full MLOps loop, running locally: Postgres, MLflow, a file watcher and a React
console served by a small FastAPI, all in Docker and bound to 127.0.0.1. No cloud services, no LLM code.

## In one minute

- **A leak caught before training.** The public file has 5,630 rows but only 1,471 different customers: 4,159 rows
  are near-identical copies. Stage 1 groups them into families and keeps one row per customer before any split, so
  every number here is measured after the fix.
- **Honest numbers.** One look at the held-out test set: AUC 0.8710, recall 0.6944 (25 of 36 churners), precision
  0.5000 (25 of 50 flags). On the customers it actually scores (tenure and order count of at least 1): AUC 0.7868 on
  159 customers. Both are in the results below, next to their sample sizes.
- **The whole loop in nine stages.** Ingest, clean, EDA, features, train, register, score, monitor, report. Each
  stage writes its own folder and a `manifest.json` with the sha256 of every output; the console shows a stage file
  only when its hash still matches.
- **A registry that proves itself.** Models move from candidate to staging to production in Postgres behind quality
  gates. The newest Run project re-trained v3.0.2 and matched all 33 pinned golden values exactly.
- **Monitoring that grades itself.** PSI drift per input with warning and critical bands, a file contract that
  quarantines bad rows, prediction drift, and older predictions graded once their (simulated) outcomes arrive, each
  against its own model's reference.
- **A console that reads only facts.** React + Vite, six pages, served by FastAPI on 127.0.0.1:8000. Every number
  comes from the database through a read-only role or from a verified run file; `make export` writes the same pages
  as a static snapshot.

## How it works

```mermaid
flowchart TB
    RAW[("Kaggle file in data/raw/")]:::data
    LAND[("Landed customers file<br/>landing/incoming/")]:::data
    LABELS["Labels run: outcomes<br/>after the window closes"]:::monitor
    REG[("Model registry<br/>models/registry/vX.Y.Z/")]:::store
    OUT["Call list with offers"]:::report
    ALERT["Drift alerts"]:::monitor

    subgraph TRAIN["Training run"]
        direction LR
        S0["0 Ingest"]:::train --> S1["1 Clean"]:::train --> S2["2 EDA"]:::train --> S3["3 Features"]:::train --> S4["4 Train"]:::train --> S5["5 Register"]:::train
    end

    subgraph SCORE["Scoring run"]
        direction LR
        S6["6 Score"]:::score --> S7["7 Monitor"]:::monitor --> S8["8 Report"]:::report
    end

    RAW --> TRAIN --> REG --> SCORE
    LAND --> SCORE
    LABELS --> SCORE
    SCORE --> OUT
    SCORE --> ALERT

    classDef data fill:#475569,stroke:#1e293b,color:#ffffff
    classDef train fill:#0f766e,stroke:#134e4a,color:#ffffff
    classDef store fill:#6d28d9,stroke:#4c1d95,color:#ffffff
    classDef score fill:#b45309,stroke:#78350f,color:#ffffff
    classDef monitor fill:#be123c,stroke:#881337,color:#ffffff
    classDef report fill:#1d4ed8,stroke:#1e3a8a,color:#ffffff
```

| Stage | What it does |
|---|---|
| **0 Ingest** | Reads the Kaggle e-commerce dataset and checks its sha256. |
| **1 Data cleaning** | Removes the duplicate customer copies and splits train / val / test. |
| **2 EDA** | Explains each feature. |
| **3 Feature engineering** | Engineers the features and fits the preprocessing on the train split only. |
| **4 Training** | Trains XGBoost, picks the decision threshold on validation and logs the run to MLflow. |
| **5 Evaluation and registry** | Checks the promotion gates and registers the model in a hash-checked registry. |
| **6 Batch scoring** | Validates a landed customers file against a Pandera contract, quarantines bad rows and scores the eligible customers with their top-3 SHAP reasons. |
| **7 Monitoring** | Monitors data, schema and prediction drift (PSI) and raises alerts. |
| **8 Reporting** | Writes who to call with which offer. |

A labels run grades earlier predictions once their outcome windows close. Every stage writes its own folder and
`manifest.json`; the console reads only those manifests and the database.

## The console

Six pages, one question each. `make up` serves it with the API on http://127.0.0.1:8000 (`make dashboard` serves it
from this checkout). The same build runs without a backend on the static snapshot that `make export` writes; there,
Run project becomes "Replay recorded run".

<table>
  <tr>
    <td width="50%"><img src="docs/media/console-overview.png" alt="Overview page: hero sentence, the latest scoring run with tiers and the drift alert" width="100%"><br><b>Overview</b>: what it predicts, the latest scoring run, the leak and the nine stages.</td>
    <td width="50%"><img src="docs/media/console-pipeline-run.png" alt="Pipeline run page: nine terminal panes, stage 3 running while a recorded run replays" width="100%"><br><b>Pipeline run</b>: each stage as a live pane with what it read, measured and wrote. Run project starts a real run; any finished run can be replayed.</td>
  </tr>
  <tr>
    <td><img src="docs/media/console-training.png" alt="Training story page: the statistical tests for every column" width="100%"><br><b>Training story</b>: cleaning, the column tests (p-value, Cohen's d, Cramer's V), 17 engineered features, threshold, SHAP, gates and registry.</td>
    <td><img src="docs/media/console-calls.png" alt="Who to call page: tier counts, expected loss and the ranked call table" width="100%"><br><b>Who to call</b>: the ranked call list with three risk-raising reasons and an offer per customer, campaign sizes and a CSV download.</td>
  </tr>
  <tr>
    <td><img src="docs/media/console-monitoring.png" alt="Monitoring page: the tenure drift alert and PSI per input with bands" width="100%"><br><b>Monitoring</b>: drift per input, prediction and schema drift, quarantine, graded cohorts, registry and run heartbeat.</td>
    <td><img src="docs/media/console-database.png" alt="Database page: ten table cards with primary and foreign key chips" width="100%"><br><b>Database</b>: ten tables and six views, keys in the colour of the table they point to, rows (live) and prediction lineage.</td>
  </tr>
</table>

## Results

Generated by `make readme` from the last real runs (`docs/results/latest.json`); do not edit by hand.

<!-- results:begin -->
| Dataset (from the production model's training run) | Value |
|---|---|
| Training run | `runs/20261218-165111_training_3887f1b9/` |
| Kaggle rows read (stage 0) | 5,630 |
| Duplicate copies removed (stage 1) | 4,159 |
| Unique customers kept | 1,471 |
| Split train / val / test | 1,029 / 221 / 221 |
| Churn rate | 0.1618 |
| Tenure-0 churners (onboarding, never scored) | 137 of 238 |

| Model | Value |
|---|---|
| Production version | v3.0.2 |
| Decision threshold | 0.3802 (recall_target_and_precision_floor) |
| val AUC / recall / precision | 0.9113 / 0.8056 / 0.6042 |
| val_scoreable AUC / recall / precision | 0.7292 / 0.2857 / 0.5000 |
| test AUC / recall / precision | 0.8710 / 0.6944 / 0.5000 |
| test_scoreable AUC / recall / precision | 0.7868 / 0.2500 / 0.2143 |
| Test vs the bounds met on val | recall 0.6944 vs 0.80: missed; precision 0.5000 vs 0.60: missed |

| Last scoring run (simulated month) | Value |
|---|---|
| Run | `runs/20261218-165238_scoring_50b64a2c/` (as of 2027-09-16) |
| Rows received / quarantined | 676 / 13 |
| Scored / onboarding | 608 / 55 |
| HIGH / MEDIUM / LOW | 40 / 44 / 524 |
| Max PSI | 0.6609 (tenure_months) |
| Alerts | 1 |

| Scoring runs (v_churn_trend) | Scored | Share HIGH | Max PSI (feature) | Alerts |
|---|---|---|---|---|
| 2027-01-19 | 549 | 0.1056 | 0.0642 (order_amount_hike_from_last_year) | 0 |
| 2027-02-18 | 608 | 0.1102 | 0.0871 (tenure_months) | 0 |
| 2027-03-20 | 608 | 0.1102 | 0.0757 (day_since_last_order) | 0 |
| 2027-04-19 | 608 | 0.1118 | 0.0892 (tenure_months) | 0 |
| 2027-05-19 | 608 | 0.1036 | 0.3019 (tenure_months) | 1 |
| 2027-06-18 | 608 | 0.0987 | 0.3645 (tenure_months) | 1 |
| 2027-07-18 | 608 | 0.0822 | 0.4478 (tenure_months) | 1 |
| 2027-08-17 | 608 | 0.0822 | 0.5408 (tenure_months) | 2 |
| 2027-09-16 | 608 | 0.0658 | 0.6609 (tenure_months) | 1 |

Note: steady keeps behaviour and acquisition constant, but the simulated base is a closed cohort that gains a month of tenure per drop, so tenure PSI rises until A4 fires. The flagged-share reference is the out-of-sample scores of the scoreable train and val customers (train out of fold); a month monitored before that reference was compared with the val customers alone and raised the flagged-share alert as well.

| Last graded cohort (simulated outcomes) | Value |
|---|---|
| Cohort | `runs/20261218-162125_scoring_ba70d8ba/` |
| Scored by | v3.0.1 |
| Labelled / churned | 608 / 53 |
| Recall / precision | 0.3019 / 0.3200 |
<!-- results:end -->

Read the honesty notes below before quoting any of these numbers.

## Run it

    make env                # writes .env with random passwords (never committed)
    make bootstrap          # stack, migrations, data, then Run project (promotes a model when none is in production)
    open http://127.0.0.1:8000        # the console (make dashboard serves it from this checkout)
    make simulate SCENARIO=data_drift && make score FILE=landing/incoming/<file>
    make project            # train, simulate the next month, score, monitor, report
    make readme             # regenerate the numbers above from the last real runs
    make test && make test-golden && make test-scenarios && make e2e

Runs land in `runs/<run_id>/stageN-name/`. Registered models land in `models/registry/vX.Y.Z/`.

Exit codes of `python -m churnguard run` and `score`: 0 completed, 1 failed, 2 completed with alerts. `make project`
and `make score` print "completed with alerts (exit code 2)" and exit 0 on code 2, so make reports no error.

| Service | Address |
|---|---|
| Console and API (FastAPI: the web app, `/api/*`, `/health`, `/predict`) | http://127.0.0.1:8000 |
| MLflow | http://127.0.0.1:5000 |
| Postgres | 127.0.0.1:54101 |

## Honesty notes

<details open>
<summary><b>What the numbers do and do not show</b></summary>

- The Kaggle file's 5,630 rows are mostly duplicated copies of the same customers (two or four near-identical
  rows each). Stage 1 removes them, leaving 1,471 unique customers; the production model trains and tests only
  on those, and every training run reports the leak again.
- v2.0.0 used a stricter near-copy rule that missed copies differing only in marital status or satisfaction
  score, so twins of some test customers stayed in train and inflated its test score. v3.0.0 links those copies
  (stage 1 family rule, revised 2026-12-16) and is the first model trained without them.
- The family rule matches on churn (one of its 7 categoricals), so the label helps decide what counts as a
  duplicate. One kept pair is still equal on all 10 numerics, cashback included: customers 50004 and 51367 differ
  only in preferred_order_cat, both churned and both sit in train, so no all-numeric twin crosses a split. Looser
  near pairs do: 10 kept pairs still pass the near rule (all 7 categoricals equal, at least 70% of the shared
  numerics equal), and 4 of them sit in different splits (1 train-val, 2 train-test, 1 val-test); none is an
  exact copy. The model card lists them on every run.
- The single test look missed the recall target and the precision floor that validation met (the "Test vs the
  bounds met on val" row above); validation also chose the params and the threshold, so its numbers are optimistic.
- Scoreable means tenure_months >= 1 and order_count >= 1, the rule the scoring database applies
  (`customers.is_scoreable`); training metrics, monitoring references, the simulator and the API use the same
  rule. Everyone else goes to onboarding and is never scored, and tenure-0 customers hold many of the churners
  (the "Tenure-0 churners" row). The `_scoreable` rows show the model on the customers it actually scores, and
  they are much lower than the all-rows numbers.
  Before v3.0.1 these rows counted unknown-tenure customers as scoreable, which production does not.
- `order_value_declining_flag` (order_amount_hike_from_last_year < 0) is constant 0 on this dataset: the
  smallest hike is 11. It is kept so the feature set matches v1, and XGBoost never splits on it.
- The parameter selection (tuned vs v1 params, in the model card) is backed by a seeded rerun of the same
  `--tune` that reproduced the tuned row exactly (best CV recall 0.462, 20 trials, 7 pruned, val AUC 0.9005).
  It stopped after stage 4, so it never looked at the test split.
- v1.0.0 was trained on all 5,630 rows, so its test scores were inflated by the copies. Its golden run
  (`make test-golden`) is kept for reproducibility only: it proves the port reproduces v1 bit for bit. It is
  not the production model.
- The monitoring months are simulated: the held-out customers (val and test, without those that lack a tenure
  or an order count, which a live file would quarantine) are redrawn under new ids and age month by month.
  Their simulated outcomes are their held-out labels (hazard 1.0 for churners, 0.0 for stayers in
  `config/pipeline.yaml`), so a graded cohort's recall tracks the held-out scoreable recall and moves as the
  redrawn customers age. The months already in this database were started before v3.0.2 from the test split
  alone, with missing tenures filled in; that base keeps running.
- The flagged-share and score-drift reference is the out-of-sample scores of the scoreable train and val
  customers: train scored out of fold by 5 models with the production parameters, val by the production model.
  The fold models stand in for the production model on rows it was fitted on. Feature drift is measured against
  the train customers a live file can hold (tenure and order count present).
  Simulated performance shows that drift and decay are detected, not real-world accuracy.
- Expected loss is the churn probability times a fixed EUR amount from `config/pipeline.yaml`: an assumption,
  not a measured value.

</details>

## Data

"Ecommerce Customer Churn Analysis and Prediction" by Ankit Verma, Kaggle, licensed CC BY-NC-SA 4.0.
Put `E_Commerce_Dataset.xlsx` in `data/raw/` (git-ignored); stage 0 checks its sha256. The raw file and the
run folders are not committed. The console snapshot in `web/public/data/` holds derived outputs of one recorded
run (scores, per-customer reasons and aggregates); it is shared under the same CC BY-NC-SA 4.0 licence, with the
attribution above.

## Tech stack and layout

| Layer | Tools |
|---|---|
| Model | XGBoost, scikit-learn, Optuna (optional re-tune), TreeSHAP reasons |
| Data contract | Pandera, pandas, PyArrow |
| Tracking and storage | MLflow, PostgreSQL 16 |
| Serving and UI | FastAPI, React + Vite, TypeScript |
| Tooling | Docker Compose, uv, pytest, ruff, GitHub Actions |

```
config/        pipeline, model and offer settings (YAML)
db/migrations/ SQL migrations: tables, views, roles, triggers
infra/         docker-compose.yml, Dockerfiles, make_env.py
src/churnguard/
  stages/      stage0_ingest ... stage8_reporting
  core/        runner, manifests, contract, database, offers
  simulator/   simulated months and drift scenarios
  api/         FastAPI app: /health, /predict and the console's /api routes
  watch.py     the landing-folder watcher
tests/         one folder per stage, plus golden, scenarios and e2e
web/           the React + Vite console (six pages; make export writes its snapshot)
docs/          results/latest.json, media/ and specs/ (the console design spec)
```

## Timeline

| When | What |
|---|---|
| 03/2026 to 05/2026 | v1 in the cloud (tag `v1.0-cloud`). Repos archived. |
| 11/2026 | Code review of v1 and a short exploratory rebuild. |
| 12/2026 | Local rebuild in one repo: landing contract, quarantine, staged registry in Postgres, monitors and a Streamlit dashboard. |
| 12/2026 | The React + Vite console replaces Streamlit: six pages, live on 127.0.0.1:8000 or as a static snapshot. |
