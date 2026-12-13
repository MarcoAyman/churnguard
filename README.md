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
