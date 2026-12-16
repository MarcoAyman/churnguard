"""Helpers for operations tests: a valid model_versions row, a run row, a customer row."""

from __future__ import annotations

import json
from datetime import date

H64 = "a" * 64


def insert_model_version(
    conn,
    version: str = "v9.0.0",
    *,
    stage: str = "staging",
    threshold: float = 0.3,
    medium_floor: float = 0.15,
    gates_passed: bool = True,
) -> int:
    """A complete model_versions row (the caller rolls back). Production rows get promoted_at, and any current
    production model (v3.0.0 from the promoted_model fixture) is archived first, inside the same transaction."""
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
        (
            version,
            stage,
            f"models/registry/{version}",
            H64,
            H64,
            H64,
            H64,
            H64,
            threshold,
            medium_floor,
            json.dumps(
                {
                    "val_scoreable": {"n_samples": 263, "flagged": 35},
                    "test_scoreable": {"recall": 0.72, "precision": 0.5},
                }
            ),
            gates_passed,
            H64,
        ),
    ).fetchone()[0]


def insert_run(conn, run_type: str = "scoring", status: str = "completed") -> str:
    done = "now()" if status != "running" else "NULL"
    return str(
        conn.execute(
            f"INSERT INTO batch_runs (run_type, triggered_by, status, completed_at) VALUES (%s::run_type, 'manual', "
            f"%s::run_status, {done}) RETURNING batch_run_id",
            (run_type, status),
        ).fetchone()[0]
    )


def insert_customer(
    conn, customer_id: str, run_id: str, *, tenure: float = 5.0, order_count: int = 2, as_of: date = date(2027, 1, 19)
) -> None:
    conn.execute(
        "INSERT INTO customers (customer_id, gender, city_tier, marital_status, preferred_payment_mode, "
        "preferred_login_device, preferred_order_cat, tenure_months, order_count, number_of_address, "
        "number_of_device_registered, cashback_amount, satisfaction_score, complain, features_as_of, "
        "first_seen_run_id, last_seen_run_id) VALUES (%s, 'Male', 1, 'Single', 'UPI', 'Computer', 'Fashion', %s, %s, "
        "2, 3, 150.25, 3, false, %s, %s, %s)",
        (customer_id, tenure, order_count, as_of, run_id, run_id),
    )


def split_rows(settings, database: str = "test"):
    """The 221 test-split rows of the pinned dataset (training_rows must be loaded), ordered by customer_id."""
    from churnguard.core.db import connect
    from churnguard.core.training_rows import dataset_in_use, load_frame

    with connect(settings, "app", settings.database(database)) as conn:
        frame = load_frame(conn, dataset_in_use(conn))
    train = frame[frame["split"] == "train"]
    medians = {
        "tenure_months": float(train["tenure_months"].median()),
        "order_count": float(train["order_count"].median()),
    }
    return frame[frame["split"] == "test"].reset_index(drop=True), medians


def landed_customers_file(
    settings, paths, *, as_of: str, prefix: str, bad_rows: int = 6, drop_column: str | None = None
):
    """A customers file in raw source names from the 221 test rows (ids <prefix>-<source id>), null gate fields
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


def landed_outcomes_file(
    settings, paths, *, prefix: str, scored_as_of: str, observed_through: str, database: str = "test"
):
    """outcomes_<observed_through>.csv for the 221 test-split customers landed under <prefix>: churners (source
    label 1) churn 10 days after scored_as_of, everyone else has an empty churn_date."""
    from datetime import date, timedelta

    import pandas as pd

    rows, _ = split_rows(settings, database)
    churn_day = (date.fromisoformat(scored_as_of) + timedelta(days=10)).isoformat()
    frame = pd.DataFrame(
        {
            "customer_id": [f"{prefix}-{int(c)}" for c in rows["customer_id"]],
            "churn_date": [churn_day if y == 1 else "" for y in rows["churn"]],
            "observed_through": observed_through,
        }
    )
    paths.incoming_dir.mkdir(parents=True, exist_ok=True)
    path = paths.incoming_dir / f"outcomes_{observed_through}.csv"
    frame.to_csv(path, index=False)
    return path
