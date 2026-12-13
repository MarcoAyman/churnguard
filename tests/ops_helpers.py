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
