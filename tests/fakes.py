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
        self.runs[batch_run_id].update(
            status="failed", failed_stage=failed_stage, failed_step=failed_step, error_message=message
        )


def fake_loader(behaviours: dict):
    """Stage number -> callable(ctx). Stages without a behaviour run every step with detail '<step> done'."""

    def default(ctx):
        for name in ctx.spec.steps:
            with ctx.step(name) as s:
                s.detail = f"{name} done"

    def loader(spec):
        return SimpleNamespace(run=behaviours.get(spec.number, default))

    return loader


CUSTOMER_ROW = {
    "gender": "Male",
    "city_tier": 1,
    "marital_status": "Single",
    "preferred_payment_mode": "UPI",
    "preferred_login_device": "Computer",
    "preferred_order_cat": "Fashion",
    "tenure_months": 4.0,
    "order_count": 2.0,
    "day_since_last_order": 3.0,
    "hour_spend_on_app": 3.0,
    "number_of_address": 2,
    "number_of_device_registered": 3,
    "coupon_used": 1.0,
    "cashback_amount": 150.25,
    "order_amount_hike_from_last_year": 12.0,
    "warehouse_to_home": 9.0,
    "satisfaction_score": 3,
    "complain": 0,
}
