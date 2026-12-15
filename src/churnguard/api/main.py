"""The thin API (RESTRUCTURE_PLAN.md 7.8): stateless, read role, 127.0.0.1 only. The dashboard does not use it.
/predict uses the same Pandera contract and the same scorer as stage 6; the tier comes from SQL tier_of()."""

from __future__ import annotations

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from churnguard.core.config import READ_SETTINGS, Settings, load_settings
from churnguard.core.contract.customers import INPUT_COLUMNS
from churnguard.core.contract.customers_schema import ID_COLUMN, validate_customers
from churnguard.core.manifest import to_jsonable
from churnguard.core.paths import Paths
from churnguard.core.registry import production_row
from churnguard.stages.stage6_batch_scoring.model_loader import LoadedModel, ModelHashMismatch, load_production
from churnguard.stages.stage6_batch_scoring.scorer import live_frame, score_frame

REQUIRED_FIELDS = (ID_COLUMN, *INPUT_COLUMNS)
TOP_REASONS = 3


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
    cache = ModelCache(settings or load_settings(required=READ_SETTINGS), paths or Paths.from_env(), database)

    def _connect():
        try:
            return cache.connect()
        except Exception as exc:  # noqa: BLE001 (any connection error means the database part is broken)
            raise HTTPException(503, {"broken": f"database: {type(exc).__name__}"}) from None

    @app.get("/health")
    def health():
        try:
            conn = _connect()
        except HTTPException as exc:
            return JSONResponse({"status": "unavailable", **exc.detail}, 503)
        with conn:
            try:
                model = cache.get(conn)
            except (ModelHashMismatch, OSError) as exc:
                return JSONResponse({"status": "unavailable", "broken": f"model: {exc}"}, 503)
        return {
            "status": "ok",
            "model_version": model.version,
            "model_sha256": model.hashes["model.ubj"],
            "threshold": model.threshold,
            "medium_floor": model.medium_floor,
        }

    @app.post("/predict")
    def predict(record: dict):
        missing = [f for f in REQUIRED_FIELDS if f not in record]
        if missing:
            raise HTTPException(422, {"missing": missing})
        result = validate_customers(pd.DataFrame([{f: record[f] for f in REQUIRED_FIELDS}]))
        if len(result.quarantined):
            raise HTTPException(422, {"failed_checks": to_jsonable(result.quarantined["failed_checks"].iloc[0])})
        with _connect() as conn:
            try:
                model = cache.get(conn)
            except (ModelHashMismatch, OSError) as exc:
                raise HTTPException(503, {"broken": f"model: {exc}"}) from None
            row = result.valid.iloc[0]
            base = {
                "customer_id": str(row[ID_COLUMN]),
                "threshold": model.threshold,
                "medium_floor": model.medium_floor,
                "model_version": model.version,
            }
            if not (row["tenure_months"] >= 1 and row["order_count"] >= 1):
                return {**base, "probability": None, "label": None, "tier": "ONBOARDING", "reasons": []}
            scored = score_frame(model.bundle, model.booster, live_frame(result.valid), k=TOP_REASONS)
            p = float(scored.probability[0])
            tier = conn.execute(
                "SELECT tier_of(%s, %s, %s)::text", (p, model.threshold, model.medium_floor)
            ).fetchone()[0]
        return {
            **base,
            "probability": p,
            "label": p >= model.threshold,
            "tier": tier,
            "reasons": to_jsonable(scored.reasons[0]),
        }

    return app
