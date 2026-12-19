"""The API on 127.0.0.1:8000: /health and /predict (stateless, read role; /predict uses the same Pandera contract
and scorer as stage 6, the tier comes from SQL tier_of()), the console's /api routes (api/console.py) and the
console's web app from web/dist. Any Host header other than 127.0.0.1 or localhost is refused."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse

from churnguard.api.console import build_router
from churnguard.core.config import READ_SETTINGS, Settings, load_settings
from churnguard.core.contract.customers import INPUT_COLUMNS, scoreable_mask
from churnguard.core.contract.customers_schema import ID_COLUMN, validate_customers
from churnguard.core.manifest import to_jsonable
from churnguard.core.paths import Paths
from churnguard.core.registry import production_row
from churnguard.stages.stage6_batch_scoring.model_loader import LoadedModel, ModelHashMismatch, load_production
from churnguard.stages.stage6_batch_scoring.scorer import live_frame, score_frame

REQUIRED_FIELDS = (ID_COLUMN, *INPUT_COLUMNS)
TOP_REASONS = 3
ALLOWED_HOSTS = ["127.0.0.1", "localhost"]  # DNS rebinding: any other Host header gets 400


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


def _mount_web(app: FastAPI, dist: Path) -> None:
    """Every GET that is not an API route: a file of web/dist, else index.html (hash routing needs no server
    routes). /api/* never falls through here."""

    @app.get("/{path:path}", include_in_schema=False)
    def web(path: str):
        if path == "api" or path.startswith("api/"):
            raise HTTPException(404, "no such endpoint")
        index = dist / "index.html"
        if not index.is_file():
            return PlainTextResponse(
                "web/dist is missing: run `make web` (make dashboard builds it first).", status_code=503
            )
        try:
            target = (dist / path).resolve()
            if path and target.is_file() and target.is_relative_to(dist.resolve()):
                return FileResponse(target)
        except (OSError, ValueError):  # a NUL byte or an over-long name: not a file of ours
            pass
        return FileResponse(index)


def create_app(
    *, settings: Settings | None = None, paths: Paths | None = None, database: str = "main", dist: Path | None = None
) -> FastAPI:
    settings = settings or load_settings(required=READ_SETTINGS)
    paths = paths or Paths.from_env()
    app = FastAPI(title="ChurnGuard", version="2")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)

    @app.middleware("http")
    async def no_store(request: Request, call_next):
        response = await call_next(request)
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    cache = ModelCache(settings, paths, database)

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
            if not scoreable_mask(result.valid).iloc[0]:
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

    app.include_router(build_router(settings, paths, database))
    _mount_web(app, dist if dist is not None else paths.repo / "web" / "dist")
    return app
