"""The console's /api routes (spec section 6). GET routes read through the read role, one connection per request;
POST /api/run is the only write: it drops landing/requests/pending.json for the watcher (submit_request), which
refuses a second request while one is pending. No `from __future__ import annotations` here: FastAPI must see the
Annotated dependency types, which name functions local to build_router."""

from collections.abc import Iterator
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from churnguard import __version__
from churnguard.api.bodies import database, model, monitoring, overview, replay, risk, runs, training
from churnguard.api.bodies.requests import requests_body
from churnguard.api.reader import Reader
from churnguard.core import requests as reqs
from churnguard.core.config import Settings
from churnguard.core.db import DatabaseUnavailable, connect
from churnguard.core.paths import Paths

JSON = "application/json"


def build_router(settings: Settings, paths: Paths, database_name: str) -> APIRouter:
    router = APIRouter(prefix="/api")

    def _connect():
        return connect(settings, "read", settings.database(database_name), autocommit=True)

    def reader() -> Iterator[Reader]:
        try:
            conn = _connect()
        except DatabaseUnavailable as exc:
            raise HTTPException(503, f"database: {type(exc).__name__}") from None
        try:
            yield Reader(conn, paths)
        finally:
            conn.close()

    DbReader = Annotated[Reader, Depends(reader)]

    @router.get("/health")
    def health() -> dict:
        try:
            conn = _connect()
        except DatabaseUnavailable:
            return {"ok": True, "version": __version__, "database": "unavailable", "model": None}
        with conn:
            row = Reader(conn, paths).one(
                "SELECT version, decision_threshold AS threshold, medium_floor FROM model_versions "
                "WHERE stage = 'production'"
            )
        return {"ok": True, "version": __version__, "database": "ok", "model": row}

    @router.get("/overview")
    def get_overview(r: DbReader):
        return overview.overview_body(r)

    @router.get("/runs")
    def get_runs(r: DbReader):
        return runs.runs_body(r)

    @router.get("/runs/{run_id}")
    def get_run(run_id: str, r: DbReader):
        body = runs.run_detail(r, run_id)
        if body is None:
            raise HTTPException(404, f"no run {run_id}")
        return body

    @router.get("/runs/{run_id}/replay")
    def get_replay(run_id: str, r: DbReader):
        try:
            body = replay.replay_body(r, run_id)
        except replay.RunStillRunning:
            raise HTTPException(409, "the run is still running") from None
        if body is None:
            raise HTTPException(404, f"no run {run_id}")
        return body

    @router.post("/run", status_code=202)
    async def post_run(request: Request):
        if request.headers.get("content-type", "").split(";")[0].strip() != JSON:
            raise HTTPException(415, "send the request as application/json")
        try:
            body = await request.json()
        except ValueError:
            raise HTTPException(400, "the body is not JSON") from None
        try:
            reqs.submit_request(paths.requests_dir, body)
        except reqs.BadRequest as exc:
            raise HTTPException(400, str(exc)) from None
        except reqs.RequestExists as exc:
            raise HTTPException(409, str(exc)) from None
        return {"requested": True}

    @router.get("/requests")
    def get_requests():
        return requests_body(paths)

    @router.get("/training")
    def get_training(r: DbReader):
        return training.training_body(r)

    @router.get("/eda")
    def get_eda(r: DbReader):
        return training.eda_body(r)

    @router.get("/model")
    def get_model(r: DbReader):
        return model.model_body(r)

    @router.get("/risk")
    def get_risk(r: DbReader):
        return risk.risk_body(r)

    @router.get("/trend")
    def get_trend(r: DbReader):
        return model.trend_body(r)

    @router.get("/monitoring")
    def get_monitoring(r: DbReader):
        return monitoring.monitoring_body(r)

    @router.get("/cohorts")
    def get_cohorts(r: DbReader):
        return model.cohorts_body(r)

    @router.get("/db/schema")
    def get_schema(r: DbReader):
        return database.schema_body(r)

    @router.get("/db/{name}")
    def get_rows(r: DbReader, name: str, limit: Annotated[int, Query()] = database.ROW_LIMIT, run: str | None = None):
        try:
            return database.rows_body(r, name, limit, run)
        except database.UnknownObject:
            raise HTTPException(404, f"{name} is not one of the console's tables or views") from None
        except database.BadRows as exc:
            raise HTTPException(400, str(exc)) from None

    @router.get("/lineage/{prediction_id}")
    def get_lineage(prediction_id: int, r: DbReader):
        row = database.lineage_body(r, prediction_id)
        if row is None:
            raise HTTPException(404, f"no prediction {prediction_id}")
        return row

    @router.api_route("/{rest:path}", methods=["GET", "POST"], include_in_schema=False)
    def unknown(rest: str):
        raise HTTPException(404, "no such endpoint")

    return router
