"""The stage runner: one batch_runs row and one run folder per run, one subfolder and manifest per stage.

run_training() runs stages 0 to 5 (or up to --to N). Each stage module exposes run(ctx). The StageContext
records steps, inputs, outputs, metrics, decisions, checks and warnings into the stage manifest, writes a
pipeline_events row per step and prints the terminal block. A stage that raises ends FAILED; its manifest is
still written and every later stage prints BLOCKED.
"""

from __future__ import annotations

import contextlib
import importlib
import json
import shutil
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Protocol, TextIO

import churnguard
from churnguard.core.config import ModelConfig, Settings, load_model_config, load_pipeline_config, load_settings
from churnguard.core.events import EventSink, EventWriter, PgEventSink
from churnguard.core.hashing import code_sha256, git_info, sha256_file
from churnguard.core.landing import kind_of, move_rejected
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
    def open_run(
        self, run_type: str, triggered_by: str, config_sha256: str | None, code_version: str | None
    ) -> tuple: ...
    def set_run_dir(self, batch_run_id: str, run_dir: str) -> None: ...
    def close_completed(self, batch_run_id: str, model_version_id: int | None = None) -> None: ...
    def close_failed(
        self, batch_run_id: str, failed_stage: str | None, failed_step: str | None, message: str
    ) -> None: ...


@dataclass(frozen=True)
class RunOptions:
    tune: bool = False
    to_stage: int | None = None
    pace_seconds: float = 0.0
    database: str = "main"  # main | test | golden
    mlflow: bool = True
    config_overrides: Mapping | None = None
    command: str = "train"  # header label and the "Fix it, then: make <command>" footer
    source_file: str | None = None  # scoring and labels runs: the landed file
    triggered_by: str = "manual"  # manual | file_arrival (run_trigger enum)
    scenario: str = "steady"  # simulator scenario for run_project and run_next_month
    request_file: str | None = None  # claimed request; moved to runs/<run_id>/request.json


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

    def __init__(
        self,
        *,
        spec: StageSpec,
        run: RunInfo,
        paths: Paths,
        config: ModelConfig,
        settings: Settings | None,
        events: EventWriter,
        renderer: TerminalRenderer,
        manifest: Manifest,
    ) -> None:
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
        self.model_config: ModelConfig | None = None  # scoring and labels runs: config/model.yaml (mapping)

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

    def add_output_file(
        self, filename: str, *, role: str, rows: int | None = None, columns: int | None = None, primary: bool = False
    ) -> dict:
        entry = file_entry(
            self.out(filename), rel_path=filename, role=role, rows=rows, columns=columns, primary=primary
        )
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
            raise StageFailed(
                f"{stage_name}/{filename} sha256 {digest[:8]} differs from its manifest ({entry['sha256'][:8]})"
            )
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
            raise StageFailed(
                f"training_rows content sha256 {digest[:8]} differs from the stage1-data_cleaning "
                f"manifest ({entry['content_sha256'][:8]}); start a new run with make train"
            )
        try:
            parts = ordered_splits(frame, self.config.section("stage1-data_cleaning")["split"])
        except TrainingRowsMismatch as exc:
            raise StageFailed(str(exc)) from exc
        for name in splits:
            self.record_input(
                db_entry(
                    "training_rows",
                    from_stage="stage1-data_cleaning",
                    where=f"split = {name}",
                    rows=len(parts[name]),
                    columns=len(parts[name].columns),
                    content_sha256=digest,
                )
            )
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
            raise StageFailed(
                f"{spec.name} is not built yet: src/churnguard/stages/{spec.package}/stage.py is missing"
            ) from None
        raise


def code_info(paths: Paths) -> dict:
    package_dir = Path(churnguard.__file__).resolve().parent
    return {"code_sha256": code_sha256(package_dir), **git_info(paths.repo), "package_version": churnguard.__version__}


def _run_stage(
    spec: StageSpec,
    run: RunInfo,
    paths: Paths,
    config: ModelConfig,
    settings: Settings | None,
    events: EventWriter,
    renderer: TerminalRenderer,
    position: int,
    total: int,
    stage_loader: StageLoader,
    *,
    model_config: ModelConfig | None = None,
) -> tuple[Manifest, StageContext]:
    folder = paths.stage_dir(run.run_id, spec.name)
    folder.mkdir(parents=True)
    manifest = Manifest(
        stage=spec.name,
        stage_number=spec.number,
        run_id=run.run_id,
        run_kind=run.run_kind,
        batch_run_id=run.batch_run_id,
        started_at=utc_now_iso(),
        code=dict(run.code),
        config={
            "file": spec.config_files[0],
            "section": spec.name,
            "section_sha256": config.section_sha256(spec.name),
            "config_sha256": config.config_sha256,
        },
        environment=environment_info(),
    )
    ctx = StageContext(
        spec=spec,
        run=run,
        paths=paths,
        config=config,
        settings=settings,
        events=events,
        renderer=renderer,
        manifest=manifest,
    )
    ctx.model_config = model_config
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
    events.stage_end(
        spec.name, manifest.level, f"{spec.name} {manifest.status}{first_warning}", data, manifest.duration_ms
    )
    renderer.stage_summary(data)
    return manifest, ctx


@dataclass
class ProjectResult:
    training: RunResult | None
    labels: RunResult | None
    scoring: RunResult | None
    exit_code: int


def _db_handles(settings, options, run_store, event_sink):
    """Open one autocommit app connection for the run store and event sink when the caller gave none."""
    conn = None
    if run_store is None or event_sink is None:
        from churnguard.core.db import PgRunStore, connect

        settings = settings or load_settings()
        conn = connect(settings, "app", settings.database(options.database), autocommit=True)
        run_store = run_store or PgRunStore(conn)
        event_sink = event_sink or PgEventSink(conn)
    return settings, conn, run_store, event_sink


def _execute(
    kind: str,
    options: RunOptions,
    *,
    config: ModelConfig,
    model_config: ModelConfig | None,
    settings: Settings | None,
    paths: Paths,
    out: TextIO | None,
    run_store: RunStore | None,
    event_sink: EventSink | None,
    stage_loader: StageLoader,
) -> RunResult:
    """One run of any kind: lock, reap, open the batch_runs row, run the stages, close the row."""
    if options.to_stage is not None and options.to_stage not in RUN_KINDS[kind]:
        raise ValueError(f"--to {options.to_stage}: a {kind} run has stages {RUN_KINDS[kind]}")
    renderer = TerminalRenderer(out, options.pace_seconds)
    specs = [s for s in stages_for(kind) if options.to_stage is None or s.number <= options.to_stage]
    settings, conn, run_store, event_sink = _db_handles(settings, options, run_store, event_sink)
    code = code_info(paths)
    run_store.acquire_lock()
    batch_run_id, current = None, None
    try:
        reaped = run_store.reap_stale()
        batch_run_id, started_at = run_store.open_run(
            kind, options.triggered_by, config.config_sha256, code.get("git_sha")
        )
        run_id = make_run_id(kind, batch_run_id, started_at)
        run_dir = paths.run_dir(run_id)
        run_dir.mkdir(parents=True)
        run_store.set_run_dir(batch_run_id, f"runs/{run_id}/")
        if options.request_file:
            # shutil.move, not os.replace: in the watcher container landing/ and runs/ are separate bind mounts,
            # where a rename fails with EXDEV; move then copies and removes the claimed file.
            shutil.move(options.request_file, run_dir / "request.json")
        run = RunInfo(run_id, batch_run_id, kind, run_dir, options, code)
        events = EventWriter(event_sink, batch_run_id)
        for stale in reaped:
            events.reap(stale)
        renderer.lines(
            run_header(
                HEADER_LABEL.get(options.command, options.command),
                kind,
                run_id,
                config.config_sha256,
                code.get("git_sha"),
            )
        )
        levels: dict[str, str] = {}
        alert = False
        model_version_id = None
        for position, spec in enumerate(specs, start=1):
            current = spec.name
            manifest, ctx = _run_stage(
                spec,
                run,
                paths,
                config,
                settings,
                events,
                renderer,
                position,
                len(specs),
                stage_loader,
                model_config=model_config,
            )
            levels[spec.name] = manifest.level
            alert = alert or ctx.alert
            model_version_id = ctx.model_version_id or model_version_id
            if manifest.status == "failed":
                remaining = [s.name for s in specs if s.number > spec.number]
                if remaining:
                    renderer.lines(blocked_lines(remaining, spec.name))
                err = manifest.error or {}
                run_store.close_failed(batch_run_id, spec.name, err.get("failed_step"), err.get("message", "failed"))
                batch_run_id = None  # closed
                renderer.lines([footer_failed(run_id, spec.name, f"make {options.command}")])
                return RunResult(
                    run_id, run.batch_run_id, run_dir, "failed", EXIT_ERROR, levels, spec.name, model_version_id
                )
        current = None
        run_store.close_completed(batch_run_id, model_version_id)
        batch_run_id = None  # closed
        exit_code = EXIT_ALERT if alert else EXIT_OK
        worst = max(levels.values(), key=_LEVEL_RANK.__getitem__, default="ok")
        renderer.lines([footer_done(run_id, worst, exit_code)])
        return RunResult(run_id, run.batch_run_id, run_dir, "completed", exit_code, levels, None, model_version_id)
    except BaseException as exc:  # Ctrl-C or an error outside _run_stage: never leave the row on 'running'
        if batch_run_id is not None:
            with contextlib.suppress(Exception):
                run_store.close_failed(batch_run_id, current, None, f"{type(exc).__name__}: {exc}")
        raise
    finally:
        run_store.release_lock()
        if conn is not None:
            conn.close()


def run_training(
    options: RunOptions | None = None,
    *,
    settings: Settings | None = None,
    paths: Paths | None = None,
    out: TextIO | None = None,
    run_store: RunStore | None = None,
    event_sink: EventSink | None = None,
    stage_loader: StageLoader = load_stage_module,
) -> RunResult:
    options = options or RunOptions()
    paths = paths or Paths()
    if options.to_stage is not None and options.to_stage not in RUN_KINDS["training"]:
        raise ValueError(f"--to {options.to_stage}: a training run has stages 0 to 5")
    config = load_model_config(paths.model_config, options.config_overrides)
    return _execute(
        "training",
        options,
        config=config,
        model_config=None,
        settings=settings,
        paths=paths,
        out=out,
        run_store=run_store,
        event_sink=event_sink,
        stage_loader=stage_loader,
    )


def run_scoring(
    source_file: Path | str,
    options: RunOptions | None = None,
    *,
    settings: Settings | None = None,
    paths: Paths | None = None,
    out: TextIO | None = None,
    run_store: RunStore | None = None,
    event_sink: EventSink | None = None,
    stage_loader: StageLoader = load_stage_module,
) -> RunResult:
    """Stages 6 to 8 for a customers file, 7 to 8 for an outcomes file (the kind comes from the file name)."""
    paths = paths or Paths()
    options = options or RunOptions(command="score")
    command = "score" if options.command == RunOptions.command else options.command  # not the training default
    options = replace(options, source_file=str(source_file), command=command)
    config = load_pipeline_config(paths.pipeline_config, options.config_overrides)
    model_config = load_model_config(paths.model_config)
    return _execute(
        kind_of(source_file),
        options,
        config=config,
        model_config=model_config,
        settings=settings,
        paths=paths,
        out=out,
        run_store=run_store,
        event_sink=event_sink,
        stage_loader=stage_loader,
    )


Simulate = Callable[..., list[Path]]


def _default_simulate(scenario: str, *, settings: Settings | None, paths: Paths, database: str) -> list[Path]:
    from churnguard.simulator.drops import simulate_next_month  # built in Task E10

    return simulate_next_month(scenario, settings=settings, paths=paths, database=database)


def _worst_exit(results: Sequence[RunResult | None]) -> int:
    codes = [r.exit_code for r in results if r is not None]
    return EXIT_ERROR if EXIT_ERROR in codes else (EXIT_ALERT if EXIT_ALERT in codes else EXIT_OK)


def reject_after_failure(path: Path, result: RunResult, rejected_dir: Path) -> Path | None:
    """A failed scoring or labels run that left its file in landing/incoming/ moves it to landing/rejected/ with
    a reason, so the watcher does not run it again on every poll. A file the run already moved stays put."""
    if result.status != "failed" or not path.exists():
        return None
    reason = f"run {result.run_id} failed at {result.failed_stage}; fix the cause and land the file again"
    return move_rejected(path, rejected_dir, reason)


def _score_month(options, simulate, settings, paths, out, run_store, event_sink, stage_loader):
    files = simulate(options.scenario, settings=settings, paths=paths, database=options.database)
    follow = replace(options, request_file=None, to_stage=None, config_overrides=None)
    results: dict[str, RunResult] = {}
    for path in files:
        result = run_scoring(
            path,
            follow,
            settings=settings,
            paths=paths,
            out=out,
            run_store=run_store,
            event_sink=event_sink,
            stage_loader=stage_loader,
        )
        reject_after_failure(Path(path), result, paths.rejected_dir)
        results[kind_of(path)] = result
    return results.get("labels"), results.get("scoring")


def _write_project(training: RunResult, **fields: object) -> None:
    """runs/<training run>/project.json links a Run project's runs for the Pipeline run page: the training run,
    the labels and scoring runs of the simulated month, the status and the stage that blocked the rest."""
    path = training.run_dir / "project.json"
    data = {
        "format": "churnguard.project/1",
        "training": training.run_id,
        "labels": None,
        "scoring": None,
        "status": "running",
        "blocked_by": None,
    }
    if path.exists():
        data.update(json.loads(path.read_text(encoding="utf-8")))
    data.update(fields)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def run_project(
    options: RunOptions | None = None,
    *,
    promote_when_none: bool = False,
    simulate: Simulate | None = None,
    settings: Settings | None = None,
    paths: Paths | None = None,
    out: TextIO | None = None,
    run_store: RunStore | None = None,
    event_sink: EventSink | None = None,
    stage_loader: StageLoader = load_stage_module,
) -> ProjectResult:
    """Run project (decision 3): a training run, then the simulator drops the next month, then its labels run
    (when it has an outcomes file) and its scoring run, all under one held run lock. promote_when_none is the
    CLI's `run --promote-when-none` only; the console never promotes."""
    options = replace(options or RunOptions(), command="project")
    paths = paths or Paths()
    settings, conn, run_store, event_sink = _db_handles(settings, options, run_store, event_sink)
    run_store.acquire_lock()
    try:
        training = run_training(
            options,
            settings=settings,
            paths=paths,
            out=out,
            run_store=run_store,
            event_sink=event_sink,
            stage_loader=stage_loader,
        )
        if training.status == "failed":
            _write_project(training, status="failed", blocked_by=training.failed_stage)
            blocked = blocked_lines([s.name for s in stages_for("scoring")], training.failed_stage)
            TerminalRenderer(out, 0.0).lines(blocked)
            return ProjectResult(training, None, None, EXIT_ERROR)
        _write_project(training)
        if promote_when_none and training.model_version_id is not None:
            from churnguard.core.registry import promote_if_none

            note = promote_if_none(settings, options.database, training.model_version_id, actor="make project")
            TerminalRenderer(out, 0.0).lines([note])
        try:
            labels, scoring = _score_month(
                options, simulate or _default_simulate, settings, paths, out, run_store, event_sink, stage_loader
            )
        except BaseException:
            _write_project(training, status="failed")
            raise
        _write_project(
            training,
            status="completed" if scoring and scoring.status == "completed" else "failed",
            labels=labels.run_id if labels else None,
            scoring=scoring.run_id if scoring else None,
        )
        return ProjectResult(training, labels, scoring, _worst_exit([training, labels, scoring]))
    finally:
        run_store.release_lock()
        if conn is not None:
            conn.close()


def run_next_month(
    options: RunOptions | None = None,
    *,
    simulate: Simulate | None = None,
    settings: Settings | None = None,
    paths: Paths | None = None,
    out: TextIO | None = None,
    run_store: RunStore | None = None,
    event_sink: EventSink | None = None,
    stage_loader: StageLoader = load_stage_module,
) -> ProjectResult:
    """A scoring request (the watcher, from Pipeline run): simulate the next month, then the labels and scoring runs."""
    options = replace(options or RunOptions(), command="score")
    paths = paths or Paths()
    settings, conn, run_store, event_sink = _db_handles(settings, options, run_store, event_sink)
    run_store.acquire_lock()
    try:
        labels, scoring = _score_month(
            options, simulate or _default_simulate, settings, paths, out, run_store, event_sink, stage_loader
        )
        return ProjectResult(None, labels, scoring, _worst_exit([labels, scoring]))
    finally:
        run_store.release_lock()
        if conn is not None:
            conn.close()


def run_golden(
    version: str = "v1.0.0", *, settings: Settings | None = None, paths: Paths | None = None, out: TextIO | None = None
) -> RunResult:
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
