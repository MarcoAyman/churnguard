"""Command line: python -m churnguard train|run|score|promote|watch|simulate|serve-api|export|status|db|
test-golden|pin-golden."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from typing import TextIO

from churnguard.core.config import SettingsError
from churnguard.core.paths import Paths
from churnguard.core.stages import RUN_KINDS, STAGES, get_stage

SCENARIO_CHOICES = ("steady", "data_drift", "silent_decay", "broken_file")  # simulator.scenarios.SCENARIOS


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
    for name, text in (
        ("train", "training run: stages 0 to 5"),
        ("run", "Run project: training, then the simulator's next month, its labels and scoring runs"),
    ):
        sp = sub.add_parser(name, help=text)
        sp.add_argument("--tune", action="store_true", help="Optuna re-tune; registers the next free minor version")
        sp.add_argument("--pace", type=float, default=0.0, metavar="SECONDS", help="pause after each step line")
        sp.add_argument("--no-mlflow", action="store_true", help="do not log to MLflow")
        if name == "run":
            sp.add_argument("--scenario", choices=SCENARIO_CHOICES, default="steady", help="simulator scenario")
            sp.add_argument(
                "--promote-when-none",
                action="store_true",
                help="promote this run's model only when no model is in production",
            )
        if name == "train":
            sp.add_argument(
                "--to",
                type=_training_stage,
                default=None,
                metavar="N",
                help="stop after stage N (3, stage3 or stage3-feature_engineering)",
            )
    promote = sub.add_parser("promote", help="move a staging model to production (archives the current one)")
    promote.add_argument("version")
    promote.add_argument("--actor", default="cli")
    promote.add_argument("--reason", default="promoted from the command line")
    promote.add_argument("--database", choices=["main", "test"], default="main")
    score = sub.add_parser("score", help="stages 6 to 8 for a customers file, 7 to 8 for an outcomes file")
    score.add_argument("file")
    score.add_argument("--pace", type=float, default=0.0, metavar="SECONDS")
    score.add_argument("--database", choices=["main", "test"], default="main")
    watch = sub.add_parser("watch", help="reap stale runs, then run requests and landed files as they arrive")
    watch.add_argument("--interval", type=float, default=1.0)
    watch.add_argument("--once", action="store_true", help="one poll, then exit (tests)")
    watch.add_argument("--pace", type=float, default=0.0, metavar="SECONDS", help="pace for file-arrival runs")
    watch.add_argument("--database", choices=["main", "test"], default="main")
    sim = sub.add_parser("simulate", help="write the next simulated month to landing/incoming/")
    sim.add_argument("--scenario", choices=SCENARIO_CHOICES, default="steady")
    sim.add_argument("--reset", action="store_true", help="delete data/sim/ first (new ids)")
    sim.add_argument("--database", choices=["main", "test"], default="main")
    api = sub.add_parser(
        "serve-api", help="the console and its API: /api/*, /health, /predict, the web app (read role, 127.0.0.1)"
    )
    api.add_argument("--host", default="127.0.0.1")
    api.add_argument("--port", type=int, default=8000)
    api.add_argument("--database", choices=["main", "test"], default="main")
    exp = sub.add_parser("export", help="the console's static snapshot -> web/public/data/ (read role)")
    exp.add_argument("--database", choices=["main", "test"], default="main")
    exp.add_argument("--out", default=None, help="target folder (default: web/public/data)")
    status = sub.add_parser("status", help="stage table of a run, read from its manifests")
    status.add_argument("run_id", nargs="?")
    golden = sub.add_parser("test-golden", help="golden run: v1.0.0 on all 5,630 rows, bit for bit")
    golden.add_argument("--version", default="v1.0.0")
    pin = sub.add_parser("pin-golden", help="write tests/golden/<version>/metrics.json from a finished run")
    pin.add_argument("version")
    pin.add_argument("--run", dest="run_id", default=None, help="run id (default: newest run with stage 5)")
    pin.add_argument("--force", action="store_true", help="overwrite an existing golden file")
    rep = sub.add_parser("report-numbers", help="README numbers from real runs (docs/results/latest.json)")
    rep.add_argument("--write", action="store_true", help="write docs/results/latest.json and the README block")
    rep.add_argument("--database", choices=["main", "test"], default="main")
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

    options = RunOptions(
        tune=args.tune,
        to_stage=getattr(args, "to", None),
        pace_seconds=args.pace,
        mlflow=not args.no_mlflow,
        command=command,
    )
    if command == "project":
        options = replace(options, scenario=args.scenario)
        return run_project(options, promote_when_none=args.promote_when_none, out=out, paths=paths).exit_code
    return run_training(options, out=out, paths=paths).exit_code


def _cmd_simulate(args: argparse.Namespace, out: TextIO, paths: Paths) -> int:
    from churnguard.core.config import load_settings
    from churnguard.simulator.drops import reset, simulate_next_month

    if args.reset:
        reset(paths)
    for path in simulate_next_month(args.scenario, settings=load_settings(), paths=paths, database=args.database):
        print(f"wrote {paths.rel(path)}", file=out)
    return 0


def _cmd_promote(args: argparse.Namespace, out: TextIO) -> int:
    from churnguard.core.config import load_settings
    from churnguard.core.db import connect
    from churnguard.core.registry import PromotionError, production_row, promote

    s = load_settings()
    with connect(s, "app", s.database(args.database)) as conn:
        current = production_row(conn)
        if current is not None and current["version"] == args.version:
            print(f"{args.version} is already in production", file=out)
            return 0
        try:
            promote(conn, args.version, args.actor, args.reason)
        except PromotionError as exc:
            print(f"error: {exc}", file=out)
            return 1
    print(f"{args.version} is now in production" + (f"; {current['version']} archived" if current else ""), file=out)
    return 0


def _cmd_score(args: argparse.Namespace, out: TextIO, paths: Paths) -> int:
    from pathlib import Path

    from churnguard.core.runner import RunOptions, run_scoring

    options = RunOptions(pace_seconds=args.pace, database=args.database, command=f"score FILE={args.file}")
    return run_scoring(Path(args.file), options, paths=paths, out=out).exit_code


def _cmd_serve_api(args: argparse.Namespace, out: TextIO, paths: Paths) -> int:
    import uvicorn

    from churnguard.api.main import create_app

    uvicorn.run(create_app(paths=paths, database=args.database), host=args.host, port=args.port, log_level="info")
    return 0


def _cmd_export(args: argparse.Namespace, out: TextIO, paths: Paths) -> int:
    from pathlib import Path

    from churnguard.api.export import NothingToExport, write_export
    from churnguard.api.reader import Reader
    from churnguard.core.config import READ_SETTINGS, load_settings

    target = Path(args.out) if args.out else paths.repo / "web" / "public" / "data"
    try:
        with Reader.open(load_settings(required=READ_SETTINGS), args.database, paths) as reader:
            write_export(reader, target)
    except NothingToExport as exc:
        print(f"nothing exported: {exc}", file=out)
        return 1
    print(f"console snapshot written to {paths.rel(target)}", file=out)
    return 0


def _cmd_watch(args: argparse.Namespace, out: TextIO, paths: Paths) -> int:
    from churnguard.core.config import load_settings
    from churnguard.watch import Watcher

    w = Watcher(paths=paths, settings=load_settings(), database=args.database, out=out, pace_seconds=args.pace)
    w.run_forever(args.interval, max_polls=1 if args.once else None)
    return 0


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


def _cmd_pin_golden(args: argparse.Namespace, out: TextIO, paths: Paths) -> int:
    import json

    from churnguard.stages.stage5_evaluation_registry.golden import golden_block

    runs = (
        sorted(
            p
            for p in paths.runs_dir.glob("*_training_*")
            if (p / "stage5-evaluation_registry" / "test_metrics.json").exists()
        )
        if paths.runs_dir.exists()
        else []
    )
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
    block = golden_block(
        args.version,
        "xgboost",
        json.loads((s4 / "thresholds.json").read_text())["decision_threshold"],
        tv["val"],
        json.loads((s5 / "test_metrics.json").read_text())["test"],
        json.loads((s5 / "gate_results.json").read_text()),
    )
    block.update(train_auc=tv["train_auc"], pinned_from=run.name)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(block, indent=2) + "\n", encoding="utf-8")
    print(f"pinned {paths.rel(target)} from run {run.name}", file=out)
    return 0


def _cmd_db(args: argparse.Namespace, out: TextIO, paths: Paths) -> int:
    if args.db_command == "reset-training-data" and not args.yes:
        print("refusing without --yes: this empties training_rows and feature_stats (development only)", file=out)
        return 1
    from churnguard.core.config import load_settings
    from churnguard.core.db import apply_migrations, ensure_database, reset_training_data

    s = load_settings()
    if args.db_command == "migrate":
        for which in ["main", "test", "golden"] if args.database == "all" else [args.database]:
            name = s.database(which)
            created = ensure_database(s, name)
            applied = apply_migrations(s, name, paths.migrations_dir)
            listed = f": {', '.join(applied)}" if applied else ""
            print(f"{name}: {'created, ' if created else ''}{len(applied)} migration(s) applied{listed}", file=out)
        return 0
    name = s.database(args.database)
    counts = reset_training_data(s, name)
    print(
        f"{name}: emptied training_rows ({counts['training_rows']} rows) and feature_stats "
        f"({counts['feature_stats']} rows); now run `make train`",
        file=out,
    )
    return 0


def _cmd_report_numbers(args: argparse.Namespace, out: TextIO, paths: Paths) -> int:
    import json

    from churnguard.core.config import load_settings
    from churnguard.core.db import connect
    from churnguard.core.manifest import to_jsonable
    from churnguard.core.results import collect, render, replace_block

    s = load_settings()
    with connect(s, "read", s.database(args.database)) as conn:
        results = to_jsonable(collect(conn, paths))
    block = render(results)
    print(block, file=out)
    if args.write:
        target = paths.repo / "docs" / "results" / "latest.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        readme = paths.repo / "README.md"
        readme.write_text(replace_block(readme.read_text(encoding="utf-8"), block), encoding="utf-8")
        print(f"wrote {target.relative_to(paths.repo)} and the README results block", file=out)
    return 0


def main(argv: list[str] | None = None, out: TextIO | None = None, paths: Paths | None = None) -> int:
    out = out or sys.stdout
    paths = paths or Paths.from_env()
    args = build_parser().parse_args(argv)
    from churnguard.core.db import DatabaseUnavailable, RunLocked
    from churnguard.core.landing import LandingError

    try:
        if args.command == "train":
            return _cmd_train(args, out, paths, "train")
        if args.command == "run":
            return _cmd_train(args, out, paths, "project")
        if args.command == "promote":
            return _cmd_promote(args, out)
        if args.command == "score":
            return _cmd_score(args, out, paths)
        if args.command == "watch":
            return _cmd_watch(args, out, paths)
        if args.command == "serve-api":
            return _cmd_serve_api(args, out, paths)
        if args.command == "export":
            return _cmd_export(args, out, paths)
        if args.command == "simulate":
            return _cmd_simulate(args, out, paths)
        if args.command == "status":
            return _cmd_status(args, out, paths)
        if args.command == "db":
            return _cmd_db(args, out, paths)
        if args.command == "report-numbers":
            return _cmd_report_numbers(args, out, paths)
        if args.command == "test-golden":
            from churnguard.core.runner import run_golden

            return run_golden(args.version, out=out, paths=paths).exit_code
        if args.command == "pin-golden":
            return _cmd_pin_golden(args, out, paths)
    except (SettingsError, DatabaseUnavailable, RunLocked, LandingError) as exc:
        print(f"error: {exc}", file=out)
        return 1
    return 1
