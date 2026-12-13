import json as _json
from io import StringIO

import pytest

from churnguard.cli import build_parser, main
from churnguard.core.manifest import Manifest
from churnguard.core.paths import Paths


def test_to_accepts_every_stage_spelling():
    parser = build_parser()
    for ref in ("3", "stage3", "stage3-feature_engineering"):
        assert parser.parse_args(["train", "--to", ref]).to == 3


def test_to_refuses_a_non_training_stage(capsys):
    with pytest.raises(SystemExit):
        build_parser().parse_args(["train", "--to", "stage6"])
    assert "not a training stage" in capsys.readouterr().err


def test_status_prints_the_stage_table(tmp_path):
    run_dir = tmp_path / "runs" / "20261220-101500_training_3f9a2c1d"
    for number, name, level in ((0, "stage0-ingest", "ok"), (1, "stage1-data_cleaning", "warn")):
        m = Manifest(
            stage=name,
            stage_number=number,
            run_id=run_dir.name,
            run_kind="training",
            batch_run_id="b",
            started_at="t",
            status="completed",
            level=level,
            duration_ms=900,
        )
        if level == "warn":
            m.warnings.append("duplicate-customer leak")
        (run_dir / name).mkdir(parents=True)
        m.write(run_dir / name)
    out = StringIO()
    assert main(["status"], out=out, paths=Paths(work=tmp_path)) == 0
    assert out.getvalue().splitlines() == [
        "run 20261220-101500_training_3f9a2c1d",
        "  stage0-ingest                OK          0.9 s",
        "  stage1-data_cleaning         WARN        0.9 s   duplicate-customer leak",
    ]


def test_status_without_runs(tmp_path):
    out = StringIO()
    assert main(["status"], out=out, paths=Paths(work=tmp_path)) == 1
    assert "no runs yet" in out.getvalue()


def test_reset_needs_yes():
    out = StringIO()
    assert main(["db", "reset-training-data"], out=out) == 1
    assert "refusing without --yes" in out.getvalue()


def test_database_problems_are_one_line_errors(monkeypatch):
    monkeypatch.setenv("CHURNGUARD_PG_PORT", "1")  # nothing listens there; without .env it is a settings error
    out = StringIO()
    assert main(["db", "migrate"], out=out) == 1
    assert out.getvalue().startswith("error: ") and "Traceback" not in out.getvalue()


def test_test_golden_parses_a_version():
    args = build_parser().parse_args(["test-golden", "--version", "v1.0.0"])
    assert (args.command, args.version) == ("test-golden", "v1.0.0")


def _fake_run(tmp_path):
    run = tmp_path / "runs" / "20261220-101500_training_3f9a2c1d"
    (run / "stage4-training").mkdir(parents=True)
    (run / "stage5-evaluation_registry").mkdir(parents=True)
    (run / "stage4-training" / "thresholds.json").write_text(_json.dumps({"decision_threshold": 0.26}))
    (run / "stage4-training" / "train_val_metrics.json").write_text(
        _json.dumps({"train_auc": 0.999, "val": {"auc_roc": 0.93}})
    )
    (run / "stage5-evaluation_registry" / "test_metrics.json").write_text(_json.dumps({"test": {"auc_roc": 0.91}}))
    (run / "stage5-evaluation_registry" / "gate_results.json").write_text(_json.dumps({"passed": True}))
    return run


def test_pin_golden_writes_the_file_once(tmp_path):
    from churnguard.core.paths import Paths

    _fake_run(tmp_path)
    paths = Paths(repo=tmp_path, work=tmp_path)
    out = StringIO()
    assert main(["pin-golden", "v2.0.0"], out=out, paths=paths) == 0
    pinned = _json.loads((tmp_path / "tests/golden/v2.0.0/metrics.json").read_text())
    assert list(pinned) == ["version", "algorithm", "threshold", "val", "test", "gates", "train_auc", "pinned_from"]
    assert pinned["threshold"] == 0.26 and pinned["pinned_from"] == "20261220-101500_training_3f9a2c1d"
    assert main(["pin-golden", "v2.0.0"], out=StringIO(), paths=paths) == 1


def test_pin_golden_needs_a_finished_run(tmp_path):
    from churnguard.core.paths import Paths

    out = StringIO()
    assert main(["pin-golden", "v2.0.0"], out=out, paths=Paths(repo=tmp_path, work=tmp_path)) == 1
    assert "no finished training run" in out.getvalue()


def test_promote_and_score_are_commands():
    from churnguard.cli import build_parser

    args = build_parser().parse_args(["promote", "v2.0.0", "--reason", "demo"])
    assert args.version == "v2.0.0" and args.actor == "cli" and args.reason == "demo"
    args = build_parser().parse_args(["score", "landing/incoming/customers_2027-01-19.csv", "--pace", "1"])
    assert args.file.endswith(".csv") and args.pace == 1.0


def test_simulate_and_run_scenario_flags():
    from churnguard.cli import build_parser

    args = build_parser().parse_args(["simulate", "--scenario", "data_drift", "--reset"])
    assert (args.scenario, args.reset, args.database) == ("data_drift", True, "main")
    args = build_parser().parse_args(["run", "--scenario", "silent_decay", "--promote-when-none"])
    assert args.scenario == "silent_decay" and args.promote_when_none
    assert build_parser().parse_args(["run"]).scenario == "steady"
    with pytest.raises(SystemExit):
        build_parser().parse_args(["simulate", "--scenario", "resend"])


def test_cli_scenarios_match_the_simulator():
    from churnguard.cli import SCENARIO_CHOICES
    from churnguard.simulator.scenarios import SCENARIOS

    assert SCENARIO_CHOICES == SCENARIOS


def test_serve_api_defaults_to_localhost():
    from churnguard.cli import build_parser

    args = build_parser().parse_args(["serve-api"])
    assert (args.host, args.port, args.database) == ("127.0.0.1", 8000, "main")
