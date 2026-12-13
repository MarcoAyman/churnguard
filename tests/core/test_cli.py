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
