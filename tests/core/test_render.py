from io import StringIO

from churnguard.core.render import (
    TerminalRenderer,
    blocked_lines,
    fmt_duration,
    fmt_int,
    fmt_shape,
    footer_done,
    footer_failed,
    header_line,
    labelled,
    run_header,
    step_line,
    summary_lines,
)
from churnguard.core.stages import get_stage


def test_formatters():
    assert (fmt_int(5630), fmt_duration(914), fmt_shape(1471, 21), fmt_shape(None, 3)) == (
        "5,630",
        "0.9 s",
        "1,471 x 21",
        "",
    )
    # under a tenth of a second the one-decimal text would read "0.0 s"
    assert (fmt_duration(99), fmt_duration(0), fmt_duration(100)) == ("<0.1 s", "<0.1 s", "0.1 s")


def test_lines_match_the_design_examples():
    # The reference terminal lines, pinned character for character.
    assert header_line("stage1-data_cleaning", "training 2 of 6") == (
        "--- stage1-data_cleaning ---------------------------------------------- training 2 of 6"
    )
    assert header_line("stage5-evaluation_registry", "training 6 of 6") == (
        "--- stage5-evaluation_registry ---------------------------------------- training 6 of 6"
    )
    assert step_line("dedupe_id", "0 removed") == "  .. dedupe_id                0 removed"
    assert labelled("next", "stage2-eda reads x") == "  next    stage2-eda reads x"


def test_summary_lines_for_a_warn_stage():
    manifest = {
        "stage": "stage1-data_cleaning",
        "status": "completed",
        "level": "warn",
        "duration_ms": 914,
        "error": None,
        "inputs": [
            {
                "kind": "file",
                "path": "stage0-ingest/raw.parquet",
                "rows": 5630,
                "columns": 20,
                "sha256": "7c1e" + "0" * 60,
            }
        ],
        "outputs": [
            {"kind": "db", "table": "training_rows", "rows_written": 0, "verified_rows": 1471, "role": "truth"},
            {
                "kind": "file",
                "path": "clean.parquet",
                "rows": 1471,
                "columns": 21,
                "sha256": "41b0" + "0" * 60,
                "role": "export",
                "primary": True,
            },
            {"kind": "file", "path": "cleaning_report.json", "sha256": "1" * 64, "role": "report"},
            {
                "kind": "file",
                "path": "duplicate_families.csv",
                "rows": 4159,
                "columns": 6,
                "sha256": "9" * 64,
                "role": "report",
            },
        ],
        "next": [{"stage": "stage2-eda", "reads": ["training_rows (split = train, 1,029 rows)"]}],
        "warnings": ["duplicate-customer leak: 4,159 copies removed, 1,471 customers kept"],
    }
    assert summary_lines(manifest) == [
        "  input   stage0-ingest/raw.parquet                 5,630 x 20   sha256 7c1e...",
        "  output  stage1-data_cleaning/clean.parquet        1,471 x 21   sha256 41b0...",
        "  wrote   cleaning_report.json, duplicate_families.csv (4,159 rows), training_rows verified (1,471 rows)",
        "  next    stage2-eda reads training_rows (split = train, 1,029 rows)",
        "  status  WARN   0.9 s   duplicate-customer leak: 4,159 copies removed, 1,471 customers kept",
    ]


def test_a_failed_stage_shows_the_error_and_no_next():
    manifest = {
        "stage": "stage5-evaluation_registry",
        "status": "failed",
        "level": "error",
        "duration_ms": 500,
        "inputs": [],
        "warnings": [],
        "outputs": [{"kind": "file", "path": "golden_check.json", "sha256": "2" * 64, "role": "report"}],
        "next": [{"stage": "stage6-batch_scoring", "reads": ["model_versions"]}],
        "error": {
            "type": "GoldenMismatch",
            "message": "3 metrics differ from tests/golden/v2.0.0",
            "failed_step": "golden_check",
            "traceback_tail": [],
        },
    }
    assert summary_lines(manifest) == [
        "  error   GoldenMismatch: 3 metrics differ from tests/golden/v2.0.0",
        "  wrote   partial: golden_check.json",
        "  status  FAILED   0.5 s",
    ]


def test_run_header_blocked_lines_and_footers():
    assert run_header(
        "run project", "training", "20261220-101500_training_3f9a2c1d", "5e1d0b77" + "0" * 56, "45df6a0"
    ) == [
        "ChurnGuard run project   training 20261220-101500_training_3f9a2c1d   config 5e1d0b77   git 45df6a0",
        "run folder runs/20261220-101500_training_3f9a2c1d/",
    ]
    assert blocked_lines(
        ["stage6-batch_scoring", "stage7-monitoring", "stage8-reporting"], "stage5-evaluation_registry"
    ) == [
        "--- stage6-batch_scoring ---------------------------------------------- "
        "BLOCKED (stage5-evaluation_registry failed)",
        "--- stage7-monitoring ------------------------------------------------- BLOCKED",
        "--- stage8-reporting -------------------------------------------------- BLOCKED",
    ]
    assert footer_failed("20261221-090000_training_e5b8d210", "stage5-evaluation_registry", "make project") == (
        "run 20261221-090000_training_e5b8d210 FAILED at stage5-evaluation_registry, exit 1. Fix it, then: make project"
    )
    assert footer_done("r1", "warn", 0) == "run r1 finished WARN, exit 0"


def test_the_renderer_prints_live_steps():
    out = StringIO()
    r = TerminalRenderer(out)
    r.stage_header(get_stage(0), "training", 1, 2)
    r.step("check_file", "data/raw/E_Commerce_Dataset.xlsx  555,610 bytes")
    assert out.getvalue().splitlines() == [
        "--- stage0-ingest ----------------------------------------------------- training 1 of 2",
        "  .. check_file               data/raw/E_Commerce_Dataset.xlsx  555,610 bytes",
    ]
