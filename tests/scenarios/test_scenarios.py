"""P4 acceptance (RESTRUCTURE_PLAN.md 10.1, STAGE_PIPELINE_PLAN.md 5.7 MEASURES). Each scenario starts from a
fresh simulator state on the promoted v2.0.0 in the test DB. Measured values are printed (-s) and copied into
config/pipeline.yaml comments by hand once, then the README block reads them from runs (Task F10)."""

import io

import pytest

from churnguard.core.db import connect
from churnguard.core.paths import Paths
from churnguard.core.runner import RunOptions, run_next_month
from churnguard.simulator.drops import reset

pytestmark = [pytest.mark.scenario, pytest.mark.db, pytest.mark.data]


def _month(promoted_model, settings, scenario):
    paths = Paths(work=promoted_model.work)
    return run_next_month(
        RunOptions(database="test", scenario=scenario, mlflow=False), settings=settings, paths=paths, out=io.StringIO()
    )


def _monitor(settings, test_db, run_id):
    with connect(settings, "read", test_db) as conn:
        return {
            (m, s, k): (v, st, ref)
            for m, s, k, v, st, ref in conn.execute(
                "SELECT monitor::text, subject, metric, value, status::text, reference_value FROM monitor_results "
                "WHERE batch_run_id = %s",
                (run_id,),
            )
        }


def _drift_summary(label, rows):
    psi = {k[1]: (round(v[0], 4), v[1]) for k, v in rows.items() if k[0] == "data_drift"}
    top = max(psi.items(), key=lambda kv: kv[1][0])
    pred = {
        k[2]: (None if v[0] is None else round(v[0], 4), v[1]) for k, v in rows.items() if k[0] == "prediction_drift"
    }
    flagged = [v for k, v in rows.items() if k[2] == "unseen_share" or k[2] == "quarantine_rate"]
    print(
        f"\n{label}: max PSI {top[0]} {top[1]}; prediction {pred}; schema {[(round(v[0], 4), v[1]) for v in flagged]}"
    )
    return psi


def _perf_summary(label, rows):
    perf = {k[2]: (None if v[0] is None else round(v[0], 4), v[1]) for k, v in rows.items() if k[0] == "performance"}
    print(f"\n{label}: {perf}")
    return perf


@pytest.fixture
def fresh(promoted_model):
    reset(Paths(work=promoted_model.work))
    yield
    reset(Paths(work=promoted_model.work))


def test_steady(fresh, promoted_model, settings, test_db):
    """Stationary for three drops: churners leave by their source label (tenure-0 churners during onboarding, never
    scored or graded) and each leaver is replaced by a comparable new customer (joiner_mix: like_for_like). Every
    month: scoring exit 0, PSI and schema none, flagged share none; the cohorts graded in months 1 and 2: recall and
    precision none, labels exit 0. Measured values: config/pipeline.yaml simulator comment."""
    for month in range(3):
        result = _month(promoted_model, settings, "steady")
        rows = _monitor(settings, test_db, result.scoring.batch_run_id)
        psi = _drift_summary(f"steady month {month} scoring", rows)
        flagged, flagged_status, reference = rows[("prediction_drift", "score", "flagged_share")]
        print(f"steady month {month} flagged share {flagged:.4f} vs reference {reference:.4f} ({flagged_status})")
        assert result.scoring.exit_code == 0, [k for k, v in rows.items() if v[1] in ("warning", "critical")]
        assert {s for _, s in psi.values()} <= {"none", "insufficient_data"}, psi
        assert all(v[1] == "none" for k, v in rows.items() if k[0] == "schema_drift"), rows
        assert flagged_status == "none", (flagged, reference)
        if month:
            graded = _monitor(settings, test_db, result.labels.batch_run_id)
            _perf_summary(f"steady month {month} labels", graded)
            quality = {k: v for k, v in graded.items() if k[0] == "performance" and k[2] in ("recall", "precision")}
            assert quality and all(v[1] == "none" for v in quality.values()), quality
            assert result.labels.exit_code == 0


def test_data_drift(fresh, promoted_model, settings, test_db):
    """An acquisition-mix shift: tenure max(1, floor(t / 2)) for 60 % of tenured rows, 30 % COD, 3 % unseen BNPL; days
    since the last order unchanged. Tenure PSI critical, BNPL unseen-share warning, exit 2, and the shorter tenures
    raise the flagged share above the reference."""
    month = _month(promoted_model, settings, "data_drift")
    rows = _monitor(settings, test_db, month.scoring.batch_run_id)
    _drift_summary("data_drift month 0 scoring", rows)
    print({k: v for k, v in rows.items() if v[1] not in ("none", "insufficient_data")})
    flagged, _, reference = rows[("prediction_drift", "score", "flagged_share")]
    print(f"\ndata_drift flagged share {flagged:.4f} vs reference {reference:.4f}; exit {month.exit_code}")
    assert rows[("data_drift", "tenure_months", "psi")][1] == "critical"
    assert rows[("data_drift", "day_since_last_order", "psi")][1] == "none"
    assert rows[("schema_drift", "preferred_payment_mode", "unseen_share")][1] == "warning"
    assert month.exit_code == 2
    assert flagged > reference


def test_silent_decay(fresh, promoted_model, settings, test_db):
    change = _month(promoted_model, settings, "silent_decay")
    _drift_summary("silent_decay month 0 scoring", _monitor(settings, test_db, change.scoring.batch_run_id))
    assert change.exit_code == 0  # month of change: all green
    later = _month(promoted_model, settings, "steady")
    perf = _perf_summary("silent_decay month 1 labels", _monitor(settings, test_db, later.labels.batch_run_id))
    psi = _drift_summary("silent_decay month 1 scoring", _monitor(settings, test_db, later.scoring.batch_run_id))
    assert perf["recall"][1] in ("warning", "critical")
    assert {s for _, s in psi.values()} <= {"none", "insufficient_data"}, psi
    with connect(settings, "read", test_db) as conn:
        a7 = conn.execute(
            "SELECT message FROM pipeline_events WHERE batch_run_id = %s AND step = 'alert' AND message LIKE 'A7%%'",
            (later.labels.batch_run_id,),
        ).fetchall()
    print(f"\nsilent_decay A7: {a7}")
    assert a7 and a7[0][0].endswith("retrain suggested")


def test_broken_file(fresh, promoted_model, settings, test_db):
    month = _month(promoted_model, settings, "broken_file")
    assert month.scoring.status == "failed" and month.scoring.failed_stage == "stage6-batch_scoring"
    assert month.exit_code == 1
    paths = Paths(work=promoted_model.work)
    rejected = sorted(paths.rejected_dir.glob("customers_*.csv"))
    assert rejected
    print(
        f"\nbroken_file: {rejected[-1].name}: {(rejected[-1].parent / (rejected[-1].name + '.reason.txt')).read_text()}"
    )
    with connect(settings, "read", test_db) as conn:
        a2 = conn.execute(
            "SELECT message FROM pipeline_events WHERE batch_run_id = %s AND message LIKE 'A2%%'",
            (month.scoring.batch_run_id,),
        ).fetchall()
    assert a2 and "Order" in a2[0][0]
