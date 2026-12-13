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
    """PSI and schema none for three drops; months 0 and 1 all green; the month 0 cohort graded none. Month 2 is
    only recorded (measured E11, no listed knob targets either):
    - flagged share 0.127, 0.101, 0.082 against the 0.133 reference (ratio 0.61, A6 warning in month 2):
      churners leave at hazard 1.0 and joiners bring back only the pool's churn share;
    - the month 1 cohort's recall is 0.513 (A7): the test split's tenure-0 churners turn scoreable at tenure 1
      with profiles the model never trained on (tenure-0 rows are never scored)."""
    for month in range(3):
        result = _month(promoted_model, settings, "steady")
        rows = _monitor(settings, test_db, result.scoring.batch_run_id)
        psi = _drift_summary(f"steady month {month} scoring", rows)
        assert {s for _, s in psi.values()} <= {"none", "insufficient_data"}, psi
        assert all(v[1] == "none" for k, v in rows.items() if k[0] == "schema_drift"), rows
        if month < 2:
            assert result.scoring.exit_code == 0, [k for k, v in rows.items() if v[1] in ("warning", "critical")]
        if month:
            perf = _perf_summary(
                f"steady month {month} labels", _monitor(settings, test_db, result.labels.batch_run_id)
            )
            if month == 1:
                assert perf["recall"][1] == "none" and perf["precision"][1] == "none", perf
                assert result.labels.exit_code == 0


def test_data_drift(fresh, promoted_model, settings, test_db):
    month = _month(promoted_model, settings, "data_drift")
    rows = _monitor(settings, test_db, month.scoring.batch_run_id)
    _drift_summary("data_drift month 0 scoring", rows)
    print({k: v for k, v in rows.items() if v[1] not in ("none", "insufficient_data")})
    assert rows[("data_drift", "tenure_months", "psi")][1] == "critical"
    assert rows[("schema_drift", "preferred_payment_mode", "unseen_share")][1] == "warning"
    assert month.exit_code == 2
    flagged, _, reference = rows[("prediction_drift", "score", "flagged_share")]
    print(f"\ndata_drift flagged share {flagged:.4f} vs reference {reference:.4f}")


@pytest.mark.xfail(
    strict=True,
    reason="design expects flagged share up, but v2.0.0 learned that more days since the last order means LESS "
    "churn: the scenario's +5 days outweighs halved tenure and more COD (measured E11). No listed knob fixes it; "
    "the scenario definition is Marco's call",
)
def test_data_drift_flagged_share_up(fresh, promoted_model, settings, test_db):
    month = _month(promoted_model, settings, "data_drift")
    flagged, _, reference = _monitor(settings, test_db, month.scoring.batch_run_id)[
        ("prediction_drift", "score", "flagged_share")
    ]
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
