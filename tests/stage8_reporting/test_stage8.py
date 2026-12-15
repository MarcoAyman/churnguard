import io

import pandas as pd
import pytest

from churnguard.core.db import connect
from churnguard.core.manifest import read_manifest
from churnguard.core.paths import Paths
from churnguard.core.runner import RunOptions, run_scoring
from ops_helpers import landed_customers_file, landed_outcomes_file

pytestmark = [pytest.mark.db, pytest.mark.data]
STAGE = "stage8-reporting"


@pytest.fixture(scope="module")
def full_runs(promoted_model, settings):
    paths = Paths(work=promoted_model.work)
    out = io.StringIO()
    scoring = run_scoring(
        landed_customers_file(settings, paths, as_of="2027-06-01", prefix="E8", bad_rows=0),
        RunOptions(database="test"),
        settings=settings,
        paths=paths,
        out=out,
    )
    labels = run_scoring(
        landed_outcomes_file(settings, paths, prefix="E8", scored_as_of="2027-06-01", observed_through="2027-07-01"),
        RunOptions(database="test"),
        settings=settings,
        paths=paths,
        out=out,
    )
    return scoring, labels, out.getvalue()


def test_a_scoring_run_completes_with_stage8_files(full_runs):
    scoring, _, text = full_runs
    assert scoring.status == "completed" and list(scoring.levels)[-1] == STAGE, text
    folder = scoring.run_dir / STAGE
    top = pd.read_csv(folder / "top20_at_risk.csv")
    assert list(top.columns) == [
        "rank",
        "customer_id",
        "probability",
        "tier",
        "reason_1",
        "reason_2",
        "reason_3",
        "rule_id",
        "action",
        "channel",
        "owner",
        "expected_loss_eur",
    ]
    assert 0 < len(top) <= 20 and set(top["tier"]) <= {"HIGH", "MEDIUM"} and top["rule_id"].notna().all()
    for name in ("call_list.csv", "campaign_sizes.csv", "onboarding_list.csv", "run_report.md"):
        assert (folder / name).exists(), name
    report = (folder / "run_report.md").read_text()
    assert "## stage6-batch_scoring" in report and "## stage7-monitoring" in report
    assert "waiting for labels: first results after 2027-07-01" in report
    m = read_manifest(folder / "manifest.json")
    assert m["metrics"]["exit_code"] == scoring.exit_code and "finished" in text
    assert m["metrics"]["onboarding"] == len(pd.read_csv(folder / "onboarding_list.csv"))
    sizes = read_manifest(folder / "manifest.json")["steps"]
    assert any(st["name"] == "campaign_sizes" and "(assumption, config/offers.yaml)" in st["detail"] for st in sizes)
    calls = pd.read_csv(folder / "call_list.csv")
    assert "share_high" not in m["metrics"]  # HIGH / scored lives in v_churn_trend; this one is the call list's
    assert m["metrics"]["high_share_of_call_list"] == pytest.approx((calls["tier"] == "HIGH").sum() / len(calls))
    assert any(i.get("path") == "config/offers.yaml" for i in m["inputs"])


def test_a_labels_run_writes_only_the_report(full_runs):
    labels = full_runs[1]
    assert labels.status == "completed"
    files = sorted(p.name for p in (labels.run_dir / STAGE).iterdir())
    assert files == ["manifest.json", "run_report.md"]
    report = (labels.run_dir / STAGE / "run_report.md").read_text()
    assert "## Cohort performance" in report and "## stage7-monitoring" in report


def test_offers_are_never_stored(full_runs, settings, test_db):
    with connect(settings, "read", test_db) as conn:
        cols = {
            r[0]
            for r in conn.execute("SELECT column_name FROM information_schema.columns WHERE table_schema = 'public'")
        }
    assert not {"rule_id", "offer", "action"} & cols
