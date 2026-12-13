import json
import os
import time

import pytest

from churnguard.core.requests import (
    BadRequest,
    RequestExists,
    claim_request,
    pending_age_seconds,
    submit_request,
    validate_request,
)

GOOD = {"kind": "project", "tune": False, "scenario": "steady", "pace_seconds": 2}


def test_submit_creates_exactly_one_pending_file(tmp_path):
    path = submit_request(tmp_path, GOOD)
    assert path == tmp_path / "pending.json" and json.loads(path.read_text()) == GOOD
    with pytest.raises(RequestExists, match="a run is already requested"):
        submit_request(tmp_path, {**GOOD, "kind": "training"})
    assert json.loads(path.read_text())["kind"] == "project"


@pytest.mark.parametrize(
    "change", [{"kind": "deploy"}, {"tune": "yes"}, {"scenario": "resend"}, {"pace_seconds": 99}, {"extra": 1}]
)
def test_bad_requests_are_refused(change):
    with pytest.raises(BadRequest):
        validate_request({**GOOD, **change})


def test_claim_moves_the_file_and_returns_the_request(tmp_path):
    submit_request(tmp_path, GOOD)
    claimed, data = claim_request(tmp_path, tmp_path / "rejected")
    assert data == GOOD and claimed.parent == tmp_path and claimed.name.startswith("claimed-")
    assert not (tmp_path / "pending.json").exists()
    assert claim_request(tmp_path, tmp_path / "rejected") is None


def test_a_bad_file_is_rejected_with_a_reason(tmp_path):
    (tmp_path / "pending.json").write_text(json.dumps({"kind": "deploy"}))
    old = time.time() - 5
    os.utime(tmp_path / "pending.json", (old, old))
    with pytest.raises(BadRequest):
        claim_request(tmp_path, tmp_path / "rejected")
    reasons = list((tmp_path / "rejected").glob("*.reason.txt"))
    assert len(reasons) == 1 and "kind" in reasons[0].read_text()


def test_a_half_written_file_waits_for_the_next_tick(tmp_path):
    (tmp_path / "pending.json").write_text("{")
    assert claim_request(tmp_path, tmp_path / "rejected") is None
    assert (tmp_path / "pending.json").exists()


def test_pending_age(tmp_path):
    assert pending_age_seconds(tmp_path) is None
    submit_request(tmp_path, GOOD)
    assert 0 <= pending_age_seconds(tmp_path) < 5
