import json

import numpy as np
import pandas as pd
import pytest

from churnguard.core.hashing import sha256_file
from churnguard.stages.stage6_batch_scoring.model_loader import ModelHashMismatch, verify_registry
from churnguard.stages.stage6_batch_scoring.reasons import SourceColumnShap, reason_label, top_reasons

FILES = ("model.ubj", "feature_bundle.json", "reference_profile.json")


def _registry(tmp_path):
    folder = tmp_path / "models" / "registry" / "v2.0.0"
    folder.mkdir(parents=True)
    for name in FILES:
        (folder / name).write_text(name)
    files = {name: sha256_file(folder / name) for name in FILES}
    listed = {name: {"sha256": digest, "produced_by": "stage4-training"} for name, digest in files.items()}
    (folder / "manifest.json").write_text(json.dumps({"format": "churnguard.registry_manifest/1", "files": listed}))
    row = {
        "artifact_dir": "models/registry/v2.0.0",
        "model_sha256": files["model.ubj"],
        "bundle_sha256": files["feature_bundle.json"],
        "reference_profile_sha256": files["reference_profile.json"],
    }
    return folder, row


def test_verify_registry_returns_the_three_hashes(tmp_path):
    folder, row = _registry(tmp_path)
    assert verify_registry(row, tmp_path) == {n: sha256_file(folder / n) for n in FILES}


def test_a_tampered_model_file_is_refused(tmp_path):
    folder, row = _registry(tmp_path)
    (folder / "model.ubj").write_text("tampered")
    with pytest.raises(ModelHashMismatch, match="model.ubj"):
        verify_registry(row, tmp_path)


def test_shap_is_summed_per_source_and_only_positive_reasons_are_kept():
    sources = ["tenure_months", "preferred_payment_mode", "preferred_payment_mode", "complain"]
    grouper = SourceColumnShap(["tenure_months", "preferred_payment_mode", "complain"], sources)
    per = grouper.per_column(np.array([[0.5, -0.2, 0.3, -0.1]]))
    assert per.tolist() == [[0.5, pytest.approx(0.1), -0.1]]
    assert SourceColumnShap.top_positive(per[0], 3) == [0, 1]


def test_reason_labels_use_the_customers_own_value():
    raw = pd.Series({"day_since_last_order": 9.0, "complain": 1, "preferred_payment_mode": "COD", "order_count": 2})
    assert reason_label("day_since_last_order", raw, pd.Series(dtype=float)) == (9, "Days since last order: 9")
    assert reason_label("complain", raw, pd.Series(dtype=float)) == (1, "Filed a complaint")
    assert reason_label("preferred_payment_mode", raw, pd.Series(dtype=float))[1] == "Preferred payment mode: COD"


def test_top_reasons_shape():
    contrib = np.array([[0.4, 0.0, 0.2], [-0.1, -0.2, -0.3]])
    raw = pd.DataFrame(
        {"tenure_months": [2.0, 30.0], "complain": [1, 0], "cashback_amount": [100.0, 200.0], "order_count": [2.0, 3.0]}
    )
    eng = pd.DataFrame(index=raw.index)
    out = top_reasons(contrib, ["tenure_months", "complain", "cashback_amount"], raw, eng, k=3)
    assert [r["feature"] for r in out[0]] == ["tenure_months", "cashback_amount"] and out[1] == []
    assert set(out[0][0]) == {"feature", "label", "value", "shap"}
