import pytest

from churnguard.core.config import ConfigError, load_pipeline_config
from churnguard.core.paths import Paths
from churnguard.core.stages import get_stage, steps_for


def test_pipeline_config_has_the_operations_sections():
    cfg = load_pipeline_config()
    for name in ("stage6-batch_scoring", "stage7-monitoring", "stage8-reporting", "simulator"):
        assert cfg.section(name)
    assert cfg.section("stage6-batch_scoring")["cooldown_days"] == 30
    assert cfg.section("stage6-batch_scoring")["chunk_size"] == 500
    assert cfg.section("stage7-monitoring")["psi"] == {"warning": 0.10, "critical": 0.20}
    assert cfg.section("stage7-monitoring")["min_rows_psi"] == 300
    assert cfg.section("stage7-monitoring")["performance"]["min_churners"] == 30


def test_a_missing_section_is_refused(tmp_path):
    path = tmp_path / "pipeline.yaml"
    path.write_text("stage6-batch_scoring: {}\n")
    with pytest.raises(ConfigError, match="stage7-monitoring"):
        load_pipeline_config(path)


def test_landing_paths_follow_the_work_folder(tmp_path):
    p = Paths(work=tmp_path)
    assert p.incoming_dir == tmp_path / "landing" / "incoming"
    assert p.rejected_dir == tmp_path / "landing" / "rejected"
    assert p.requests_dir == tmp_path / "landing" / "requests"
    assert p.processed_dir("r1") == tmp_path / "landing" / "processed" / "r1"
    assert p.sim_dir == tmp_path / "data" / "sim"
    assert p.pipeline_config.name == "pipeline.yaml" and p.offers_config.name == "offers.yaml"


def test_paths_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("CHURNGUARD_WORK_DIR", str(tmp_path))
    assert Paths.from_env().base == tmp_path
    monkeypatch.delenv("CHURNGUARD_WORK_DIR")
    assert Paths.from_env().work is None


def test_steps_per_run_kind():
    s7, s8 = get_stage(7), get_stage(8)
    assert steps_for(s7, "scoring") == ("drift_data", "drift_schema", "drift_prediction", "alert")
    assert steps_for(s7, "labels") == ("land_outcomes", "validate_outcomes", "labels", "performance", "alert")
    assert steps_for(s8, "labels") == ("run_report", "finish")
    assert steps_for(s8, "scoring") == s8.steps
    assert steps_for(get_stage(6), "scoring") == get_stage(6).steps
