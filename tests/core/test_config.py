import pytest

from churnguard.core.config import (
    READ_SETTINGS,
    ConfigError,
    SettingsError,
    deep_merge,
    load_model_config,
    load_settings,
)
from churnguard.core.stages import stages_for

ENV = {
    "POSTGRES_USER": "admin",
    "POSTGRES_PASSWORD": "pw-admin",
    "POSTGRES_DB": "cg",
    "CHURNGUARD_APP_PASSWORD": "pw-app",
    "CHURNGUARD_READ_PASSWORD": "pw-read",
}


def test_model_config_has_the_mapping_and_every_training_section():
    cfg = load_model_config()
    assert list(cfg.mapping["columns"].values())[:3] == ["gender", "city_tier", "marital_status"]
    assert len(cfg.mapping["columns"]) == 18
    for spec in stages_for("training"):
        assert isinstance(cfg.section(spec.name), dict)


def test_config_hashes_are_stable_and_follow_overrides():
    a, b = load_model_config(), load_model_config()
    assert a.config_sha256 == b.config_sha256 and len(a.config_sha256) == 64
    c = load_model_config(overrides={"stage1-data_cleaning": {"dedupe": "keep_all"}})
    assert c.section("stage1-data_cleaning")["dedupe"] == "keep_all"
    assert c.section("stage1-data_cleaning")["split"]["seed"] == 42
    assert c.config_sha256 != a.config_sha256
    assert c.section_sha256("stage0-ingest") == a.section_sha256("stage0-ingest")


def test_unknown_section_is_a_clear_error():
    with pytest.raises(KeyError, match="stage9-nothing"):
        load_model_config().section("stage9-nothing")


def test_a_config_file_without_a_stage_section_fails(tmp_path):
    p = tmp_path / "model.yaml"
    p.write_text("mapping: {}\n")
    with pytest.raises(ConfigError, match="stage0-ingest"):
        load_model_config(p)


def test_deep_merge_does_not_mutate_its_inputs():
    base = {"a": {"b": 1, "c": 2}, "d": 3}
    assert deep_merge(base, {"a": {"b": 9}, "e": 4}) == {"a": {"b": 9, "c": 2}, "d": 3, "e": 4}
    assert base == {"a": {"b": 1, "c": 2}, "d": 3}


def test_small_floats_are_parsed_as_floats():
    # PyYAML reads `1e-8` as a string; the file must write `1.0e-8`.
    assert load_model_config().section("stage5-evaluation_registry")["golden_abs_tol"] == 1e-8


def test_load_settings_from_the_environment(tmp_path):
    s = load_settings(env_file=tmp_path / "absent", environ=ENV)
    assert (s.pg_host, s.pg_port, s.pg_db) == ("127.0.0.1", 54101, "cg")
    assert (s.test_db, s.golden_db) == ("cg_test", "cg_golden")
    assert s.database("main") == "cg" and s.database("golden") == "cg_golden"
    assert set(s.secrets()) == {"pw-admin", "pw-app", "pw-read"}
    assert s.mlflow_uri == "http://127.0.0.1:5000"
    assert (s.app_user, s.read_user) == ("churnguard_app", "churnguard_read")


def test_environment_wins_over_the_env_file(tmp_path):
    f = tmp_path / "env_file"
    f.write_text("POSTGRES_DB=from_file\nCHURNGUARD_PG_PORT=6000\n")
    s = load_settings(env_file=f, environ=ENV)
    assert s.pg_db == "cg"
    assert s.pg_port == 6000


def test_missing_settings_name_the_fix(tmp_path):
    with pytest.raises(SettingsError, match="make env"):
        load_settings(env_file=tmp_path / "absent", environ={})


def test_read_only_settings_need_only_the_database_and_the_read_password(tmp_path):
    """The dashboard and API containers get only the read role: no admin or app password in their environment."""
    from churnguard.core.db import conninfo

    env = {"POSTGRES_DB": "cg", "CHURNGUARD_READ_PASSWORD": "pw-read", "CHURNGUARD_PG_HOST": "postgres"}
    s = load_settings(env_file=tmp_path / "absent", environ=env, required=READ_SETTINGS)
    assert s.secrets() == ("pw-read",) and "pw-read" in conninfo(s, "read")
    for role in ("app", "admin"):
        with pytest.raises(SettingsError, match="read role only"):
            conninfo(s, role)
    with pytest.raises(SettingsError, match="make env"):
        load_settings(env_file=tmp_path / "absent", environ={"POSTGRES_DB": "cg"}, required=READ_SETTINGS)
