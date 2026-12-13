import importlib.util
import re
import stat
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("make_env", REPO_ROOT / "infra" / "make_env.py")
make_env = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(make_env)


def test_writes_every_key_once_with_random_secrets(tmp_path):
    target = tmp_path / "env_file"
    added = make_env.write_env(target, uid=1000, gid=1000)
    assert added == list(make_env.DEFAULTS)
    values = make_env.read_keys(target)
    for key in make_env.SECRET_KEYS:
        assert re.fullmatch(r"[0-9a-f]{48}", values[key])
    assert len({values[k] for k in make_env.SECRET_KEYS}) == 3
    assert values["CHURNGUARD_PG_PORT"] == "54101"
    assert values["HOST_UID"] == "1000"
    assert stat.S_IMODE(target.stat().st_mode) == 0o600


def test_never_overwrites_existing_values(tmp_path):
    target = tmp_path / "env_file"
    target.write_text("POSTGRES_DB=mine\n")
    make_env.write_env(target, uid=1, gid=1)
    first = target.read_text()
    assert make_env.read_keys(target)["POSTGRES_DB"] == "mine"
    assert make_env.write_env(target, uid=1, gid=1) == []
    assert target.read_text() == first


def test_example_file_lists_the_same_keys():
    example = make_env.read_keys(REPO_ROOT / ".env.example")
    assert list(example) == list(make_env.DEFAULTS)
