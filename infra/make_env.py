"""Write .env with random passwords. Standard library only, so `make env` runs before `uv sync`.

Never overwrites a key that is already set and never prints a value.
"""

from __future__ import annotations

import os
import secrets
import sys
from pathlib import Path

DEFAULTS: dict[str, str] = {
    "POSTGRES_USER": "churnguard_admin",
    "POSTGRES_PASSWORD": "",
    "POSTGRES_DB": "churnguard",
    "CHURNGUARD_APP_PASSWORD": "",
    "CHURNGUARD_READ_PASSWORD": "",
    "CHURNGUARD_PG_HOST": "127.0.0.1",
    "CHURNGUARD_PG_PORT": "54101",
    "MLFLOW_TRACKING_URI": "http://127.0.0.1:5000",
    "HOST_UID": "",
    "HOST_GID": "",
}
SECRET_KEYS = ("POSTGRES_PASSWORD", "CHURNGUARD_APP_PASSWORD", "CHURNGUARD_READ_PASSWORD")


def read_keys(path: Path) -> dict[str, str]:
    """KEY=VALUE pairs in file order; comments and blank lines ignored."""
    out: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        out[key.strip()] = value.strip()
    return out


def write_env(path: Path, uid: int | None = None, gid: int | None = None) -> list[str]:
    """Append every missing key; return the keys added (values are never returned or printed)."""
    path = Path(path)
    existing = read_keys(path) if path.exists() else {}
    ids = {"HOST_UID": str(os.getuid() if uid is None else uid), "HOST_GID": str(os.getgid() if gid is None else gid)}
    added, lines = [], []
    for key, default in DEFAULTS.items():
        if key in existing:
            continue
        value = secrets.token_hex(24) if key in SECRET_KEYS else ids.get(key, default)
        lines.append(f"{key}={value}")
        added.append(key)
    if lines:
        prefix = ""
        if path.exists() and path.read_text(encoding="utf-8") and not path.read_text(encoding="utf-8").endswith("\n"):
            prefix = "\n"
        with path.open("a", encoding="utf-8") as fh:
            fh.write(prefix + "\n".join(lines) + "\n")
    path.chmod(0o600)
    return added


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    target = Path(argv[0]) if argv else Path(__file__).resolve().parents[1] / ".env"
    added = write_env(target)
    if added:
        print(f"{target.name}: added {len(added)} keys ({', '.join(added)}); values are not printed")
    else:
        print(f"{target.name}: complete, nothing added")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
