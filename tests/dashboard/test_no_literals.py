from pathlib import Path

from literal_check import violations

from churnguard.core.paths import REPO_ROOT

DASHBOARD = REPO_ROOT / "dashboard"


def test_the_dashboard_has_no_hard_coded_numbers_or_invented_data():
    files = [p for p in DASHBOARD.rglob("*.py") if p.name != "layout.py"]
    assert files, "dashboard/ has no Python files"
    problems = [v for p in files for v in violations(p)]
    assert problems == [], "\n".join(problems)


def test_the_checker_catches_what_it_must(tmp_path: Path):
    bad = tmp_path / "bad.py"
    bad.write_text(
        'import random\nTOTAL = 42\nst.metric("Recall", "0.72")\nsql = "SELECT * FROM t LIMIT 20"\n'
        'demo_rows = []\nx = f"{share:.1%}"\n'
    )
    found = violations(bad)
    assert any("numeric literal 42" in v for v in found)
    assert any("'0.72'" in v for v in found) and any("LIMIT 20" in v for v in found)
    assert any("name 'random'" in v for v in found) and any("name 'demo_rows'" in v for v in found)
    assert not any(".1%" in v for v in found)  # format specs are allowed
