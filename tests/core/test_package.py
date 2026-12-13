from importlib.metadata import version

import churnguard

# v1 parity was proven bit for bit with exactly these versions (NUMBER_AUDIT.md). A drift here can move
# model numbers in the last digits, so a version change must be a deliberate, golden-tested decision.
PINNED = {
    "numpy": "2.3.5",
    "pandas": "2.3.3",
    "scipy": "1.16.3",
    "scikit-learn": "1.7.2",
    "xgboost": "3.2.0",
    "optuna": "4.8.0",
    "mlflow-skinny": "3.12.0",
    "pyarrow": "22.0.0",
}


def test_package_version():
    assert churnguard.__version__ == "2.0.0"


def test_ml_stack_matches_the_audited_versions():
    assert {name: version(name) for name in PINNED} == PINNED
