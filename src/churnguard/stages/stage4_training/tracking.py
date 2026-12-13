"""MLflow logging for stage 4 (training run) and stage 5 (test metrics on the same MLflow run).

The server's backend store is schema `mlflow` in the project Postgres; artifacts are served by the server
(`--serve-artifacts`), so the client needs only the tracking URI. No retries: an unreachable server is a WARN.
"""

from __future__ import annotations

import logging
import os
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path


class MlflowTracker:
    def __init__(self, uri: str, experiment: str, timeout_s: float = 3.0) -> None:
        self.uri = uri.rstrip("/")
        self.experiment = experiment
        self.timeout_s = timeout_s

    def healthy(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.uri}/health", timeout=self.timeout_s) as resp:
                return resp.status == 200
        except OSError:
            return False

    def _mlflow(self):
        os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"] = "0"
        os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] = str(int(max(1, self.timeout_s)))
        # Keep the stage blocks clean: no "View run ..." URL lines and no INFO logs from the client.
        os.environ["MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT"] = "true"
        logging.getLogger("mlflow").setLevel(logging.WARNING)
        import mlflow

        mlflow.set_tracking_uri(self.uri)
        mlflow.set_experiment(self.experiment)
        return mlflow

    def log_training(
        self,
        *,
        run_name: str,
        params: Mapping,
        metrics: Mapping[str, float],
        tags: Mapping[str, str],
        artifacts: Sequence[Path],
    ) -> str:
        mlflow = self._mlflow()
        with mlflow.start_run(run_name=run_name, tags=dict(tags)) as run:
            mlflow.log_params({k: v for k, v in params.items()})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
            for path in artifacts:
                mlflow.log_artifact(str(path))
            return run.info.run_id

    def log_to_existing(self, run_id: str, metrics: Mapping[str, float], artifacts: Sequence[Path] = ()) -> None:
        mlflow = self._mlflow()
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
            for path in artifacts:
                mlflow.log_artifact(str(path))
