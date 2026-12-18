"""stage4-training: fit XGBoost on the stage 3 model inputs (split order), pick the threshold on val, explain,
profile the reference and log to MLflow. The test split is not touched here (stage 5 looks at it once)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from churnguard.core.contract.customers import gate_complete_mask, scoreable_mask
from churnguard.core.render import fmt_int
from churnguard.core.runner import StageContext, StageFailed
from churnguard.stages.stage4_training.explain import global_importance, shap_summary
from churnguard.stages.stage4_training.oof import out_of_fold_scores
from churnguard.stages.stage4_training.policy import (
    MetricSet,
    ThresholdSelector,
    medium_floor,
    next_version,
    threshold_curve,
)
from churnguard.stages.stage4_training.reference import ReferenceProfile
from churnguard.stages.stage4_training.tracking import MlflowTracker
from churnguard.stages.stage4_training.tune import tune_hyperparameters

S3 = "stage3-feature_engineering"


def _json(ctx: StageContext, name: str, data: dict, role: str = "artifact") -> None:
    ctx.out(name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    ctx.add_output_file(name, role=role)


def _xy(df: pd.DataFrame, names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    return np.ascontiguousarray(df[names].to_numpy("float64")), df["churn"].to_numpy(int)


def run(ctx: StageContext) -> None:
    sec = ctx.section

    with ctx.step("scale_pos_weight") as s:
        train_df = pd.read_parquet(ctx.input_file(S3, "model_inputs_train.parquet"))
        val_df = pd.read_parquet(ctx.input_file(S3, "model_inputs_val.parquet"))
        names = json.loads(ctx.input_file(S3, "feature_set.json").read_text(encoding="utf-8"))["names"]
        ctx.input_file(S3, "feature_bundle.json")
        x_train, y_train = _xy(train_df, names)
        x_val, y_val = _xy(val_df, names)
        stay, churn = int((y_train == 0).sum()), int((y_train == 1).sum())
        spw = float(stay / churn)
        s.detail = f"{spw:.2f} ({fmt_int(stay)} stay / {fmt_int(churn)} churn)"

    with ctx.step("hyperparameters") as s:
        raw = ctx.training_rows(("train", "val"))
        with ctx.connect() as conn:
            registered = [r[0] for r in conn.execute("SELECT version FROM model_versions").fetchall()]
        version = next_version(sec["version"], registered, tune=ctx.options.tune)
        ctx.manifest.model_version = version
        if ctx.options.tune:
            tuning = tune_hyperparameters(
                raw["train"],
                ctx.config.section(S3),
                sec["tune"],
                {k: sec["hyperparameters"][k] for k in ("random_state", "eval_metric")},
                n_jobs=sec["n_jobs"],
            )
            params, source = dict(tuning["params"]), "optuna"
            s.detail = (
                f"optuna best recall {tuning['best_value']:.3f} over {tuning['n_trials']} trials "
                f"({tuning['n_pruned']} pruned), version {version}"
            )
        else:
            tuning, params, source = None, dict(sec["hyperparameters"]), "frozen"
            s.detail = (
                f"frozen v1 params (max_depth {params['max_depth']}, {params['n_estimators']} trees), version {version}"
            )
        if tuning is not None:
            trials = pd.DataFrame(
                [
                    {
                        "trial": t["number"],
                        "params": json.dumps(t["params"], sort_keys=True),
                        "mean_cv_recall": t["value"],
                        "folds_below_floor": t["folds_below_floor"],
                        "state": t["state"],
                    }
                    for t in tuning["trials"]
                ],
                columns=["trial", "params", "mean_cv_recall", "folds_below_floor", "state"],
            )
            trials.to_csv(ctx.out("optuna_trials.csv"), index=False)
            ctx.add_output_file("optuna_trials.csv", role="report", rows=len(trials), columns=trials.shape[1])
        params["scale_pos_weight"] = spw
        _json(ctx, "params.json", {"source": source, "version": version, "params": params, "tuning": tuning})

    with ctx.step("fit") as s:
        model = xgb.XGBClassifier(**params, n_jobs=sec["n_jobs"]).fit(x_train, y_train)
        model.save_model(str(ctx.out("model.ubj")))
        entry = ctx.add_output_file("model.ubj", role="artifact", primary=True)
        n_trees = int(model.get_booster().num_boosted_rounds())
        s.detail = f"{n_trees} trees, model.ubj sha256 {entry['sha256'][:8]}..."

    with ctx.step("predict") as s:
        p_train = model.predict_proba(x_train)[:, 1]
        p_val = model.predict_proba(x_val)[:, 1]
        train_auc = float(roc_auc_score(y_train, p_train))
        s.detail = f"train AUC {train_auc:.4f}, val AUC {roc_auc_score(y_val, p_val):.4f}"

    with ctx.step("threshold") as s:
        choice = ThresholdSelector(**sec["threshold"]).select(y_val, p_val)
        if choice.method == "default_0.5":
            raise StageFailed(
                f"no threshold reaches the precision floor {sec['threshold']['precision_floor']:.2f} on val"
            )
        t = choice.threshold
        s.detail = f"{t:.4f} ({choice.method})"
        if choice.method == "precision_floor_only":
            s.warn(f"{t:.4f} (precision_floor_only: recall {choice.recall:.3f} misses the target)")
            ctx.warn(f"threshold {t:.4f} meets the precision floor but not the recall target on val")

    with ctx.step("threshold_curve") as s:
        curve = threshold_curve(y_val, p_val, sec["cost"], sec["legacy_cost"])
        curve.to_csv(ctx.out("threshold_curve.csv"), index=False)
        ctx.add_output_file("threshold_curve.csv", role="report", rows=len(curve), columns=curve.shape[1])
        s.detail = f"{len(curve)} thresholds on val"

    with ctx.step("medium_floor") as s:
        tiers = sec["tiers"]
        floor = medium_floor(t, tiers["medium_offset"], tiers["medium_floor_min"])
        _json(
            ctx,
            "thresholds.json",
            {
                "decision_threshold": t,
                "method": choice.method,
                "recall_at_threshold": choice.recall,
                "medium_floor": floor,
                "criteria": {
                    "recall_target": sec["threshold"]["recall_target"],
                    "precision_floor": sec["threshold"]["precision_floor"],
                },
                "tiers": {"high": ">= decision_threshold", "medium": ">= medium_floor", "low": "below medium_floor"},
            },
        )
        s.detail = f"{floor:.4f}"

    with ctx.step("val_metrics") as s:
        raw_val = raw["val"]
        if raw_val["customer_id"].tolist() != val_df["customer_id"].tolist():
            raise StageFailed("model_inputs_val.parquet is not in the training_rows split order")
        mask = scoreable_mask(raw_val).to_numpy()
        val = MetricSet.compute("val", y_val, p_val, t, sec["cost"], sec["legacy_cost"])
        val_s = MetricSet.compute("val_scoreable", y_val[mask], p_val[mask], t, sec["cost"], sec["legacy_cost"])
        auc_gap = train_auc - val["auc_roc"]
        _json(
            ctx,
            "train_val_metrics.json",
            {"train_auc": train_auc, "auc_gap": auc_gap, "val": val, "val_scoreable": val_s},
            "report",
        )
        preds = pd.DataFrame(
            {
                "customer_id": val_df["customer_id"].to_numpy(),
                "churn": y_val,
                "probability": p_val,
                "flagged": p_val >= t,
                "scoreable": mask,
            }
        )
        preds.to_parquet(ctx.out("val_predictions.parquet"), index=False)
        ctx.add_output_file("val_predictions.parquet", role="artifact", rows=len(preds), columns=preds.shape[1])
        s.detail = f"val AUC {val['auc_roc']:.3f}, recall {val['recall']:.3f}, precision {val['precision']:.3f}"

    with ctx.step("shap_global") as s:
        shap = sec["shap"]
        importance = global_importance(model.get_booster(), x_train, names, sample=shap["sample"], seed=shap["seed"])
        summary = shap_summary(importance, sample=shap["sample"], seed=shap["seed"])
        _json(ctx, "shap_summary.json", summary)
        s.detail = "top: " + ", ".join(f"{x['feature']} {x['mean_abs_shap']:.3f}" for x in summary["top"][:3])

    with ctx.step("reference_scores") as s:
        # The score reference of stage 7 (score PSI and flagged share): every scoreable customer the pipeline can
        # score out of sample before the test look. Train rows by 5-fold out-of-fold models, val rows by the
        # production model.
        ref = sec["reference"]
        p_oof = out_of_fold_scores(
            raw["train"],
            ctx.config.section(S3),
            params,
            n_folds=ref["oof_folds"],
            seed=ref["oof_seed"],
            n_jobs=sec["n_jobs"],
        )
        train_mask = scoreable_mask(raw["train"]).to_numpy()
        ref_scores = pd.DataFrame(
            {
                "customer_id": [*raw["train"]["customer_id"][train_mask], *raw_val["customer_id"][mask]],
                "source": ["train_out_of_fold"] * int(train_mask.sum()) + ["val"] * int(mask.sum()),
                "probability": np.concatenate([p_oof[train_mask], p_val[mask]]),
            }
        )
        ref_scores["flagged"] = ref_scores["probability"] >= t
        ref_scores.to_parquet(ctx.out("reference_scores.parquet"), index=False)
        ctx.add_output_file(
            "reference_scores.parquet", role="artifact", rows=len(ref_scores), columns=ref_scores.shape[1]
        )
        by_source = ref_scores.groupby("source", sort=False)["flagged"].agg(["size", "sum"])
        s.detail = "; ".join(
            f"{src} {int(r['sum'])} flagged of {fmt_int(int(r['size']))}" for src, r in by_source.iterrows()
        )

    with ctx.step("reference_profile") as s:
        mapping = ctx.config.mapping
        numeric = list(mapping["numeric"]) + list(mapping["integer"])
        # the feature reference: train customers a live file may hold (no NULL tenure or order count). The NULL
        # rows are their own segment (one cashback band), and a live population without them is not drift.
        live_like = raw["train"][gate_complete_mask(raw["train"]).to_numpy()]
        profile = ReferenceProfile.fit(
            live_like,
            numeric=numeric,
            categorical=list(mapping["text"]),
            bins=ref["bins"],
            scores=ref_scores["probability"].to_numpy(),
            threshold=t,
        )
        profile.columns["__score__"]["sources"] = {
            src: {"n": int(r["size"]), "flagged": int(r["sum"])} for src, r in by_source.iterrows()
        }
        profile.save(ctx.out("reference_profile.json"))
        ctx.add_output_file("reference_profile.json", role="artifact")
        score = profile.columns["__score__"]
        s.detail = (
            f"{len(profile.columns) - 1} columns on {fmt_int(profile.n_rows)} train rows with both gate fields + "
            f"__score__ ({fmt_int(score['n'])} scoreable out-of-sample rows, "
            f"mean {score['mean_probability']:.4f}, flagged {score['flagged']} = {score['flagged_share']:.1%})"
        )

    with ctx.step("mlflow_log") as s:
        if not ctx.options.mlflow:
            record = {"status": "skipped"}
            s.skip("MLflow off (--no-mlflow)")
        else:
            uri = ctx.settings.mlflow_uri
            tracker = MlflowTracker(uri, sec["mlflow"]["experiment"])
            if not tracker.healthy():
                record = {"status": "not logged", "reason": f"MLflow not reachable at {uri}"}
                s.warn("not logged")
                ctx.warn(f"MLflow not reachable at {uri}: run not logged")
            else:
                try:
                    mlflow_run_id = tracker.log_training(
                        run_name=ctx.run.run_id,
                        params=params,
                        metrics={
                            "val_auc": val["auc_roc"],
                            "val_recall": val["recall"],
                            "val_precision": val["precision"],
                            "train_auc": train_auc,
                            "threshold": t,
                        },
                        tags={
                            "run_id": ctx.run.run_id,
                            "batch_run_id": ctx.run.batch_run_id,
                            "version": version,
                            "git_sha": str(ctx.run.code.get("git_sha") or "unknown"),
                        },
                        artifacts=[
                            ctx.out("model.ubj"),
                            ctx.out("thresholds.json"),
                            ctx.out("shap_summary.json"),
                            ctx.out("params.json"),
                        ],
                    )
                    record = {
                        "status": "logged",
                        "run_id": mlflow_run_id,
                        "experiment": sec["mlflow"]["experiment"],
                        "uri": uri,
                    }
                    s.detail = f"logged run {mlflow_run_id[:8]}"
                except Exception as exc:  # an MLflow failure is a WARN, never a failed training
                    record = {"status": "not logged", "reason": f"{type(exc).__name__}: {exc}"[:500]}
                    s.warn("not logged")
                    ctx.warn(f"MLflow logging failed: {type(exc).__name__}: run not logged")
        _json(ctx, "mlflow_run.json", record, "report")

    ctx.metrics(
        scale_pos_weight=spw,
        threshold=t,
        medium_floor=floor,
        train_auc=train_auc,
        val_auc=val["auc_roc"],
        val_recall=val["recall"],
        val_precision=val["precision"],
        val_pr_auc=val["pr_auc"],
        val_brier=val["brier_score"],
        auc_gap=auc_gap,
        n_trees=n_trees,
    )
    ctx.set_next("stage5-evaluation_registry", ["stage4-training/ (all files)", "model_inputs_test.parquet"])
