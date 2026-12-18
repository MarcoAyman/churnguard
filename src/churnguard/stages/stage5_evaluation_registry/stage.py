"""stage5-evaluation_registry: gates on val, one look at test, cost and fairness, the golden check, then the
staged registry copy and the model_versions row (candidate -> staging or rejected)."""

from __future__ import annotations

import json
from datetime import datetime

import pandas as pd
import xgboost as xgb

from churnguard.core.contract.customers import scoreable_mask
from churnguard.core.hashing import sha256_file
from churnguard.core.render import fmt_int
from churnguard.core.runner import StageContext, StageFailed
from churnguard.stages.stage1_data_cleaning.families import numeric_twins
from churnguard.stages.stage4_training.policy import MetricSet
from churnguard.stages.stage4_training.tracking import MlflowTracker
from churnguard.stages.stage5_evaluation_registry.evaluate import cost_report, fairness_table
from churnguard.stages.stage5_evaluation_registry.gates import evaluate_gates
from churnguard.stages.stage5_evaluation_registry.golden import GoldenMismatch, compare_golden, golden_block
from churnguard.stages.stage5_evaluation_registry.model_card import render_model_card
from churnguard.stages.stage5_evaluation_registry.registry import (
    finalize_staging,
    find_version,
    register,
    stage_files,
    verify_registered,
)

S1, S3, S4 = "stage1-data_cleaning", "stage3-feature_engineering", "stage4-training"


def _read(ctx: StageContext, stage: str, name: str) -> dict:
    return json.loads(ctx.input_file(stage, name).read_text(encoding="utf-8"))


def _json(ctx: StageContext, name: str, data: dict, role: str = "report") -> None:
    ctx.out(name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    ctx.add_output_file(name, role=role)


def _output_sha(manifest: dict, filename: str) -> str:
    entry = next((o for o in manifest["outputs"] if o.get("kind") == "file" and o.get("path") == filename), None)
    if entry is None:
        raise StageFailed(f"{manifest['stage']}/{filename} is not listed in that stage's manifest")
    return entry["sha256"]


def _confusion(block: dict) -> dict:
    keys = {"tp": "true_positives", "fp": "false_positives", "fn": "false_negatives", "tn": "true_negatives"}
    return {k: block[v] for k, v in keys.items()}


def floors_on_test(test: dict, criteria: dict) -> dict:
    """The val threshold criteria (recall target, precision floor) measured on test: reported, never a gate."""
    out = {}
    for name, bound_key in (("recall", "recall_target"), ("precision", "precision_floor")):
        bound = float(criteria[bound_key])
        out[name] = {"value": test[name], "bound": bound, "met": bool(test[name] >= bound), "diff": bound - test[name]}
    return {**out, "confusion": _confusion(test)}


def legacy_test_gates(test: dict, train_auc: float, sec: dict) -> dict:
    """v1 computed its gates on test (G5): the same gates on the test block, for comparison only."""
    gates = evaluate_gates(test, train_auc=train_auc, gates=sec["gates"], warn_checks=sec["warn_checks"])
    return {**gates, "note": "v1 gated on test; reported only, the decision is on val", "confusion": _confusion(test)}


def run(ctx: StageContext) -> None:
    sec = ctx.section
    s4 = ctx.config.section(S4)
    s4_dir = ctx.paths.stage_dir(ctx.run.run_id, S4)
    s3_dir = ctx.paths.stage_dir(ctx.run.run_id, S3)

    with ctx.step("gates") as s:
        tv = _read(ctx, S4, "train_val_metrics.json")
        thresholds = _read(ctx, S4, "thresholds.json")
        val, train_auc = tv["val"], tv["train_auc"]
        gates = evaluate_gates(val, train_auc=train_auc, gates=sec["gates"], warn_checks=sec["warn_checks"])
        _json(ctx, "gate_results.json", gates)
        for g in gates["gates"]:
            ctx.check(f"gate_{g['name']}", "pass" if g["passed"] else "fail", g["value"], g["limit"])
        for w in gates["warnings"]:
            ctx.check(w["name"], "warn", w["value"], w["limit"])
            ctx.warn(w["message"])
        labels = {"auc_roc": "AUC", "recall": "recall", "precision": "precision"}
        text = ", ".join(
            f"{labels[g['name']]} {g['value']:.3f} {'>=' if g['passed'] else '<'} {g['limit']:.2f}"
            for g in gates["gates"]
        )
        passed = gates["passed"]
        s.detail = f"{text}: {'pass' if passed else 'FAIL'}"
        if not passed:
            failed = ", ".join(g["name"] for g in gates["gates"] if not g["passed"])
            ctx.alert = True
            ctx.critical(f"gates failed: {failed} (registered as rejected)")
            s.warn()

    t = float(thresholds["decision_threshold"])
    with ctx.step("test_once") as s:
        model = xgb.XGBClassifier()
        model.load_model(str(ctx.input_file(S4, "model.ubj")))
        test_df = pd.read_parquet(ctx.input_file(S3, "model_inputs_test.parquet"))
        names = _read(ctx, S3, "feature_set.json")["names"]
        raw_test = ctx.training_rows(("test",))["test"]
        if raw_test["customer_id"].tolist() != test_df["customer_id"].tolist():
            raise StageFailed("model_inputs_test.parquet is not in the training_rows split order")
        x_test = test_df[names].to_numpy("float64")
        y_test = test_df["churn"].to_numpy(int)
        p_test = model.predict_proba(x_test)[:, 1]
        mask = scoreable_mask(raw_test).to_numpy()
        test = MetricSet.compute("test", y_test, p_test, t, s4["cost"], s4["legacy_cost"])
        test_s = MetricSet.compute("test_scoreable", y_test[mask], p_test[mask], t, s4["cost"], s4["legacy_cost"])
        preds = pd.DataFrame(
            {
                "customer_id": test_df["customer_id"].to_numpy(),
                "churn": y_test,
                "probability": p_test,
                "tenure_months": raw_test["tenure_months"].to_numpy(),
                "scoreable": mask,
                "flagged": p_test >= t,
            }
        )
        preds.to_parquet(ctx.out("test_predictions.parquet"), index=False)
        ctx.add_output_file("test_predictions.parquet", role="artifact", rows=len(preds), columns=preds.shape[1])
        looked_model = _output_sha(ctx.stage_manifest(S4), "model.ubj")
        s.payload = {"dataset_sha256": ctx.dataset_sha256, "test_rows": int(len(y_test)), "model_sha256": looked_model}
        with ctx.connect() as conn:  # distinct models that looked at this dataset's test split, this one included
            test_looks = int(
                conn.execute(
                    "SELECT count(DISTINCT m) FROM (SELECT COALESCE(payload->>'model_sha256', event_id::text) AS m "
                    "FROM pipeline_events WHERE stage = %s AND kind = 'step' AND step = 'test_once' "
                    "AND level <> 'error' AND payload->>'dataset_sha256' = %s UNION ALL SELECT %s) looks",
                    (ctx.spec.name, ctx.dataset_sha256, looked_model),
                ).fetchone()[0]
            )
        _json(
            ctx,
            "test_metrics.json",
            {
                "test": test,
                "test_scoreable": test_s,
                "floors_on_test": floors_on_test(test, s4["threshold"]),
                "legacy_test_gates": legacy_test_gates(test, train_auc, sec),
                "test_looks": test_looks,
            },
            "artifact",
        )
        s.detail = (
            f"test AUC {test['auc_roc']:.3f}, recall {test['recall']:.3f}, precision {test['precision']:.3f} (one look)"
        )

    with ctx.step("cost") as s:
        blocks = {"val": val, "val_scoreable": tv["val_scoreable"], "test": test, "test_scoreable": test_s}
        cost = cost_report(blocks, cost=s4["cost"], legacy_cost=s4["legacy_cost"])
        cost.to_csv(ctx.out("cost_report.csv"), index=False)
        ctx.add_output_file("cost_report.csv", role="report", rows=len(cost), columns=cost.shape[1])
        row = cost.iloc[cost.index[(cost["split"] == "test") & (cost["subset"] == "all")][0]]
        s.detail = (
            f"test {fmt_int(row['model_cost'])} EUR vs {fmt_int(row['nobody_churns_cost'])} EUR if nobody is flagged"
        )

    with ctx.step("fairness") as s:
        frame = raw_test.assign(flagged=p_test >= t)
        fair = fairness_table(frame, sec["fairness_groups"])
        fair.to_csv(ctx.out("fairness.csv"), index=False)
        ctx.add_output_file("fairness.csv", role="report", rows=len(fair), columns=fair.shape[1])
        s.detail = f"{len(fair)} levels in {len(sec['fairness_groups'])} groups on test"

    version = ctx.stage_manifest(S4)["model_version"]
    ctx.manifest.model_version = version
    algorithm = s4["algorithm"]
    with ctx.step("golden_check") as s:
        golden = ctx.paths.golden_dir / version / "metrics.json"
        if not golden.exists():
            check = {"status": "no_golden", "golden": ctx.paths.rel(golden)}
            _json(ctx, "golden_check.json", check)
            s.skip(f"no golden file for {version}")
        else:
            ours = golden_block(version, algorithm, t, val, test, gates)
            try:
                check = compare_golden(ours, golden, abs_tol=sec["golden_abs_tol"])
            except GoldenMismatch as exc:
                _json(
                    ctx,
                    "golden_check.json",
                    {"status": "mismatch", "golden": ctx.paths.rel(golden), "rows": exc.rows, "diffs": exc.diffs},
                )
                raise StageFailed(str(exc), error_type="GoldenMismatch") from exc
            _json(ctx, "golden_check.json", check)
            ctx.check("golden", "pass", check["compared"], ctx.paths.rel(golden.parent))
            s.detail = f"{check['compared']} values = {ctx.paths.rel(golden.parent)}"

    s4_manifest = ctx.stage_manifest(S4)
    s3_manifest = ctx.stage_manifest(S3)
    model_sha = _output_sha(s4_manifest, "model.ubj")
    registered_stage = "not registered"
    trained_by = ctx.run.run_id
    staging = None
    do_register = False
    with ctx.step("registry_copy") as s:
        final_dir = ctx.paths.registry_dir / version
        metrics_block = golden_block(version, algorithm, t, val, test, gates)
        metrics_block["train_auc"] = train_auc
        _json(ctx, "metrics.json", metrics_block, "artifact")  # every run: the folder always holds its metrics
        if not sec["register"]:
            s.skip("register: false (golden run)")
        else:
            with ctx.connect() as conn:
                existing = find_version(conn, version)
            if existing is not None:
                if existing["model_sha256"] != model_sha:
                    raise StageFailed(
                        f"{version} is already registered with another model (sha256 "
                        f"{existing['model_sha256'][:4]}...): bump stage4-training.version or use --tune"
                    )
                current = {
                    "model_sha256": model_sha,
                    "bundle_sha256": _output_sha(s3_manifest, "feature_bundle.json"),
                    "reference_profile_sha256": _output_sha(s4_manifest, "reference_profile.json"),
                    "decision_threshold": t,
                    "medium_floor": thresholds["medium_floor"],
                }
                in_registry = existing["artifact_dir"] == f"models/registry/{version}/"
                diffs = verify_registered(existing, current, final_dir if in_registry else None, sec["registry_files"])
                if diffs:
                    raise StageFailed(
                        f"{version} is registered, but this run differs: "
                        + "; ".join(diffs)
                        + ": bump stage4-training.version, or remove the unpromoted row and folder"
                    )
                ctx.model_version_id = existing["model_version_id"]
                registered_stage = existing["stage"]
                run_dir = existing["trained_by_run_dir"]
                trained_by = run_dir.strip("/").split("/")[-1] if run_dir else str(existing["trained_by_run_id"])
                checked = f"{len(sec['registry_files'])} registry files and " if in_registry else ""
                s.skip(f"same sha256 as registered {version}; {checked}row verified")
            elif final_dir.exists():
                raise StageFailed(
                    f"{ctx.paths.rel(final_dir)} exists without a model_versions row: move it away, then rerun"
                )
            else:
                do_register = True
                if passed:
                    sources = {
                        "model.ubj": s4_dir / "model.ubj",
                        "feature_bundle.json": s3_dir / "feature_bundle.json",
                        "reference_profile.json": s4_dir / "reference_profile.json",
                        "thresholds.json": s4_dir / "thresholds.json",
                        "metrics.json": ctx.out("metrics.json"),
                        "shap_summary.json": s4_dir / "shap_summary.json",
                    }
                    if sorted([*sources, "manifest.json"]) != sorted(sec["registry_files"]):
                        raise StageFailed(
                            f"registry files {sorted(sources)} + manifest.json differ from registry_files"
                        )
                    expected = {
                        "model.ubj": model_sha,
                        "feature_bundle.json": _output_sha(s3_manifest, "feature_bundle.json"),
                        "reference_profile.json": _output_sha(s4_manifest, "reference_profile.json"),
                        "thresholds.json": _output_sha(s4_manifest, "thresholds.json"),
                        "metrics.json": _output_sha(ctx.manifest.to_dict(), "metrics.json"),
                        "shap_summary.json": _output_sha(s4_manifest, "shap_summary.json"),
                    }
                    meta = {
                        "run_id": ctx.run.run_id,
                        "batch_run_id": ctx.run.batch_run_id,
                        "trained_at": s4_manifest["finished_at"],
                        "dataset_sha256": ctx.dataset_sha256,
                    }
                    produced_by = {name: S4 for name in sources}
                    produced_by.update({"feature_bundle.json": S3, "metrics.json": ctx.spec.name})
                    staging = stage_files(
                        sources,
                        ctx.paths.registry_dir,
                        version,
                        ctx.run.batch_run_id[:8],
                        meta,
                        expected_sha256=expected,
                        produced_by=produced_by,
                    )
                    s.detail = f"{len(sources) + 1} files staged, sha256 checked"
                else:
                    s.skip(f"gates failed: no copy (artifact_dir runs/{ctx.run.run_id}/{S4}/)")

    with ctx.step("register") as s:
        if not do_register:
            s.skip("nothing to register" if sec["register"] else "register: false (golden run)")
            if registered_stage != "not registered":
                s.skip(f"{version} already registered ({registered_stage})")
        else:
            params = _read(ctx, S4, "params.json")
            mlflow_run = _read(ctx, S4, "mlflow_run.json")
            feature_set = json.loads((s3_dir / "feature_set.json").read_text(encoding="utf-8"))
            s1_metrics = ctx.stage_manifest(S1)["metrics"]
            if staging is not None:
                artifact_dir = f"models/registry/{version}/"
                manifest_sha = sha256_file(staging / "manifest.json")
            else:
                artifact_dir = f"runs/{ctx.run.run_id}/{S4}/"
                manifest_sha = sha256_file(s4_dir / "manifest.json")
            row = {
                "version": version,
                "algorithm": algorithm,
                "artifact_dir": artifact_dir,
                "manifest_sha256": manifest_sha,
                "model_sha256": model_sha,
                "bundle_sha256": _output_sha(s3_manifest, "feature_bundle.json"),
                "reference_profile_sha256": _output_sha(s4_manifest, "reference_profile.json"),
                "feature_set_sha256": feature_set["sha256"],
                "decision_threshold": t,
                "threshold_method": thresholds["method"],
                "medium_floor": thresholds["medium_floor"],
                "cost_fn_eur": s4["cost"]["false_negative"],
                "cost_fp_eur": s4["cost"]["false_positive"],
                "metrics": {
                    "train_auc": train_auc,
                    "auc_gap": tv["auc_gap"],
                    "val": val,
                    "val_scoreable": tv["val_scoreable"],
                    "test": test,
                    "test_scoreable": test_s,
                },
                "gate_results": gates,
                "gates_passed": passed,
                "params": params["params"],
                "train_rows": int(s1_metrics["train_rows"]),
                "val_rows": int(s1_metrics["val_rows"]),
                "test_rows": int(s1_metrics["test_rows"]),
                "data_source_sha256": ctx.dataset_sha256,
                "mlflow_run_id": mlflow_run.get("run_id") if mlflow_run.get("status") == "logged" else None,
                "git_sha": ctx.run.code.get("git_sha"),
                "trained_at": datetime.fromisoformat(s4_manifest["finished_at"]),
                "trained_by_run_id": ctx.run.batch_run_id,
            }
            registered_stage = "staging" if passed else "rejected"
            with ctx.connect() as conn:
                model_version_id = register(conn, row, passed=passed)
                final = finalize_staging(staging, ctx.paths.registry_dir, version) if staging is not None else None
                conn.commit()
            ctx.events.registry(
                ctx.spec.name,
                model_version_id,
                f"{version} candidate -> {registered_stage}",
                {
                    "version": version,
                    "stage": registered_stage,
                    "artifact_dir": artifact_dir,
                    "model_sha256": model_sha,
                },
            )
            ctx.model_version_id = model_version_id
            ctx.add_output_db("model_versions", role="truth", rows_written=1)
            if final is not None:
                ctx.add_output_external(final, role="copy")
            s.detail = f"model_versions +1 ({version} {registered_stage})"

    with ctx.step("model_card") as s:
        report = _read(ctx, S1, "cleaning_report.json")
        leak = report["leak"]
        if report["dedupe"] == "keep_all":
            leak_text = f"copies kept on purpose (dedupe: keep_all), {fmt_int(report['rows_out'])} rows used"
        else:
            cross = leak["cross_split_pairs"]
            leak_text = (
                f"{fmt_int(leak['copies_removed'])} copies removed, {fmt_int(report['rows_out'])} customers kept; "
                f"{fmt_int(leak['near_pairs_kept'])} near pairs remain among the kept rows ({cross['total']} across "
                f"splits: {cross['train-val']} train-val, {cross['train-test']} train-test, {cross['val-test']} "
                f"val-test; {cross['exact']} of them exact)"
            )
        top = [x["feature"] for x in _read(ctx, S4, "shap_summary.json")["top"]]
        limits = []
        if report["dedupe"] != "keep_all":
            limits.append(
                f"{leak['exact_pairs_kept']} exact pairs remain among the kept rows (section 9.2 of the plan)"
            )
        n, churned = test["n_samples"], test["n_churned"]
        limits.append(
            f"Small test split: {fmt_int(n)} rows, {fmt_int(churned)} churners: one churner moves recall by "
            f"{1 / churned:.2f}"
        )
        floor = float(s4["threshold"]["precision_floor"])
        relation = "is below" if test["precision"] < floor else "meets"
        limits.append(f"Test precision {test['precision']:.3f} {relation} the {floor:.2f} floor met on validation")
        target = float(s4["threshold"]["recall_target"])
        relation = "is below" if test["recall"] < target else "meets"
        limits.append(f"Test recall {test['recall']:.3f} {relation} the {target:.2f} target met on validation")
        everyone = pd.concat(ctx.training_rows().values())
        zero_churn = int(everyone.loc[everyone["tenure_months"] == 0, "churn"].sum())
        limits.append(
            f"Tenure-0 customers hold {fmt_int(zero_churn)} of the {fmt_int(int(everyone['churn'].sum()))} "
            "churners and are never scored (they go to onboarding)"
        )
        feature_tests = pd.read_csv(ctx.input_file(S3, "engineered_feature_tests.csv"))
        constants = feature_tests.loc[feature_tests["constant"], "feature"].tolist()
        if constants:
            limits.append(
                f"Constant on this dataset: {', '.join(constants)}. Kept so the feature set matches v1; XGBoost "
                "cannot split on a constant input, so it never moves a score"
            )
        limits.append("Unseen levels of a target-encoded column fall back to that column's own train churn rate")
        limits.append("Target encoding is not smoothed: each level gets its raw train churn rate (kept as is)")
        fam = ctx.config.section(S1)["families"]
        split_rows = ctx.training_rows()
        kept = pd.concat([f.assign(split=name) for name, f in split_rows.items()]).set_index("customer_id")
        twins = numeric_twins(kept.drop(columns="split").reset_index(), list(fam["numeric"]))
        described = [
            f"{a}/{b} ({kept.at[a, 'split']}/{kept.at[b, 'split']}, churn {int(kept.at[a, 'churn'])}/"
            f"{int(kept.at[b, 'churn'])}, differ in {', '.join(d) or 'nothing'})"
            for a, b, d in twins.itertuples(index=False)
        ]
        n_twins = len(described)
        limits.append(
            f"{n_twins} kept pair{' is' if n_twins == 1 else 's are'} equal on all {len(fam['numeric'])} numerics"
            + (f": {'; '.join(described)}" if described else "")
        )
        if "churn" in fam["categorical"]:
            limits.append(
                f"The duplicate rule matches on churn (one of its {len(fam['categorical'])} categoricals): the label "
                "helps decide what is a duplicate"
            )
        passthrough = ctx.config.section(S3)["passthrough"]
        limits.append(f"The passthrough {', '.join(passthrough)} is still standard scaled")
        selection = ctx.config.section(S4).get("selection")
        if selection is not None and version not in selection["versions"]:
            selection = None
        card = render_model_card(
            version=version,
            trained_by=trained_by,
            n_inputs=len(names),
            cost=s4["cost"],
            metrics={"val": val, "test": test},
            threshold=t,
            medium_floor=thresholds["medium_floor"],
            leak=leak_text,
            attribution=ctx.config.section("stage0-ingest")["attribution"],
            top_features=top,
            stage=registered_stage,
            test_looks=test_looks,
            limits=limits,
            selection=selection,
            raw_rows=ctx.stage_manifest("stage0-ingest")["metrics"].get("rows"),
        )
        ctx.out("model_card.md").write_text(card, encoding="utf-8")
        ctx.add_output_file("model_card.md", role="report")
        s.detail = "model_card.md"

    with ctx.step("finish") as s:
        mlflow_run = json.loads((s4_dir / "mlflow_run.json").read_text(encoding="utf-8"))
        if mlflow_run.get("status") != "logged":
            s.detail = "MLflow off" if mlflow_run.get("status") == "skipped" else "no MLflow run to update"
        else:
            tracker = MlflowTracker(mlflow_run["uri"], mlflow_run["experiment"])
            metrics = {
                "test_auc": test["auc_roc"],
                "test_recall": test["recall"],
                "test_precision": test["precision"],
                "test_cost_eur": test["cost_eur"],
            }
            try:
                if not tracker.healthy():
                    raise ConnectionError(f"MLflow not reachable at {mlflow_run['uri']}")
                tracker.log_to_existing(mlflow_run["run_id"], metrics, [ctx.out("model_card.md")])
                s.detail = f"test metrics logged to MLflow run {mlflow_run['run_id'][:8]}"
            except Exception as exc:  # an MLflow failure is a WARN, never a failed stage
                s.warn(f"test metrics not logged: {type(exc).__name__}")
                ctx.warn(f"MLflow: test metrics not logged ({type(exc).__name__}: {exc})"[:300])
    ctx.metrics(
        test_auc=test["auc_roc"],
        test_recall=test["recall"],
        test_precision=test["precision"],
        test_cost_eur=test["cost_eur"],
        test_looks=test_looks,
        gates_passed=passed,
        registered_stage=registered_stage,
    )
    ctx.set_next("stage6-batch_scoring", ["model_versions (production)", f"models/registry/{version}/"])
