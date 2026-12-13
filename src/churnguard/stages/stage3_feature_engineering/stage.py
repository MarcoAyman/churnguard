"""stage3-feature_engineering: fit the raw imputer, engineer and preprocessor on train; write the feature bundle,
readable engineered frames and the model-input frames in split order (section 0.3: nobody sorts a split)."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
from psycopg.types.json import Jsonb

from churnguard.core.hashing import feature_set_sha256
from churnguard.core.runner import StageContext, StageFailed
from churnguard.stages.stage3_feature_engineering.bundle import FeatureBundle, to_model_frame
from churnguard.stages.stage3_feature_engineering.decisions import decide
from churnguard.stages.stage3_feature_engineering.dictionary import feature_dictionary
from churnguard.stages.stage3_feature_engineering.engineer import ENGINEERED_FEATURES, FeatureEngineer, FeatureSpec
from churnguard.stages.stage3_feature_engineering.feature_tests import engineered_feature_tests
from churnguard.stages.stage3_feature_engineering.imputer import RawImputer
from churnguard.stages.stage3_feature_engineering.preprocessor import Preprocessor

SPLITS = ("train", "val", "test")
SHORT = {
    "tenure_months": "tenure",
    "warehouse_to_home": "warehouse",
    "hour_spend_on_app": "hour",
    "order_amount_hike_from_last_year": "hike",
    "order_count": "order_count",
    "day_since_last_order": "day_since",
}
_SQL = """
INSERT INTO feature_stats (dataset_sha256, feature, kind, computed_on, test, statistic, p_value, effect_size_name,
                           effect_size, effect_band, churn_mean, stay_mean, decision, decision_reason, details,
                           computed_at)
VALUES (%s, %s, 'engineered', 'train', 'mann_whitney', %s, %s, 'cohens_d', %s, %s, %s, %s, 'keep_engineered', %s, %s,
        now())
ON CONFLICT (dataset_sha256, feature) DO UPDATE SET
    kind = EXCLUDED.kind, computed_on = EXCLUDED.computed_on, test = EXCLUDED.test, statistic = EXCLUDED.statistic,
    p_value = EXCLUDED.p_value, effect_size_name = EXCLUDED.effect_size_name, effect_size = EXCLUDED.effect_size,
    effect_band = EXCLUDED.effect_band, churn_mean = EXCLUDED.churn_mean, stay_mean = EXCLUDED.stay_mean,
    decision = EXCLUDED.decision, decision_reason = EXCLUDED.decision_reason, details = EXCLUDED.details,
    computed_at = now()
"""


def _upsert_engineered(conn, dataset_sha256: str, tests: pd.DataFrame, reasons: dict[str, str]) -> int:
    """17 feature_stats rows (kind engineered, decision keep_engineered); caller commits."""
    rows = [
        (
            dataset_sha256,
            r["feature"],
            float(r["mann_whitney_u"]),
            float(r["p_value"]),
            float(r["cohens_d"]),
            r["d_band"],
            float(r["mean_churn"]),
            float(r["mean_stay"]),
            reasons.get(r["feature"]),
            Jsonb({"n": int(r["n"]), "signal": r["signal"]}),
        )
        for _, r in tests.iterrows()
    ]
    with conn.cursor() as cur:
        cur.executemany(_SQL, rows)
    return len(rows)


def _update_raw_decisions(conn, dataset_sha256: str, decisions: pd.DataFrame) -> int:
    """decision and decision_reason on the stage 2 rows (one per raw input); returns rows updated. Caller commits."""
    raw = decisions[decisions["kind"] != "engineered"]
    updated = 0
    with conn.cursor() as cur:
        for r in raw.itertuples(index=False):
            cur.execute(
                "UPDATE feature_stats SET decision = %s, decision_reason = %s "
                "WHERE dataset_sha256 = %s AND feature = %s AND kind <> 'engineered'",
                (r.decision, r.reason, dataset_sha256, r.feature),
            )
            updated += cur.rowcount
    return updated


def _parquet(ctx: StageContext, name: str, frame: pd.DataFrame, primary: bool = False) -> None:
    frame.to_parquet(ctx.out(name), index=False)
    ctx.add_output_file(name, role="artifact", rows=len(frame), columns=frame.shape[1], primary=primary)


def _json(ctx: StageContext, name: str, data: dict, role: str) -> None:
    ctx.out(name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    ctx.add_output_file(name, role=role)


def run(ctx: StageContext) -> None:
    sec = ctx.section
    eda = ctx.config.section("stage2-eda")
    dedupe = ctx.config.section("stage1-data_cleaning")["dedupe"]
    spec = FeatureSpec.from_section(sec)

    with ctx.step("decide") as s:
        parts = ctx.training_rows()
        cat = pd.read_csv(ctx.input_file("stage2-eda", "categorical_tests.csv"))
        num = pd.read_csv(ctx.input_file("stage2-eda", "numeric_tests.csv"))
        drops = pd.read_csv(ctx.input_file("stage2-eda", "drop_candidates.csv"))
        decisions = decide(cat, num, drops, sec)
        decisions.to_csv(ctx.out("decisions.csv"), index=False)
        ctx.add_output_file("decisions.csv", role="report", rows=len(decisions), columns=decisions.shape[1])
        counts = decisions["decision"].value_counts()
        s.detail = (
            f"{len(decisions)} decisions: {counts.get('target_encode', 0)} target encode, "
            f"{counts.get('one_hot', 0)} one hot, {counts.get('passthrough', 0)} passthrough, "
            f"{counts.get('scale', 0)} scale, {counts.get('keep_engineered', 0)} engineered"
        )
        weak = decisions[decisions["reason"].str.startswith("WARN")]
        for _, r in weak.iterrows():
            ctx.warn(f"{r['feature']}: {r['reason']}")
        if len(weak):
            s.warn()

    train = parts["train"]
    with ctx.step("impute_fit") as s:
        imputer = RawImputer.fit(train, sec["impute_median"], sec["impute_zero"])
        s.detail = "medians from train: " + ", ".join(f"{SHORT.get(c, c)} {m:g}" for c, m in imputer.medians.items())

    with ctx.step("engineer_fit") as s:
        engineer = FeatureEngineer(spec).fit(to_model_frame(imputer.transform(train)))
        rates = engineer.complain_rates
        s.detail = (
            f"complain rates {rates[0]:.3f} / {rates[1]:.3f}, warehouse log median "
            f"{engineer.warehouse_log_median:.3f}, address cap {engineer.address_iqr_cap:g}"
        )

    with ctx.step("transform") as s:
        engineered = {name: engineer.transform(to_model_frame(imputer.transform(parts[name]))) for name in SPLITS}
        for name in SPLITS:
            frame = engineered[name].reset_index()
            frame.insert(1, "churn", parts[name]["churn"].to_numpy())
            _parquet(ctx, f"engineered_{name}.parquet", frame)
        s.detail = f"3 splits x {engineered['train'].shape[1]} engineered columns"

    with ctx.step("preprocess_fit") as s:
        pre = Preprocessor().fit(engineered["train"])
        bundle = FeatureBundle(spec, imputer, engineer, pre)
        names = bundle.feature_names
        x = {name: bundle.transform(parts[name]) for name in SPLITS}
        for name in SPLITS:
            frame = pd.DataFrame(x[name], columns=names)
            frame.insert(0, "customer_id", parts[name]["customer_id"].to_numpy())
            frame.insert(1, "churn", parts[name]["churn"].to_numpy())
            _parquet(ctx, f"model_inputs_{name}.parquet", frame, primary=(name == "train"))
        n_eng = sum(1 for n in names if n in ENGINEERED_FEATURES)
        n_onehot = len(names) - len(pre.numeric_cols)
        s.detail = (
            f"{len(names)} inputs ({len(pre.numeric_cols) - n_eng} numeric, {n_eng} engineered, {n_onehot} one hot)"
        )

    with ctx.step("check_inputs") as s:
        golden = json.loads((ctx.paths.repo / sec["golden_feature_names"]).read_text(encoding="utf-8"))
        if names != golden["feature_names"]:
            raise StageFailed(f"model input names differ from {sec['golden_feature_names']}")
        if not all(np.isfinite(x[name]).all() for name in SPLITS):
            raise StageFailed("model inputs contain NaN or infinite values")
        sha16 = hashlib.sha256(x["train"].tobytes()).hexdigest()[:16]
        pinned = sec["pinned_x_train_sha16"].get(dedupe)
        if sha16 == pinned:
            ctx.check("x_train_hash", "pass", sha16, pinned)
            s.detail = f"{len(names)} names = golden, all finite, X_train sha256 {sha16[:8]}... = pinned"
        else:
            ctx.check("x_train_hash", "warn", sha16, pinned)
            message = f"X_train hash {sha16[:8]} differs from the pinned {str(pinned)[:8]}: code or library change"
            s.warn(f"{len(names)} names = golden, all finite, {message}")
            ctx.warn(message)

    with ctx.step("test_features") as s:
        tests = engineered_feature_tests(
            engineered["train"], train["churn"], alpha=eda["alpha"], d_bands=eda["d_bands"]
        )
        tests.to_csv(ctx.out("engineered_feature_tests.csv"), index=False)
        ctx.add_output_file("engineered_feature_tests.csv", role="report", rows=len(tests), columns=tests.shape[1])
        dictionary = feature_dictionary(engineer)
        dictionary.to_csv(ctx.out("feature_dictionary.csv"), index=False)
        ctx.add_output_file("feature_dictionary.csv", role="report", rows=len(dictionary), columns=dictionary.shape[1])
        constants = tests.loc[tests["constant"], "feature"].tolist()
        s.detail = f"{len(tests)} engineered features tested on train, constant: {', '.join(constants) or 'none'}"

    with ctx.step("save_bundle") as s:
        bundle.save(ctx.out("feature_bundle.json"))
        if FeatureBundle.load(ctx.out("feature_bundle.json")).transform(train).tobytes() != x["train"].tobytes():
            raise StageFailed("feature_bundle.json does not reload to the same X_train bytes")
        ctx.add_output_file("feature_bundle.json", role="artifact")
        _json(
            ctx,
            "feature_set.json",
            {"names": names, "sources": bundle.feature_sources, "n": len(names), "sha256": feature_set_sha256(names)},
            "artifact",
        )
        _json(
            ctx,
            "fitted_transforms.json",
            {
                "imputer": imputer.to_dict(),
                "complain_rates": {"0": rates[0], "1": rates[1]},
                "warehouse_log_median": engineer.warehouse_log_median,
                "address_iqr_cap": engineer.address_iqr_cap,
                "engineer": engineer.to_dict(),
            },
            "report",
        )
        s.detail = "feature_bundle.json reloads to identical bytes"

    with ctx.step("publish") as s:
        reasons = dict(zip(decisions["feature"], decisions["reason"], strict=True))
        n_raw = int((decisions["kind"] != "engineered").sum())
        with ctx.connect() as conn:
            updated = _update_raw_decisions(conn, ctx.dataset_sha256, decisions)
            if updated != n_raw:
                raise StageFailed(f"feature_stats: {updated} of {n_raw} raw rows updated (run stage 2 first)")
            written = _upsert_engineered(conn, ctx.dataset_sha256, tests, reasons)
            conn.commit()
        ctx.add_output_db("feature_stats", role="copy", rows_written=updated + written)
        s.detail = f"feature_stats {updated} decisions updated, +{written} engineered"

    ctx.metrics(
        inputs=len(names),
        engineered=len(ENGINEERED_FEATURES),
        train_rows=len(parts["train"]),
        val_rows=len(parts["val"]),
        test_rows=len(parts["test"]),
        x_train_sha16=sha16,
        complain_rate_0=rates[0],
        complain_rate_1=rates[1],
    )
    ctx.set_next(
        "stage4-training",
        [
            "stage3-feature_engineering/model_inputs_train.parquet",
            "model_inputs_val.parquet",
            "feature_set.json",
            "feature_bundle.json",
        ],
    )
