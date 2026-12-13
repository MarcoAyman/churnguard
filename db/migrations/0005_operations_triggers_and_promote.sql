-- 0005: insert-only history, the customers updated_at trigger and promote_model() (RESTRUCTURE_PLAN.md 5.4).
-- refuse_change() comes from 0002. rollback_model() is cut (STAGE_PIPELINE_PLAN.md 11, cut 2).
CREATE TRIGGER predictions_insert_only BEFORE UPDATE OR DELETE ON predictions
    FOR EACH ROW EXECUTE FUNCTION refuse_change();
CREATE TRIGGER customer_outcomes_insert_only BEFORE UPDATE OR DELETE ON customer_outcomes
    FOR EACH ROW EXECUTE FUNCTION refuse_change();
CREATE TRIGGER quarantine_rows_insert_only BEFORE UPDATE OR DELETE ON quarantine_rows
    FOR EACH ROW EXECUTE FUNCTION refuse_change();
CREATE TRIGGER monitor_results_insert_only BEFORE UPDATE OR DELETE ON monitor_results
    FOR EACH ROW EXECUTE FUNCTION refuse_change();

CREATE FUNCTION touch_updated_at() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    NEW.updated_at := now();
    RETURN NEW;
END
$$;
CREATE TRIGGER customers_touch BEFORE UPDATE ON customers FOR EACH ROW EXECUTE FUNCTION touch_updated_at();

-- One transaction: archive the current production model (if any), promote the staging target, write two
-- registry events (stage NULL, step 'registry'). The partial unique index is the hard guard.
CREATE FUNCTION promote_model(p_version text, p_actor text, p_reason text) RETURNS integer
LANGUAGE plpgsql AS $$
DECLARE
    target   model_versions%ROWTYPE;
    previous model_versions%ROWTYPE;
BEGIN
    SELECT * INTO target FROM model_versions WHERE version = p_version FOR UPDATE;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'promote_model: no model version %', p_version;
    END IF;
    IF target.stage <> 'staging' OR NOT target.gates_passed THEN
        RAISE EXCEPTION 'promote_model: % is %; only a staging model with passed gates can be promoted',
            p_version, target.stage;
    END IF;
    SELECT * INTO previous FROM model_versions WHERE stage = 'production' FOR UPDATE;
    IF FOUND THEN
        UPDATE model_versions SET stage = 'archived', archived_at = now()
            WHERE model_version_id = previous.model_version_id;
        INSERT INTO pipeline_events (model_version_id, stage, kind, step, level, message, payload)
        VALUES (previous.model_version_id, NULL, 'step', 'registry', 'info',
                format('%s production -> archived (replaced by %s)', previous.version, p_version),
                jsonb_build_object('version', previous.version, 'from', 'production', 'to', 'archived',
                                   'actor', p_actor, 'reason', p_reason));
    ELSE
        INSERT INTO pipeline_events (model_version_id, stage, kind, step, level, message, payload)
        VALUES (target.model_version_id, NULL, 'step', 'registry', 'info', 'no production model to archive',
                jsonb_build_object('version', NULL, 'actor', p_actor, 'reason', p_reason));
    END IF;
    UPDATE model_versions SET stage = 'production', promoted_at = now()
        WHERE model_version_id = target.model_version_id;
    INSERT INTO pipeline_events (model_version_id, stage, kind, step, level, message, payload)
    VALUES (target.model_version_id, NULL, 'step', 'registry', 'info',
            format('%s staging -> production', p_version),
            jsonb_build_object('version', p_version, 'from', 'staging', 'to', 'production',
                               'actor', p_actor, 'reason', p_reason));
    RETURN target.model_version_id;
END
$$;
