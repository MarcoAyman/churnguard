-- 0002: history is never rewritten. Row triggers refuse UPDATE and DELETE (TRUNCATE stays possible for
-- `make reset-training-data` and the test database, both run by the bootstrap user).
CREATE FUNCTION refuse_change() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION '% is insert-only: % refused', TG_TABLE_NAME, TG_OP;
END
$$;

CREATE TRIGGER training_rows_insert_only BEFORE UPDATE OR DELETE ON training_rows
    FOR EACH ROW EXECUTE FUNCTION refuse_change();
CREATE TRIGGER pipeline_events_insert_only BEFORE UPDATE OR DELETE ON pipeline_events
    FOR EACH ROW EXECUTE FUNCTION refuse_change();
