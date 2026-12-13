-- 0003: the two roles (RESTRUCTURE_PLAN.md 5.8). Roles are cluster-wide, so this file is safe to apply in
-- the main, test and golden databases. Passwords are set by `python -m churnguard db migrate` from .env.
-- Later phases grant their own new tables in their own migrations.
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'churnguard_app') THEN
        CREATE ROLE churnguard_app LOGIN;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'churnguard_read') THEN
        CREATE ROLE churnguard_read LOGIN;
    END IF;
END
$$;

DO $$
BEGIN
    EXECUTE format('GRANT CONNECT ON DATABASE %I TO churnguard_app, churnguard_read', current_database());
END
$$;

CREATE SCHEMA IF NOT EXISTS mlflow AUTHORIZATION churnguard_app;

GRANT USAGE ON SCHEMA public TO churnguard_app, churnguard_read;
GRANT SELECT, INSERT ON training_rows, feature_stats, model_versions, batch_runs, pipeline_events TO churnguard_app;
GRANT UPDATE ON feature_stats, model_versions, batch_runs TO churnguard_app;
GRANT SELECT ON training_rows, feature_stats, model_versions, batch_runs, pipeline_events TO churnguard_read;
