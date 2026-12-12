-- Initialize dedicated test database and restricted application role (eca_app).
-- Executed automatically on first PostgreSQL container boot.

SELECT 'CREATE DATABASE ecommerce_agent_test'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'ecommerce_agent_test')\gexec

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'eca_app') THEN
        CREATE ROLE eca_app LOGIN PASSWORD 'eca_app_dev_password' NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT;
    END IF;
END
$$;

GRANT CONNECT ON DATABASE ecommerce_agent TO eca_app;
GRANT CONNECT ON DATABASE ecommerce_agent_test TO eca_app;

\connect ecommerce_agent
GRANT USAGE ON SCHEMA public TO eca_app;

\connect ecommerce_agent_test
GRANT USAGE ON SCHEMA public TO eca_app;
