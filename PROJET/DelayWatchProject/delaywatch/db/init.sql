-- Schéma PostgreSQL de DelayWatch (monté dans /docker-entrypoint-initdb.d/ du conteneur db).
-- Équivalent de delaywatch/db/models.py ; un test vérifie l'alignement des colonnes.
-- input_json ne contient que les champs autorisés de la requête (aucune donnée personnelle).

CREATE TABLE IF NOT EXISTS predictions (
    id                   VARCHAR(36)      PRIMARY KEY,
    order_ref            VARCHAR(64),
    created_at           TIMESTAMPTZ      NOT NULL DEFAULT now(),
    variant              VARCHAR(1)       NOT NULL CHECK (variant IN ('A', 'B')),
    probability          DOUBLE PRECISION NOT NULL CHECK (probability BETWEEN 0 AND 1),
    alert                BOOLEAN          NOT NULL,
    threshold            DOUBLE PRECISION NOT NULL,
    estimated_delay_days DOUBLE PRECISION NOT NULL,
    priority_score       DOUBLE PRECISION NOT NULL,
    model_version        VARCHAR(64)      NOT NULL,
    market               VARCHAR(32)      NOT NULL,
    shipping_mode        VARCHAR(32)      NOT NULL,
    input_json           JSONB            NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_predictions_created_at     ON predictions (created_at);
CREATE INDEX IF NOT EXISTS ix_predictions_alert          ON predictions (alert);
CREATE INDEX IF NOT EXISTS ix_predictions_priority_score ON predictions (priority_score DESC);
CREATE INDEX IF NOT EXISTS ix_predictions_market         ON predictions (market);

CREATE TABLE IF NOT EXISTS decisions (
    id            SERIAL       PRIMARY KEY,
    prediction_id VARCHAR(36)  NOT NULL REFERENCES predictions (id) ON DELETE CASCADE,
    action        VARCHAR(32)  NOT NULL CHECK (action IN
                  ('upgrade_shipping', 'prioritize_warehouse', 'notify_customer', 'no_action')),
    decided_by    VARCHAR(64)  NOT NULL,
    note          TEXT,
    created_at    TIMESTAMPTZ  NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS ix_decisions_prediction_id ON decisions (prediction_id);
