ALTER TABLE zones ADD COLUMN enabled BOOLEAN NOT NULL DEFAULT TRUE;
ALTER TABLE zones ADD COLUMN revision INTEGER NOT NULL DEFAULT 1;

CREATE TABLE zone_rules (
    id VARCHAR(36) PRIMARY KEY,
    zone_id VARCHAR(36) NOT NULL REFERENCES zones(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    trigger_kind VARCHAR(32) NOT NULL,
    active_from VARCHAR(5),
    active_to VARCHAR(5),
    time_zone VARCHAR(64),
    CONSTRAINT uq_zone_rules_position UNIQUE (zone_id, position),
    CONSTRAINT ck_zone_rules_trigger CHECK (trigger_kind IN ('enter', 'exit')),
    CONSTRAINT ck_zone_rules_schedule CHECK (
        (active_from IS NULL AND active_to IS NULL AND time_zone IS NULL)
        OR (active_from IS NOT NULL AND active_to IS NOT NULL AND time_zone IS NOT NULL AND active_from <> active_to)
    )
);
CREATE INDEX ix_zone_rules_zone_id ON zone_rules (zone_id);

-- Существующие зоны получают то же правило, что новая зона без rules:
-- тревога при входе, круглосуточно.
INSERT INTO zone_rules (id, zone_id, position, trigger_kind)
SELECT gen_random_uuid()::text, id, 0, 'enter' FROM zones;
