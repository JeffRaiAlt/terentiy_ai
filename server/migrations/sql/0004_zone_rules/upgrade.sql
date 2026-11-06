ALTER TABLE zones ADD COLUMN enabled BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE zones ADD COLUMN revision INTEGER NOT NULL DEFAULT 1;
ALTER TABLE zones ADD COLUMN enabled_at TIMESTAMP WITH TIME ZONE;

CREATE TABLE zone_rules (
    id VARCHAR(36) PRIMARY KEY,
    zone_id VARCHAR(36) NOT NULL REFERENCES zones(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    trigger_kind VARCHAR(32) NOT NULL,
    active_from VARCHAR(5),
    active_to VARCHAR(5),
    time_zone VARCHAR(64),
    hold_seconds INTEGER NOT NULL DEFAULT 0,
    CONSTRAINT uq_zone_rules_position UNIQUE (zone_id, position),
    CONSTRAINT ck_zone_rules_trigger CHECK (trigger_kind IN ('enter', 'exit')),
    CONSTRAINT ck_zone_rules_hold_seconds CHECK (hold_seconds >= 0),
    CONSTRAINT ck_zone_rules_schedule CHECK (
        (active_from IS NULL AND active_to IS NULL AND time_zone IS NULL)
        OR (active_from IS NOT NULL AND active_to IS NOT NULL AND time_zone IS NOT NULL AND active_from <> active_to)
    )
);
CREATE INDEX ix_zone_rules_zone_id ON zone_rules (zone_id);

CREATE TABLE camera_monitoring_state (
    agent_id VARCHAR(36) PRIMARY KEY REFERENCES agents(id) ON DELETE CASCADE,
    state_json JSON NOT NULL
);
CREATE TABLE monitoring_events (
    id VARCHAR(36) PRIMARY KEY,
    household_id VARCHAR(64) NOT NULL REFERENCES households(id) ON DELETE CASCADE,
    agent_id VARCHAR(36) NOT NULL,
    camera_id VARCHAR(255) NOT NULL,
    kind VARCHAR(32) NOT NULL,
    triggered_at TIMESTAMP WITH TIME ZONE NOT NULL,
    payload_json JSON NOT NULL
);
CREATE INDEX ix_monitoring_events_household_id ON monitoring_events (household_id);
CREATE INDEX ix_monitoring_events_triggered_at ON monitoring_events (triggered_at);
CREATE TABLE monitoring_acknowledgements (
    event_id VARCHAR(36) NOT NULL REFERENCES monitoring_events(id) ON DELETE CASCADE,
    mobile_id VARCHAR(255) NOT NULL REFERENCES mobile_devices(id) ON DELETE CASCADE,
    acknowledged_at TIMESTAMP WITH TIME ZONE NOT NULL,
    PRIMARY KEY (event_id, mobile_id)
);
