-- Critical zones: places on the camera frame, their alert rules, per-agent
-- zone settings and the events produced by the ML worker.

CREATE TABLE zones (
    id VARCHAR(36) PRIMARY KEY,
    agent_id VARCHAR(36) NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    camera_id VARCHAR(255) NOT NULL,
    name VARCHAR(64) NOT NULL,
    template VARCHAR(32) NOT NULL,
    polygon_json JSON NOT NULL,
    reference_media_id VARCHAR(36) REFERENCES media_assets(id) ON DELETE SET NULL,
    last_visit_at TIMESTAMP WITH TIME ZONE,
    version INTEGER NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL,
    updated_at TIMESTAMP WITH TIME ZONE NOT NULL,
    deleted_at TIMESTAMP WITH TIME ZONE
);

CREATE INDEX ix_zones_agent_id ON zones (agent_id);

CREATE TABLE zone_rules (
    id VARCHAR(36) PRIMARY KEY,
    zone_id VARCHAR(36) NOT NULL REFERENCES zones(id) ON DELETE CASCADE,
    trigger_type VARCHAR(16) NOT NULL,
    trigger_seconds INTEGER,
    schedule_json JSON,
    state_json JSON,
    version INTEGER NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL,
    updated_at TIMESTAMP WITH TIME ZONE NOT NULL,
    deleted_at TIMESTAMP WITH TIME ZONE
);

CREATE INDEX ix_zone_rules_zone_id ON zone_rules (zone_id);

CREATE TABLE zone_settings (
    agent_id VARCHAR(36) PRIMARY KEY REFERENCES agents(id) ON DELETE CASCADE,
    timezone VARCHAR(64),
    zones_version INTEGER NOT NULL,
    updated_at TIMESTAMP WITH TIME ZONE NOT NULL
);

CREATE TABLE zone_events (
    id VARCHAR(36) PRIMARY KEY,
    agent_id VARCHAR(36) NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    zone_id VARCHAR(36) NOT NULL REFERENCES zones(id) ON DELETE CASCADE,
    rule_id VARCHAR(36) NOT NULL REFERENCES zone_rules(id) ON DELETE CASCADE,
    frame_id VARCHAR(36) REFERENCES captured_frames(id) ON DELETE SET NULL,
    event_type VARCHAR(32) NOT NULL,
    captured_at TIMESTAMP WITH TIME ZONE NOT NULL,
    occupied_since TIMESTAMP WITH TIME ZONE,
    left_at TIMESTAMP WITH TIME ZONE,
    period_start TIMESTAMP WITH TIME ZONE,
    period_end TIMESTAMP WITH TIME ZONE,
    zone_snapshot_json JSON NOT NULL,
    analysis_json JSON NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL,
    CONSTRAINT uq_zone_events_frame_rule UNIQUE (frame_id, rule_id)
);

CREATE INDEX ix_zone_events_agent_id ON zone_events (agent_id);
CREATE INDEX ix_zone_events_zone_id ON zone_events (zone_id);
CREATE INDEX ix_zone_events_rule_id ON zone_events (rule_id);
CREATE INDEX ix_zone_events_frame_id ON zone_events (frame_id);
CREATE INDEX ix_zone_events_captured_at ON zone_events (captured_at);
