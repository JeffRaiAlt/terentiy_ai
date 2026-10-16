CREATE TABLE zones (
    id VARCHAR(36) PRIMARY KEY,
    agent_id VARCHAR(36) NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    camera_id VARCHAR(255) NOT NULL,
    name VARCHAR(40) NOT NULL,
    polygon_json JSON NOT NULL,
    reference_frame_id VARCHAR(36) NOT NULL,
    reference_media_id VARCHAR(36) NOT NULL,
    state VARCHAR(32) NOT NULL,
    version INTEGER NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL,
    updated_at TIMESTAMP WITH TIME ZONE NOT NULL
);
CREATE INDEX ix_zones_agent_id ON zones (agent_id);
CREATE INDEX ix_zones_state ON zones (state);

CREATE TABLE zone_bindings (
    id VARCHAR(36) PRIMARY KEY,
    zone_id VARCHAR(36) NOT NULL UNIQUE REFERENCES zones(id) ON DELETE CASCADE,
    zone_version INTEGER NOT NULL,
    bound_at TIMESTAMP WITH TIME ZONE NOT NULL,
    validated_frame_id VARCHAR(36) NOT NULL,
    accepted_observations INTEGER NOT NULL,
    evaluator_version VARCHAR(64) NOT NULL
);

CREATE TABLE zone_binding_sessions (
    id VARCHAR(36) PRIMARY KEY,
    zone_id VARCHAR(36) NOT NULL REFERENCES zones(id) ON DELETE CASCADE,
    zone_version INTEGER NOT NULL,
    state VARCHAR(32) NOT NULL,
    started_at TIMESTAMP WITH TIME ZONE NOT NULL,
    expires_at TIMESTAMP WITH TIME ZONE NOT NULL,
    required_observations INTEGER NOT NULL,
    accepted_observations INTEGER NOT NULL DEFAULT 0,
    last_frame_captured_at TIMESTAMP WITH TIME ZONE,
    last_observation_json JSON,
    saw_frame BOOLEAN NOT NULL DEFAULT FALSE,
    saw_person BOOLEAN NOT NULL DEFAULT FALSE,
    saw_support_point BOOLEAN NOT NULL DEFAULT FALSE,
    binding_id VARCHAR(36) REFERENCES zone_bindings(id) ON DELETE SET NULL,
    failure_code VARCHAR(64),
    failure_message TEXT,
    finished_at TIMESTAMP WITH TIME ZONE
);
CREATE INDEX ix_zone_binding_sessions_zone_id ON zone_binding_sessions (zone_id);
CREATE INDEX ix_zone_binding_sessions_state ON zone_binding_sessions (state);
CREATE INDEX ix_zone_binding_sessions_binding_id ON zone_binding_sessions (binding_id);
CREATE UNIQUE INDEX uq_zone_binding_sessions_active_zone ON zone_binding_sessions (zone_id)
    WHERE state IN ('waiting_for_frame', 'waiting_for_person', 'collecting');
