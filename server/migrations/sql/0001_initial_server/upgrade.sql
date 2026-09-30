-- Initial PostgreSQL schema for the independent Terentiy server.

CREATE TABLE households (
    id VARCHAR(64) PRIMARY KEY,
    name VARCHAR(255) NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL
);

CREATE TABLE mobile_devices (
    id VARCHAR(255) PRIMARY KEY,
    household_id VARCHAR(64) NOT NULL REFERENCES households(id) ON DELETE CASCADE,
    pin_hash VARCHAR(255) NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL
);

CREATE INDEX ix_mobile_devices_household_id ON mobile_devices (household_id);

CREATE TABLE agents (
    id VARCHAR(36) PRIMARY KEY,
    household_id VARCHAR(64) NOT NULL REFERENCES households(id) ON DELETE CASCADE,
    name VARCHAR(255) NOT NULL,
    camera_id VARCHAR(255) NOT NULL,
    software_version VARCHAR(128) NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL
);

CREATE INDEX ix_agents_household_id ON agents (household_id);

CREATE TABLE access_tokens (
    token_hash VARCHAR(64) PRIMARY KEY,
    principal_type VARCHAR(16) NOT NULL,
    principal_id VARCHAR(255) NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL
);

CREATE INDEX ix_access_tokens_principal_type ON access_tokens (principal_type);
CREATE INDEX ix_access_tokens_principal_id ON access_tokens (principal_id);

CREATE TABLE agent_statuses (
    agent_id VARCHAR(36) PRIMARY KEY REFERENCES agents(id) ON DELETE CASCADE,
    reported_at TIMESTAMP WITH TIME ZONE NOT NULL,
    agent_online BOOLEAN NOT NULL,
    camera_connected BOOLEAN NOT NULL,
    stream_active BOOLEAN NOT NULL,
    queue_size INTEGER NOT NULL,
    software_version VARCHAR(128) NOT NULL,
    last_frame_at TIMESTAMP WITH TIME ZONE
);

CREATE TABLE media_assets (
    id VARCHAR(36) PRIMARY KEY,
    agent_id VARCHAR(36) NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    event_id VARCHAR(36),
    command_id VARCHAR(36),
    kind VARCHAR(16) NOT NULL,
    storage_key VARCHAR(512) NOT NULL UNIQUE,
    content_type VARCHAR(128) NOT NULL,
    byte_size INTEGER NOT NULL,
    sha256 VARCHAR(64) NOT NULL,
    captured_at TIMESTAMP WITH TIME ZONE,
    metadata_json JSON NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL,
    CONSTRAINT uq_media_assets_command_kind UNIQUE (command_id, kind)
);

CREATE INDEX ix_media_assets_agent_id ON media_assets (agent_id);
CREATE INDEX ix_media_assets_event_id ON media_assets (event_id);
CREATE INDEX ix_media_assets_command_id ON media_assets (command_id);

CREATE TABLE captured_frames (
    id VARCHAR(36) PRIMARY KEY,
    agent_id VARCHAR(36) NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    media_id VARCHAR(36) NOT NULL UNIQUE REFERENCES media_assets(id) ON DELETE CASCADE,
    camera_id VARCHAR(255) NOT NULL,
    captured_at TIMESTAMP WITH TIME ZONE NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    received_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
    analysis_json JSON
);

CREATE INDEX ix_captured_frames_agent_id ON captured_frames (agent_id);
CREATE INDEX ix_captured_frames_captured_at ON captured_frames (captured_at);

CREATE TABLE ml_jobs (
    id VARCHAR(36) PRIMARY KEY,
    frame_id VARCHAR(36) NOT NULL UNIQUE REFERENCES captured_frames(id) ON DELETE CASCADE,
    status VARCHAR(16) NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    locked_at TIMESTAMP WITH TIME ZONE,
    error_message TEXT,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL,
    completed_at TIMESTAMP WITH TIME ZONE
);

CREATE INDEX ix_ml_jobs_status ON ml_jobs (status);

CREATE TABLE fall_events (
    id VARCHAR(36) PRIMARY KEY,
    agent_id VARCHAR(36) NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    frame_id VARCHAR(36) NOT NULL UNIQUE REFERENCES captured_frames(id) ON DELETE CASCADE,
    captured_at TIMESTAMP WITH TIME ZONE NOT NULL,
    status VARCHAR(32) NOT NULL,
    analysis_json JSON NOT NULL,
    clip_media_id VARCHAR(36),
    created_at TIMESTAMP WITH TIME ZONE NOT NULL
);

CREATE INDEX ix_fall_events_agent_id ON fall_events (agent_id);
CREATE INDEX ix_fall_events_captured_at ON fall_events (captured_at);

CREATE TABLE agent_commands (
    id VARCHAR(36) PRIMARY KEY,
    agent_id VARCHAR(36) NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    event_id VARCHAR(36) REFERENCES fall_events(id) ON DELETE SET NULL,
    type VARCHAR(64) NOT NULL,
    payload_json JSON NOT NULL,
    status VARCHAR(16) NOT NULL,
    result_json JSON,
    error_code VARCHAR(128),
    error_message TEXT,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL,
    delivered_at TIMESTAMP WITH TIME ZONE,
    acknowledged_at TIMESTAMP WITH TIME ZONE
);

CREATE INDEX ix_agent_commands_agent_id ON agent_commands (agent_id);
CREATE INDEX ix_agent_commands_event_id ON agent_commands (event_id);
CREATE INDEX ix_agent_commands_status ON agent_commands (status);
