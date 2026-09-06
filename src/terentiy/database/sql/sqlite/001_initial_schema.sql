CREATE TABLE households (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE mobile_devices (
    id TEXT PRIMARY KEY,
    household_id TEXT NOT NULL,
    pin_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(household_id) REFERENCES households(id)
);

CREATE TABLE access_tokens (
    token_hash TEXT PRIMARY KEY,
    principal_type TEXT NOT NULL,
    principal_id TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE agents (
    id TEXT PRIMARY KEY,
    household_id TEXT NOT NULL,
    name TEXT NOT NULL,
    camera_id TEXT NOT NULL,
    software_version TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(household_id) REFERENCES households(id)
);

CREATE TABLE device_status (
    agent_id TEXT PRIMARY KEY,
    reported_at TEXT NOT NULL,
    agent_online INTEGER NOT NULL,
    camera_connected INTEGER NOT NULL,
    stream_active INTEGER NOT NULL,
    ml_ready INTEGER NOT NULL,
    queue_size INTEGER NOT NULL,
    software_version TEXT NOT NULL,
    model_version TEXT,
    last_frame_at TEXT,
    FOREIGN KEY(agent_id) REFERENCES agents(id)
);
