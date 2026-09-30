CREATE TABLE agent_ml_leases (
    agent_id VARCHAR(36) PRIMARY KEY REFERENCES agents(id) ON DELETE CASCADE,
    worker_id VARCHAR(36) NOT NULL,
    expires_at TIMESTAMP WITH TIME ZONE NOT NULL,
    updated_at TIMESTAMP WITH TIME ZONE NOT NULL
);

CREATE INDEX ix_agent_ml_leases_worker_id ON agent_ml_leases (worker_id);
CREATE INDEX ix_agent_ml_leases_expires_at ON agent_ml_leases (expires_at);
