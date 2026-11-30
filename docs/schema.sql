-- SQLite schema generated from app/database/models.py (the application creates it with Base.metadata.create_all).
-- The LangGraph checkpoint tables live in a second file and are created by the checkpointer itself.

CREATE TABLE executions (
    id VARCHAR(40) NOT NULL,
    objective TEXT NOT NULL,
    status VARCHAR(32) NOT NULL,
    step_count INTEGER NOT NULL,
    final_answer TEXT,
    error TEXT,
    context JSON NOT NULL,
    created_at DATETIME NOT NULL,
    updated_at DATETIME NOT NULL,
    PRIMARY KEY (id)
);
CREATE INDEX ix_executions_status ON executions (status);

CREATE TABLE idempotency_records (
    "key" VARCHAR(128) NOT NULL,
    tool_name VARCHAR(64) NOT NULL,
    result JSON NOT NULL,
    created_at DATETIME NOT NULL,
    PRIMARY KEY ("key")
);

CREATE TABLE incidents (
    incident_id VARCHAR(32) NOT NULL,
    execution_id VARCHAR(40),
    call_key VARCHAR(128),
    title VARCHAR(200) NOT NULL,
    description TEXT NOT NULL,
    severity VARCHAR(8) NOT NULL,
    status VARCHAR(16) NOT NULL,
    created_at DATETIME NOT NULL,
    PRIMARY KEY (incident_id),
    UNIQUE (call_key)
);

CREATE TABLE approvals (
    id VARCHAR(40) NOT NULL,
    execution_id VARCHAR(40) NOT NULL,
    call_key VARCHAR(128) NOT NULL,
    tool_name VARCHAR(64) NOT NULL,
    arguments JSON NOT NULL,
    payload_hash VARCHAR(64) NOT NULL,
    status VARCHAR(16) NOT NULL,
    decided_by VARCHAR(128),
    reason TEXT,
    requested_at DATETIME NOT NULL,
    expires_at DATETIME NOT NULL,
    decided_at DATETIME,
    PRIMARY KEY (id),
    FOREIGN KEY(execution_id) REFERENCES executions (id),
    UNIQUE (call_key)
);
CREATE INDEX ix_approvals_execution_id ON approvals (execution_id);
CREATE INDEX ix_approvals_status ON approvals (status);

CREATE TABLE steps (
    id INTEGER NOT NULL,
    execution_id VARCHAR(40) NOT NULL,
    ts DATETIME NOT NULL,
    step INTEGER NOT NULL,
    type VARCHAR(48) NOT NULL,
    payload JSON NOT NULL,
    PRIMARY KEY (id),
    FOREIGN KEY(execution_id) REFERENCES executions (id)
);
CREATE INDEX ix_steps_execution_id ON steps (execution_id);
