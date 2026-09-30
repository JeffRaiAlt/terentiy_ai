-- Roll back the initial Terentiy server schema.

DROP INDEX ix_agent_commands_status;
DROP INDEX ix_agent_commands_event_id;
DROP INDEX ix_agent_commands_agent_id;
DROP TABLE agent_commands;

DROP INDEX ix_fall_events_captured_at;
DROP INDEX ix_fall_events_agent_id;
DROP TABLE fall_events;

DROP INDEX ix_ml_jobs_status;
DROP TABLE ml_jobs;

DROP INDEX ix_captured_frames_captured_at;
DROP INDEX ix_captured_frames_agent_id;
DROP TABLE captured_frames;

DROP INDEX ix_media_assets_command_id;
DROP INDEX ix_media_assets_event_id;
DROP INDEX ix_media_assets_agent_id;
DROP TABLE media_assets;

DROP TABLE agent_statuses;

DROP INDEX ix_access_tokens_principal_id;
DROP INDEX ix_access_tokens_principal_type;
DROP TABLE access_tokens;

DROP INDEX ix_agents_household_id;
DROP TABLE agents;

DROP INDEX ix_mobile_devices_household_id;
DROP TABLE mobile_devices;

DROP TABLE households;
