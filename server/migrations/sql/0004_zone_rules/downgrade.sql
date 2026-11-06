DROP TABLE monitoring_acknowledgements;
DROP TABLE monitoring_events;
DROP TABLE camera_monitoring_state;
DROP TABLE zone_rules;
ALTER TABLE zones DROP COLUMN enabled_at;
ALTER TABLE zones DROP COLUMN revision;
ALTER TABLE zones DROP COLUMN enabled;
