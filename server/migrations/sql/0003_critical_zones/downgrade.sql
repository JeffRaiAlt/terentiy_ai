-- Roll back critical zones.

DROP INDEX ix_zone_events_captured_at;
DROP INDEX ix_zone_events_frame_id;
DROP INDEX ix_zone_events_rule_id;
DROP INDEX ix_zone_events_zone_id;
DROP INDEX ix_zone_events_agent_id;
DROP TABLE zone_events;

DROP TABLE zone_settings;

DROP INDEX ix_zone_rules_zone_id;
DROP TABLE zone_rules;

DROP INDEX ix_zones_agent_id;
DROP TABLE zones;
