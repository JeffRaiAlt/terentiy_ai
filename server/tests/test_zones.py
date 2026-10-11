"""Критические зоны без моделей и БД: геометрия, точка опоры и автомат событий."""

from __future__ import annotations

import unittest
from datetime import datetime, time, timedelta, timezone

from terentiy_server.domain.types import ZoneTriggerType
from terentiy_server.ml.rule_interfaces import Keypoint, PoseObservation
from terentiy_server.ml.zones import (
    AnchorQuality,
    AnchorSource,
    ZoneDefinition,
    ZoneEvaluator,
    ZoneRuleConfig,
    ZoneSchedule,
    anchor_point,
    parse_schedule,
    point_in_polygon,
    polygon_error,
)


BASE = datetime(2026, 10, 10, 12, 0, tzinfo=timezone.utc)
WIDTH, HEIGHT = 1000, 1000
SQUARE = ((0.2, 0.2), (0.6, 0.2), (0.6, 0.6), (0.2, 0.6))


def standing(track_id: int, foot_x: float, foot_y: float, *, ankles: bool = True) -> PoseObservation:
    """Стоящий человек высотой 400 px, ступни в нормализованной точке."""
    x, y = foot_x * WIDTH, foot_y * HEIGHT
    keypoints = (
        (Keypoint("left_ankle", x - 10, y, 0.9), Keypoint("right_ankle", x + 10, y, 0.9)) if ankles else ()
    )
    return PoseObservation(BASE, track_id, (x - 60, y - 400, x + 60, y + 5), keypoints)


def zone(trigger: ZoneTriggerType, seconds: int | None = None, *, version: int = 1, schedule: ZoneSchedule | None = None) -> ZoneDefinition:
    return ZoneDefinition("zone-1", version, "Плита", SQUARE, trigger, seconds, schedule)


class GeometryTests(unittest.TestCase):
    def test_point_inside_outside_and_on_border(self) -> None:
        self.assertTrue(point_in_polygon(0.4, 0.4, SQUARE))
        self.assertFalse(point_in_polygon(0.7, 0.4, SQUARE))
        self.assertTrue(point_in_polygon(0.2, 0.4, SQUARE))

    def test_concave_polygon(self) -> None:
        concave = ((0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.5, 0.4), (0.1, 0.9))
        self.assertFalse(point_in_polygon(0.5, 0.7, concave))
        self.assertTrue(point_in_polygon(0.2, 0.7, concave))

    def test_polygon_validation(self) -> None:
        self.assertIsNone(polygon_error(SQUARE))
        self.assertIn("vertices", polygon_error(SQUARE[:2]) or "")
        self.assertIn("[0, 1]", polygon_error(((0, 0), (1.2, 0), (1, 1))) or "")
        self.assertIn("intersect", polygon_error(((0.2, 0.2), (0.6, 0.6), (0.6, 0.2), (0.2, 0.6))) or "")
        self.assertIn("small", polygon_error(((0.1, 0.1), (0.15, 0.1), (0.15, 0.15))) or "")

    def test_schedule_crossing_midnight(self) -> None:
        schedule = parse_schedule({"from": "23:00", "to": "07:00", "timezone": "Europe/Moscow"})
        assert schedule is not None
        self.assertTrue(schedule.is_active(datetime(2026, 10, 10, 21, 0, tzinfo=timezone.utc)))  # 00:00 MSK
        self.assertFalse(schedule.is_active(datetime(2026, 10, 10, 9, 0, tzinfo=timezone.utc)))  # 12:00 MSK
        with self.assertRaises(ValueError):
            parse_schedule({"from": "23:00", "to": "23:00", "timezone": "Europe/Moscow"})
        with self.assertRaises(ValueError):
            parse_schedule({"from": "23:00", "to": "07:00", "timezone": "Mars/Base"})


class AnchorTests(unittest.TestCase):
    def test_priority_ankles_then_bbox_bottom(self) -> None:
        point = anchor_point(standing(1, 0.4, 0.5), WIDTH, HEIGHT, 0.25, 1.2)
        self.assertEqual(AnchorSource.ANKLES, point.source)
        self.assertAlmostEqual(0.5, point.y)
        no_ankles = anchor_point(standing(1, 0.4, 0.5, ankles=False), WIDTH, HEIGHT, 0.25, 1.2)
        self.assertEqual(AnchorSource.BBOX_BOTTOM, no_ankles.source)

    def test_weak_ankle_is_ignored(self) -> None:
        observation = PoseObservation(BASE, 1, (300, 100, 420, 505), (
            Keypoint("left_ankle", 350, 500, 0.9), Keypoint("right_ankle", 370, 500, 0.1),
        ))
        self.assertEqual(AnchorSource.ANKLE, anchor_point(observation, WIDTH, HEIGHT, 0.25, 1.2).source)

    def test_cut_off_feet_are_partial(self) -> None:
        observation = PoseObservation(BASE, 1, (300, 600, 420, 1000), ())
        self.assertEqual(AnchorQuality.PARTIAL, anchor_point(observation, WIDTH, HEIGHT, 0.25, 1.2).quality)

    def test_lying_person_uses_hips(self) -> None:
        observation = PoseObservation(BASE, 1, (200, 400, 600, 500), (
            Keypoint("left_hip", 400, 450, 0.9), Keypoint("right_hip", 420, 460, 0.9),
            Keypoint("left_ankle", 590, 480, 0.9), Keypoint("right_ankle", 595, 490, 0.9),
        ))
        point = anchor_point(observation, WIDTH, HEIGHT, 0.25, 1.2)
        self.assertEqual(AnchorSource.HIPS, point.source)
        self.assertAlmostEqual(0.41, point.x)


class EvaluatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.evaluator = ZoneEvaluator(ZoneRuleConfig(enter_frames=2, exit_grace_seconds=5, absence_arm_seconds=60, cooldown_seconds=600), 0.25, 1.2)

    def step(self, zones: list[ZoneDefinition], seconds: float, *people: PoseObservation) -> dict:
        return self.evaluator.evaluate("agent", BASE + timedelta(seconds=seconds), WIDTH, HEIGHT, people, zones)[0]

    def run_frames(self, zones: list[ZoneDefinition], start: int, stop: int, *people: PoseObservation) -> list[dict]:
        return [self.step(zones, second, *people) for second in range(start, stop)]

    @staticmethod
    def events(results: list[dict]) -> list[dict]:
        return [result["event"] for result in results if result["event"]]

    def test_instant_needs_consecutive_frames_and_fires_once(self) -> None:
        zones = [zone(ZoneTriggerType.INSTANT)]
        inside = standing(1, 0.4, 0.4)
        first = self.step(zones, 0, inside)
        self.assertIsNone(first["event"])
        second = self.step(zones, 1, inside)
        self.assertEqual("zone_entered", second["event"]["event_type"])
        self.assertEqual("Плита", second["event"]["zone"]["name"])
        self.assertEqual([], self.events(self.run_frames(zones, 2, 30, inside)))

    def test_single_false_frame_does_not_enter(self) -> None:
        zones = [zone(ZoneTriggerType.INSTANT)]
        results = [self.step(zones, 0, standing(1, 0.4, 0.4)), self.step(zones, 1, standing(1, 0.9, 0.9)), self.step(zones, 2, standing(1, 0.4, 0.4))]
        self.assertEqual([], self.events(results))

    def test_person_in_front_of_zone_is_outside(self) -> None:
        # Ступни ниже зоны, но корпус визуально перекрывает её.
        results = self.run_frames([zone(ZoneTriggerType.INSTANT)], 0, 5, standing(1, 0.4, 0.75))
        self.assertEqual([], self.events(results))

    def test_dwell_fires_after_seconds_and_survives_short_gaps(self) -> None:
        zones = [zone(ZoneTriggerType.DWELL, 20)]
        inside, outside = standing(1, 0.4, 0.4), standing(1, 0.9, 0.9)
        results = self.run_frames(zones, 0, 10, inside)
        results += self.run_frames(zones, 10, 13, outside)  # пропуск короче grace
        results += self.run_frames(zones, 13, 25, inside)
        events = self.events(results)
        self.assertEqual(1, len(events))
        self.assertEqual("zone_dwell", events[0]["event_type"])
        self.assertEqual("2026-10-10T12:00:00Z", events[0]["occupied_since"])
        fired_at = next(index for index, result in enumerate(results) if result["event"])
        self.assertEqual(20, fired_at)

    def test_dwell_resets_after_long_exit(self) -> None:
        zones = [zone(ZoneTriggerType.DWELL, 20)]
        results = self.run_frames(zones, 0, 15, standing(1, 0.4, 0.4))
        results += self.run_frames(zones, 15, 22, standing(1, 0.9, 0.9))
        results += self.run_frames(zones, 22, 35, standing(1, 0.4, 0.4))
        self.assertEqual([], self.events(results))

    def test_track_change_inside_zone_keeps_timer(self) -> None:
        zones = [zone(ZoneTriggerType.DWELL, 10)]
        results = self.run_frames(zones, 0, 6, standing(1, 0.4, 0.4))
        results += self.run_frames(zones, 6, 12, standing(7, 0.41, 0.4))
        self.assertEqual(1, len(self.events(results)))

    def test_two_people_give_one_event(self) -> None:
        results = self.run_frames([zone(ZoneTriggerType.INSTANT)], 0, 4, standing(1, 0.3, 0.4), standing(2, 0.5, 0.4))
        events = self.events(results)
        self.assertEqual(1, len(events))
        self.assertEqual([1, 2], events[0]["track_ids"])

    def test_partial_point_does_not_open_but_extends(self) -> None:
        zones = [ZoneDefinition("bottom", 1, "Дверь", ((0.3, 0.8), (0.7, 0.8), (0.7, 1.0), (0.3, 1.0)), ZoneTriggerType.DWELL, 10, None)]
        cut_off = PoseObservation(BASE, 1, (400, 600, 520, 1000), ())
        self.assertEqual([], self.events(self.run_frames(zones, 0, 15, cut_off)))
        results = self.run_frames(zones, 15, 18, standing(1, 0.5, 0.9))
        results += self.run_frames(zones, 18, 30, cut_off)
        self.assertEqual(1, len(self.events(results)))

    def test_absence_requires_arming_and_fires_when_not_returned(self) -> None:
        zones = [zone(ZoneTriggerType.ABSENCE, 30)]
        inside, outside = standing(1, 0.4, 0.4), standing(1, 0.9, 0.9)
        # Короткое пребывание не взводит зону.
        results = self.run_frames(zones, 0, 20, inside) + self.run_frames(zones, 20, 70, outside)
        self.assertEqual([], self.events(results))
        # Долгое пребывание, уход и отсутствие дольше 30 с.
        results = self.run_frames(zones, 70, 140, inside) + self.run_frames(zones, 140, 180, outside)
        events = self.events(results)
        self.assertEqual(1, len(events))
        self.assertEqual("zone_absence", events[0]["event_type"])
        self.assertEqual("2026-10-10T12:02:19Z", events[0]["left_at"])

    def test_absence_cancelled_by_return(self) -> None:
        zones = [zone(ZoneTriggerType.ABSENCE, 30)]
        inside, outside = standing(1, 0.4, 0.4), standing(1, 0.9, 0.9)
        results = self.run_frames(zones, 0, 70, inside) + self.run_frames(zones, 70, 90, outside)
        results += self.run_frames(zones, 90, 130, inside)
        self.assertEqual([], self.events(results))

    def test_absence_does_not_fire_when_camera_stops(self) -> None:
        zones = [zone(ZoneTriggerType.ABSENCE, 30)]
        self.run_frames(zones, 0, 70, standing(1, 0.4, 0.4))
        # Кадров нет 5 минут: состояние сбрасывается без события.
        self.assertIsNone(self.step(zones, 370)["event"])

    def test_cooldown_suppresses_repeated_entry(self) -> None:
        zones = [zone(ZoneTriggerType.INSTANT)]
        inside, outside = standing(1, 0.4, 0.4), standing(1, 0.9, 0.9)
        results = self.run_frames(zones, 0, 3, inside) + self.run_frames(zones, 3, 10, outside) + self.run_frames(zones, 10, 13, inside)
        self.assertEqual(1, len(self.events(results)))
        self.assertTrue(any(result.get("suppressed") == "cooldown" for result in results))
        results = self.run_frames(zones, 13, 20, outside) + self.run_frames(zones, 620, 623, inside)
        self.assertEqual(1, len(self.events(results)))

    def test_schedule_outside_interval_is_inactive(self) -> None:
        # 12:00 UTC = 15:00 MSK, зона следит только ночью.
        night = ZoneSchedule(time(23, 0), time(7, 0), "Europe/Moscow")
        results = self.run_frames([zone(ZoneTriggerType.INSTANT, schedule=night)], 0, 5, standing(1, 0.4, 0.4))
        self.assertEqual({"inactive"}, {result["state"] for result in results})
        self.assertEqual([], self.events(results))

    def test_zone_version_change_restarts_state(self) -> None:
        self.run_frames([zone(ZoneTriggerType.DWELL, 10)], 0, 8, standing(1, 0.4, 0.4))
        results = self.run_frames([zone(ZoneTriggerType.DWELL, 10, version=2)], 8, 12, standing(1, 0.4, 0.4))
        self.assertEqual([], self.events(results))

    def test_two_rules_on_one_zone_are_independent(self) -> None:
        instant = ZoneDefinition("zone-1", 1, "Плита", SQUARE, ZoneTriggerType.INSTANT, None, None, rule_id="r-instant")
        dwell = ZoneDefinition("zone-1", 1, "Плита", SQUARE, ZoneTriggerType.DWELL, 10, None, rule_id="r-dwell")
        results = [self.evaluator.evaluate("agent", BASE + timedelta(seconds=second), WIDTH, HEIGHT, [standing(1, 0.4, 0.4)], [instant, dwell])
                   for second in range(0, 12)]
        events = [(r["rule_id"], r["event"]["event_type"]) for frame in results for r in frame if r["event"]]
        self.assertEqual([("r-instant", "zone_entered"), ("r-dwell", "zone_dwell")], events)

    def test_time_rewind_resets_state(self) -> None:
        zones = [zone(ZoneTriggerType.DWELL, 10)]
        self.run_frames(zones, 100, 108, standing(1, 0.4, 0.4))
        results = self.run_frames(zones, 0, 5, standing(1, 0.4, 0.4))
        self.assertEqual([], self.events(results))


def check_zone(trigger: ZoneTriggerType, *, seconds: int | None = None, schedule: ZoneSchedule | None = None,
               state: dict | None = None, rule_version: int = 1) -> ZoneDefinition:
    return ZoneDefinition("kitchen", 1, "Кухня", SQUARE, trigger, seconds, schedule, rule_id="r-check", rule_version=rule_version, state=state)


# Окно 12:10–12:40 UTC каждый день; BASE — 12:00 UTC.
WINDOW = ZoneSchedule(time(12, 10), time(12, 40), "UTC")


class ScheduleDaysTests(unittest.TestCase):
    def test_days_of_week(self) -> None:
        saturday_noon = datetime(2026, 10, 10, 12, 0, tzinfo=timezone.utc)
        self.assertIsNotNone(ZoneSchedule(None, None, "UTC", frozenset({6})).window_at(saturday_noon))
        self.assertIsNone(ZoneSchedule(None, None, "UTC", frozenset({7})).window_at(saturday_noon))
        whole_day = ZoneSchedule(None, None, "Europe/Moscow").window_at(saturday_noon)
        self.assertEqual((datetime(2026, 10, 9, 21, 0, tzinfo=timezone.utc), datetime(2026, 10, 10, 21, 0, tzinfo=timezone.utc)), whole_day)

    def test_overnight_interval_belongs_to_start_day(self) -> None:
        friday_night = ZoneSchedule(time(23, 0), time(7, 0), "UTC", frozenset({5}))
        self.assertTrue(friday_night.is_active(datetime(2026, 10, 10, 3, 0, tzinfo=timezone.utc)))  # суббота 03:00
        self.assertFalse(friday_night.is_active(datetime(2026, 10, 10, 23, 30, tzinfo=timezone.utc)))  # суббота 23:30
        self.assertEqual(
            (datetime(2026, 10, 9, 23, 0, tzinfo=timezone.utc), datetime(2026, 10, 10, 7, 0, tzinfo=timezone.utc)),
            friday_night.window_at(datetime(2026, 10, 10, 3, 0, tzinfo=timezone.utc)),
        )

    def test_parse_days(self) -> None:
        schedule = parse_schedule({"days": [1, 3, 5], "timezone": "Europe/Moscow"})
        assert schedule is not None
        self.assertFalse(schedule.has_hours)
        self.assertEqual({"timezone": "Europe/Moscow", "days": [1, 3, 5]}, schedule.as_json())
        for bad in ({"days": [], "timezone": "UTC"}, {"days": [0], "timezone": "UTC"}, {"days": [1, 1], "timezone": "UTC"},
                    {"from": "08:00", "timezone": "UTC"}):
            with self.assertRaises(ValueError):
                parse_schedule(bad)


class CheckTests(unittest.TestCase):
    """«Не посетил в окне» и «не посещал N дней»."""

    def setUp(self) -> None:
        self.evaluator = ZoneEvaluator(ZoneRuleConfig(), 0.25, 1.2)

    def frames(self, zones: list[ZoneDefinition], start: int, stop: int, step: int, *people: PoseObservation,
               evaluator: ZoneEvaluator | None = None) -> list[dict]:
        evaluator = evaluator or self.evaluator
        return [
            evaluator.evaluate("agent", BASE + timedelta(seconds=second), WIDTH, HEIGHT, people, zones)[0]
            for second in range(start, stop, step)
        ]

    @staticmethod
    def events(results: list[dict]) -> list[dict]:
        return [result["event"] for result in results if result["event"]]

    def test_missed_window_fires_after_window_end(self) -> None:
        zones = [check_zone(ZoneTriggerType.MISSED_WINDOW, schedule=WINDOW)]
        results = self.frames(zones, 0, 3000, 30, standing(1, 0.9, 0.9))
        events = self.events(results)
        self.assertEqual(1, len(events))
        self.assertEqual("zone_missed_window", events[0]["event_type"])
        self.assertEqual("2026-10-10T12:10:00Z", events[0]["period_start"])
        self.assertEqual("2026-10-10T12:40:00Z", events[0]["period_end"])
        self.assertEqual(0.0, events[0]["uncovered_seconds"])
        fired = next(index for index, result in enumerate(results) if result["event"])
        self.assertEqual(80, fired)  # первый кадр в 12:40

    def test_visit_of_twenty_seconds_satisfies_window(self) -> None:
        zones = [check_zone(ZoneTriggerType.MISSED_WINDOW, schedule=WINDOW)]
        outside, inside = standing(1, 0.9, 0.9), standing(1, 0.4, 0.4)
        results = self.frames(zones, 0, 1200, 30, outside)
        results += self.frames(zones, 1200, 1226, 2, inside)
        results += self.frames(zones, 1230, 3000, 30, outside)
        self.assertEqual([], self.events(results))
        visits = [result["visit_at"] for result in results if "visit_at" in result]
        self.assertEqual(["2026-10-10T12:20:00Z"], visits)

    def test_short_visit_is_not_counted(self) -> None:
        zones = [check_zone(ZoneTriggerType.MISSED_WINDOW, schedule=WINDOW)]
        outside, inside = standing(1, 0.9, 0.9), standing(1, 0.4, 0.4)
        results = self.frames(zones, 0, 1200, 30, outside)
        results += self.frames(zones, 1200, 1214, 2, inside)
        results += self.frames(zones, 1230, 3000, 30, outside)
        self.assertEqual(["zone_missed_window"], [event["event_type"] for event in self.events(results)])

    def test_camera_gap_gives_unverified(self) -> None:
        zones = [check_zone(ZoneTriggerType.MISSED_WINDOW, schedule=WINDOW)]
        outside = standing(1, 0.9, 0.9)
        # Камера работала до 12:15 и вернулась в 12:45.
        results = self.frames(zones, 0, 900, 30, outside) + self.frames(zones, 2700, 2800, 30, outside)
        events = self.events(results)
        self.assertEqual(["zone_unverified"], [event["event_type"] for event in events])
        self.assertEqual(1530.0, events[0]["uncovered_seconds"])  # последний кадр в 12:14:30
        self.assertEqual("2026-10-10T12:40:00Z", events[0]["period_end"])

    def test_window_missed_entirely_while_camera_was_off(self) -> None:
        zones = [check_zone(ZoneTriggerType.MISSED_WINDOW, schedule=WINDOW)]
        outside = standing(1, 0.9, 0.9)
        # Камера молчала с 12:05 до 12:50 — всё окно 12:10–12:40.
        results = self.frames(zones, 0, 330, 30, outside) + self.frames(zones, 3000, 3100, 30, outside)
        events = self.events(results)
        self.assertEqual(["zone_unverified"], [event["event_type"] for event in events])
        self.assertEqual(("2026-10-10T12:10:00Z", "2026-10-10T12:40:00Z"), (events[0]["period_start"], events[0]["period_end"]))
        # Окна за несколько дней без камеры сводятся в одно сообщение.
        later = self.frames(zones, 3 * 86_400, 3 * 86_400 + 60, 30, outside)
        events = self.events(later)
        self.assertEqual(1, len(events))
        self.assertEqual(("2026-10-11T12:10:00Z", "2026-10-12T12:40:00Z"), (events[0]["period_start"], events[0]["period_end"]))

    def test_window_seen_from_the_middle_is_not_judged(self) -> None:
        zones = [check_zone(ZoneTriggerType.MISSED_WINDOW, schedule=WINDOW)]
        results = self.frames(zones, 1500, 3000, 30, standing(1, 0.9, 0.9))
        self.assertEqual([], self.events(results))

    def test_progress_survives_worker_restart(self) -> None:
        outside, inside = standing(1, 0.9, 0.9), standing(1, 0.4, 0.4)
        zones = [check_zone(ZoneTriggerType.MISSED_WINDOW, schedule=WINDOW)]
        results = self.frames(zones, 0, 1200, 30, outside) + self.frames(zones, 1200, 1226, 2, inside)
        saved = [r["rule_state"] for r in results if "rule_state" in r][-1]
        self.assertTrue(saved["visited"])
        # Новый worker получает состояние из БД и помнит визит.
        restarted = ZoneEvaluator(ZoneRuleConfig(), 0.25, 1.2)
        zones = [check_zone(ZoneTriggerType.MISSED_WINDOW, schedule=WINDOW, state=saved)]
        self.assertEqual([], self.events(self.frames(zones, 1230, 3000, 30, outside, evaluator=restarted)))

    def test_changed_rule_starts_over(self) -> None:
        outside = standing(1, 0.9, 0.9)
        self.frames([check_zone(ZoneTriggerType.MISSED_WINDOW, schedule=WINDOW)], 0, 1200, 30, outside)
        changed = [check_zone(ZoneTriggerType.MISSED_WINDOW, schedule=WINDOW, rule_version=2)]
        # Новая версия впервые видит окно с середины — его не судит.
        self.assertEqual([], self.events(self.frames(changed, 1230, 3000, 30, outside)))

    def test_no_visit_period_fires_and_repeats(self) -> None:
        zones = [check_zone(ZoneTriggerType.NO_VISIT, seconds=600)]
        results = self.frames(zones, 0, 1230, 30, standing(1, 0.9, 0.9))
        events = self.events(results)
        self.assertEqual(["zone_no_visit", "zone_no_visit"], [event["event_type"] for event in events])
        self.assertEqual(("2026-10-10T12:00:00Z", "2026-10-10T12:10:00Z"), (events[0]["period_start"], events[0]["period_end"]))
        self.assertEqual("2026-10-10T12:10:00Z", events[1]["period_start"])

    def test_no_visit_reset_by_visit(self) -> None:
        zones = [check_zone(ZoneTriggerType.NO_VISIT, seconds=600)]
        outside, inside = standing(1, 0.9, 0.9), standing(1, 0.4, 0.4)
        results = self.frames(zones, 0, 480, 30, outside) + self.frames(zones, 480, 506, 2, inside)
        results += self.frames(zones, 510, 1050, 30, outside)
        self.assertEqual([], self.events(results))
        self.assertEqual(["zone_no_visit"], [event["event_type"] for event in self.events(self.frames(zones, 1050, 1140, 30, outside))])

    def test_no_visit_with_camera_off_is_unverified(self) -> None:
        zones = [check_zone(ZoneTriggerType.NO_VISIT, seconds=600)]
        outside = standing(1, 0.9, 0.9)
        results = self.frames(zones, 0, 60, 30, outside) + self.frames(zones, 610, 640, 30, outside)
        self.assertEqual(["zone_unverified"], [event["event_type"] for event in self.events(results)])



class StatePersistenceTests(unittest.TestCase):
    """Снимок состояния условия в БД: когда пишется и как восстанавливается."""

    def setUp(self) -> None:
        self.config = ZoneRuleConfig(enter_frames=2, exit_grace_seconds=5, state_checkpoint_seconds=30)
        self.evaluator = ZoneEvaluator(self.config, 0.25, 1.2)

    def run_frames(self, evaluator: ZoneEvaluator, zones: list[ZoneDefinition], start: int, stop: int, *people: PoseObservation) -> list[dict]:
        return [
            evaluator.evaluate("agent", BASE + timedelta(seconds=second), WIDTH, HEIGHT, people, zones)[0]
            for second in range(start, stop)
        ]

    def test_state_is_saved_on_change_and_checkpoint_only(self) -> None:
        zones = [ZoneDefinition("z", 1, "Плита", SQUARE, ZoneTriggerType.DWELL, 600, None, rule_id="r")]
        results = self.run_frames(self.evaluator, zones, 0, 61, standing(1, 0.4, 0.4))
        saved_at = [index for index, result in enumerate(results) if "rule_state" in result]
        # Первый кадр, два кадра входа, затем раз в 30 с.
        self.assertEqual([0, 1, 31], saved_at[:3])
        self.assertLessEqual(len(saved_at), 5)

    def test_dwell_continues_after_worker_restart(self) -> None:
        zones = [ZoneDefinition("z", 1, "Плита", SQUARE, ZoneTriggerType.DWELL, 60, None, rule_id="r")]
        results = self.run_frames(self.evaluator, zones, 0, 40, standing(1, 0.4, 0.4))
        snapshot = [result["rule_state"] for result in results if "rule_state" in result][-1]
        self.assertEqual("occupied", snapshot["phase"])
        # Новый worker с последним снимком: таймер идёт с прежнего входа.
        restarted = ZoneEvaluator(self.config, 0.25, 1.2)
        zones = [ZoneDefinition("z", 1, "Плита", SQUARE, ZoneTriggerType.DWELL, 60, None, rule_id="r", state=snapshot)]
        results = self.run_frames(restarted, zones, 40, 70, standing(1, 0.4, 0.4))
        events = [result["event"] for result in results if result["event"]]
        self.assertEqual(1, len(events))
        self.assertEqual("2026-10-10T12:00:00Z", events[0]["occupied_since"])

    def test_restored_state_is_dropped_after_long_camera_gap(self) -> None:
        zones = [ZoneDefinition("z", 1, "Плита", SQUARE, ZoneTriggerType.DWELL, 60, None, rule_id="r")]
        results = self.run_frames(self.evaluator, zones, 0, 40, standing(1, 0.4, 0.4))
        snapshot = [result["rule_state"] for result in results if "rule_state" in result][-1]
        restarted = ZoneEvaluator(self.config, 0.25, 1.2)
        zones = [ZoneDefinition("z", 1, "Плита", SQUARE, ZoneTriggerType.DWELL, 60, None, rule_id="r", state=snapshot)]
        # Кадров не было 10 минут: пребывание начинается заново.
        results = self.run_frames(restarted, zones, 640, 690, standing(1, 0.4, 0.4))
        self.assertEqual([], [result["event"] for result in results if result["event"]])

    def test_broken_snapshot_starts_clean(self) -> None:
        zones = [ZoneDefinition("z", 1, "Окно", SQUARE, ZoneTriggerType.INSTANT, None, None, rule_id="r", state={"phase": "flying"})]
        results = self.run_frames(self.evaluator, zones, 0, 3, standing(1, 0.4, 0.4))
        self.assertEqual(["zone_entered"], [result["event"]["event_type"] for result in results if result["event"]])

    def test_removed_rules_are_forgotten(self) -> None:
        window = check_zone(ZoneTriggerType.MISSED_WINDOW, schedule=WINDOW)
        self.run_frames(self.evaluator, [window], 0, 3)
        self.assertTrue(self.evaluator._checks["agent"])
        self.evaluator.evaluate("agent", BASE + timedelta(seconds=3), WIDTH, HEIGHT, [], [])
        self.assertEqual({}, self.evaluator._checks["agent"])
        self.assertEqual({}, self.evaluator._saved["agent"])

    def test_schedule_uses_home_timezone(self) -> None:
        schedule = parse_schedule({"from": "08:00", "to": "10:00", "timezone": "Asia/Yekaterinburg"}, "Europe/Moscow")
        assert schedule is not None
        self.assertEqual("Europe/Moscow", schedule.timezone)
        self.assertEqual({"from": "08:00", "to": "10:00", "days": [1, 2, 3, 4, 5, 6, 7]}, schedule.as_stored_json())


if __name__ == "__main__":
    unittest.main()
