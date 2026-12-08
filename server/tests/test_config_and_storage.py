from __future__ import annotations

import os
import csv
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from terentiy_server.config.settings import ServerSettings
from terentiy_server.domain.types import MediaKind, PersonProvider, PoseProvider
from terentiy_server.diagnostics.sink import JsonlMlDiagnosticSink
from terentiy_server.diagnostic_report import (_pose_candidates, export_feature_rows,
                                               feature_fieldnames, render_report, run)
from terentiy_server.ml.analyzer import ServerFrameAnalyzer
from terentiy_server.ml.providers import (PersonCandidate, PoseCandidate, ProviderKeypoint,
                                          _non_maximum_suppression, _onnx_execution_providers, create_person_detector,
                                          create_pose_detector)
from terentiy_server.persistence.storage import FileSystemMediaStorage
from terentiy_server.security.hashing import password_hash, password_matches, token_hash


class ServerSettingsTests(unittest.TestCase):
    def test_onnx_provider_order_obeys_requested_device(self) -> None:
        self.assertEqual(["CPUExecutionProvider"], _onnx_execution_providers("cpu"))
        self.assertEqual(
            ["CUDAExecutionProvider", "CPUExecutionProvider"],
            _onnx_execution_providers("cuda:0"),
        )
        self.assertEqual(
            ["CUDAExecutionProvider", "CPUExecutionProvider"],
            _onnx_execution_providers("auto"),
        )
        with self.assertRaisesRegex(ValueError, "Unsupported ONNX device"):
            _onnx_execution_providers("mps")

    def test_nms_removes_lower_confidence_overlapping_person_bbox(self) -> None:
        strongest = PersonCandidate((10, 10, 110, 110), 0.9)
        duplicate = PersonCandidate((15, 15, 105, 105), 0.6)
        separate = PersonCandidate((200, 10, 300, 110), 0.7)

        result = _non_maximum_suppression([duplicate, separate, strongest], 0.45)

        self.assertEqual([strongest, separate], result)

    def test_nms_keeps_partially_overlapping_people_below_threshold(self) -> None:
        first = PersonCandidate((0, 0, 100, 100), 0.9)
        second = PersonCandidate((60, 0, 160, 100), 0.8)

        self.assertEqual(
            [first, second],
            _non_maximum_suppression([first, second], 0.45),
        )

    def test_local_environment_file_supplies_missing_values(self) -> None:
        project = Path(__file__).resolve().parents[1]
        source = (project / "config" / "server.example.toml").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as directory:
            local_project = Path(directory)
            config_directory = local_project / "config"
            config_directory.mkdir()
            config_path = config_directory / "server.toml"
            config_path.write_text(source, encoding="utf-8")
            (local_project / ".env.local").write_text(
                "TERENTIY_DATABASE_URL=postgresql+psycopg://local:pass@127.0.0.1:5432/terentiy\n"
                "TERENTIY_TOKEN_PEPPER=local-pepper\n"
                "TERENTIY_MEDIA_ROOT=../local-media\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                settings = ServerSettings.from_file(config_path)
        self.assertEqual("postgresql+psycopg://local:pass@127.0.0.1:5432/terentiy", settings.database.url)
        self.assertEqual((local_project / "local-media").resolve(), settings.storage.root_directory)

    def test_process_environment_has_priority_over_local_environment_file(self) -> None:
        project = Path(__file__).resolve().parents[1]
        source = (project / "config" / "server.example.toml").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as directory:
            local_project = Path(directory)
            config_directory = local_project / "config"
            config_directory.mkdir()
            config_path = config_directory / "server.toml"
            config_path.write_text(source, encoding="utf-8")
            (local_project / ".env.local").write_text(
                "TERENTIY_DATABASE_URL=postgresql+psycopg://local:pass@127.0.0.1:5432/terentiy\n"
                "TERENTIY_TOKEN_PEPPER=local-pepper\n",
                encoding="utf-8",
            )
            with patch.dict(
                os.environ,
                {
                    "TERENTIY_DATABASE_URL": "postgresql+psycopg://docker:pass@db:5432/terentiy",
                    "TERENTIY_TOKEN_PEPPER": "docker-pepper",
                },
                clear=True,
            ):
                settings = ServerSettings.from_file(config_path)
        self.assertEqual("postgresql+psycopg://docker:pass@db:5432/terentiy", settings.database.url)
        self.assertEqual("docker-pepper", settings.security.token_pepper)

    def test_example_config_is_self_contained_and_server_owned(self) -> None:
        project = Path(__file__).resolve().parents[1]
        # Проверяем только пример TOML и его defaults. Локальный .env.local и
        # environment процесса проверяются отдельными тестами выше, иначе
        # конфигурация рабочей машины меняет ожидаемый default (например, ML device).
        with (
            patch("terentiy_server.config.settings.load_dotenv"),
            patch.dict(
                os.environ,
                {
                    "TERENTIY_DATABASE_URL": "postgresql+psycopg://user:pass@db:5432/terentiy",
                    "TERENTIY_TOKEN_PEPPER": "test-pepper",
                    "TERENTIY_MEDIA_ROOT": "../runtime-media",
                },
                clear=True,
            ),
        ):
            settings = ServerSettings.from_file(project / "config" / "server.example.toml")
        self.assertEqual("postgresql+psycopg://user:pass@db:5432/terentiy", settings.database.url)
        self.assertEqual((project / "runtime-media").resolve(), settings.storage.root_directory)
        self.assertEqual("cpu", settings.ml.device)
        self.assertFalse(hasattr(settings, "agent"))
        self.assertFalse(settings.diagnostics.debug_images_enabled)

    def test_zone_stand_seconds_defaults_and_accepts_positive_override(self) -> None:
        source = (Path(__file__).resolve().parents[1] / "config" / "server.example.toml").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "server.toml"
            with patch.dict(os.environ, {
                "TERENTIY_DATABASE_URL": "postgresql+psycopg://user:pass@db:5432/terentiy",
                "TERENTIY_TOKEN_PEPPER": "test-pepper",
            }, clear=True):
                for replacement in ("recommended_stand_seconds = 0", "recommended_stand_seconds = 2.5"):
                    with self.subTest(replacement=replacement):
                        path.write_text(source.replace("recommended_stand_seconds = 10", replacement), encoding="utf-8")
                        with self.assertRaisesRegex(ValueError, "zones.recommended_stand_seconds"):
                            ServerSettings.from_file(path)
                path.write_text(source.replace("recommended_stand_seconds = 10", ""), encoding="utf-8")
                self.assertEqual(10, ServerSettings.from_file(path).zones.recommended_stand_seconds)
                path.write_text(source.split("[zones]", 1)[0], encoding="utf-8")
                self.assertEqual(10, ServerSettings.from_file(path).zones.recommended_stand_seconds)
                path.write_text(source.replace("recommended_stand_seconds = 10", "recommended_stand_seconds = 3"), encoding="utf-8")
                self.assertEqual(3, ServerSettings.from_file(path).zones.recommended_stand_seconds)

    def test_worker_rejects_missing_required_model_weights(self) -> None:
        project = Path(__file__).resolve().parents[1]
        with patch.dict(
            os.environ,
            {
                "TERENTIY_DATABASE_URL": "postgresql+psycopg://user:pass@db:5432/terentiy",
                "TERENTIY_TOKEN_PEPPER": "test-pepper",
            },
            clear=False,
        ):
            settings = ServerSettings.from_file(project / "tests" / "fixtures" / "server.toml")
        with self.assertRaisesRegex(RuntimeError, "weights were not found"):
            ServerFrameAnalyzer(settings.ml)

    def test_provider_factories_select_all_supported_adapters(self) -> None:
        project = Path(__file__).resolve().parents[1]
        with patch.dict(os.environ, {"TERENTIY_DATABASE_URL": "postgresql+psycopg://user:pass@db:5432/terentiy", "TERENTIY_TOKEN_PEPPER": "test-pepper"}, clear=False):
            settings = ServerSettings.from_file(project / "config" / "server.example.toml")
        with (
            patch("terentiy_server.ml.providers.UltralyticsPersonDetector", return_value="person-yolo") as yolo_person,
            patch("terentiy_server.ml.providers.OnnxRtmdetPersonDetector", return_value="person-rtmdet") as rtmdet,
            patch("terentiy_server.ml.providers.OnnxDFinePersonDetector", return_value="person-dfine") as dfine,
            patch("terentiy_server.ml.providers.RFDetrLargePersonDetector", return_value="person-rfdetr-large") as rfdetr,
            patch("terentiy_server.ml.providers.UltralyticsPoseDetector", return_value="pose-yolo") as yolo_pose,
            patch("terentiy_server.ml.providers.MediaPipePoseDetector", return_value="pose-mediapipe") as mediapipe,
            patch("terentiy_server.ml.providers.OnnxRtmposeDetector", return_value="pose-rtmpose") as rtmpose,
        ):
            self.assertEqual("person-yolo", create_person_detector(replace(settings.ml.person, provider=PersonProvider.ULTRALYTICS), "cpu"))
            self.assertEqual("person-dfine", create_person_detector(replace(settings.ml.person, provider=PersonProvider.DFINE), "cpu"))
            self.assertEqual("person-rfdetr-large", create_person_detector(replace(settings.ml.person, provider=PersonProvider.RFDETR_LARGE), "cpu"))
            self.assertEqual("person-rtmdet", create_person_detector(replace(settings.ml.person, provider=PersonProvider.RTMDET), "cpu"))
            self.assertEqual("pose-yolo", create_pose_detector(settings.ml.pose, "cpu"))
            self.assertEqual("pose-mediapipe", create_pose_detector(replace(settings.ml.pose, provider=PoseProvider.MEDIAPIPE), "cpu"))
            self.assertEqual("pose-rtmpose", create_pose_detector(replace(settings.ml.pose, provider=PoseProvider.ONNX_RTMPOSE), "cpu"))
        self.assertTrue(all(mock.called for mock in (yolo_person, rtmdet, dfine, rfdetr, yolo_pose, mediapipe, rtmpose)))

    def test_runtime_configuration_rejects_sqlite(self) -> None:
        project = Path(__file__).resolve().parents[1]
        source = (project / "tests" / "fixtures" / "server.toml").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "server.toml"
            config_path.write_text(
                source.replace("${TERENTIY_DATABASE_URL}", "sqlite+pysqlite:///not-a-runtime.db"),
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"TERENTIY_TOKEN_PEPPER": "test-pepper"}, clear=False):
                with self.assertRaisesRegex(ValueError, "PostgreSQL"):
                    ServerSettings.from_file(config_path)

    def test_top_down_pose_retries_rotated_crop_and_restores_coordinates(self) -> None:
        import numpy as np

        analyzer = object.__new__(ServerFrameAnalyzer)
        analyzer.config = SimpleNamespace(pose=SimpleNamespace(
            top_down_crop_margin_ratio=0.2, keypoint_confidence_threshold=0.25,
        ), tracking_iou_threshold=0.2)
        analyzer.rules = SimpleNamespace(keypoint_span_initial_pixels=1, keypoint_span_tracked_pixels=1)
        pose = PoseCandidate(None, 0.9, (
            ProviderKeypoint("left_hip", 2, 3, 0.8), ProviderKeypoint("right_hip", 4, 5, 0.8),
            ProviderKeypoint("left_shoulder", 16, 3, 0.8),
        ))
        analyzer._pose_model = Mock()
        analyzer._pose_model.detect.side_effect = [[], [pose]]
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        person = PersonCandidate((10, 20, 30, 60), 0.9)

        poses, diagnostics = analyzer._detect_poses(image, [person])

        self.assertEqual(2, analyzer._pose_model.detect.call_count)
        self.assertEqual([person.bbox_xyxy], [item[0] for item in poses])
        point = poses[0][1][0]
        # Crop: x=6..34, y=12..68. Inverse of 90° clockwise rotation is (x, y)=(y', h-1-x').
        self.assertEqual((9, 65, 0.8), (point.x, point.y, point.confidence))
        self.assertEqual(1, diagnostics["raw_candidates"])
        self.assertEqual(1, diagnostics["accepted_candidates"])
        self.assertEqual({}, diagnostics["rejected_by_rule"])
        self.assertEqual("rotated_90", diagnostics["attempts"][0]["selected"])


class StorageAndSecurityTests(unittest.TestCase):
    def test_feature_export_preserves_lying_rules_and_accepts_older_records(self) -> None:
        rules = [
            {"stage": "confirmation", "rule": name, "value": 1.0, "unit": "boolean",
             "threshold": 1.0, "margin": 0.0, "score": 1.0, "weight": 0.0,
             "passed": True, "skip_reason": None, "parameters": {"reason": name}}
            for name in ("lying_position", "lower_body_at_upper_body_level")
        ]
        records = [
            {"frame_id": "older", "analysis": {"fall": {"track_reports": [{"track_id": 1}]}}},
            {"frame_id": "newer", "analysis": {"fall": {"track_reports": [{"track_id": 2, "rule_results": rules}]}}},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = export_feature_rows(records, Path(directory) / "features.csv")
            with path.open(encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(feature_fieldnames(), reader.fieldnames)
                rows = list(reader)
        self.assertEqual(2, len(rows))
        for rule in rules:
            prefix = "confirmation." + rule["rule"]
            for field, value in rule.items():
                if field in ("stage", "rule"):
                    continue
                expected = json.dumps(value, sort_keys=True) if field == "parameters" else "" if value is None else str(value)
                self.assertEqual(expected, rows[1][prefix + "." + field])
                self.assertEqual("", rows[0][prefix + "." + field])
        self.assertEqual("2", rows[1]["feature_schema_version"])

    def test_feature_export_has_fixed_schema_and_preserves_rule_metadata(self) -> None:
        record = {
            "event_type": "ml_analysis", "frame_id": "frame-1", "agent_id": "agent-1",
            "camera_id": "camera-1", "captured_at": "2026-10-06T10:00:00Z",
            "analysis": {
                "rule_configuration": {"fingerprint": "rules-123"},
                "fall": {
                    "status": "candidate", "detected": False,
                    "track_reports": [{
                        "track_id": 7, "status": "candidate",
                        "candidate_score": 0.8, "minimum_candidate_score": 1.0,
                        "confirmation_score": 0.0, "minimum_confirmation_score": 1.0,
                        "rule_results": [{
                            "rule": "angular_velocity", "stage": "candidate", "value": 80.0,
                            "unit": "deg/s", "threshold": 60.0, "margin": 1 / 3,
                            "score": 1.0, "weight": 0.75, "passed": False,
                            "skip_reason": "terminal_angle_below_threshold", "parameters": {"terminal_angle": 55.0},
                        }],
                    }],
                },
            },
        }
        without_rules = {
            "event_type": "ml_analysis", "frame_id": "frame-2", "agent_id": "agent-1",
            "analysis": {"rule_configuration": {"fingerprint": "rules-456"}, "fall": {"track_reports": [{"track_id": 8}]}},
        }
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.csv"
            second = Path(directory) / "second.csv"
            export_feature_rows([record], first)
            export_feature_rows([without_rules], second)
            with first.open(encoding="utf-8", newline="") as stream:
                first_reader = csv.DictReader(stream)
                first_fields = first_reader.fieldnames
                first_rows = list(first_reader)
            with second.open(encoding="utf-8", newline="") as stream:
                second_fields = csv.DictReader(stream).fieldnames

        self.assertEqual(feature_fieldnames(), first_fields)
        self.assertEqual(first_fields, second_fields)
        self.assertEqual("rules-123", first_rows[0]["configuration_fingerprint"])
        self.assertEqual("80.0", first_rows[0]["candidate.angular_velocity.value"])
        self.assertEqual("deg/s", first_rows[0]["candidate.angular_velocity.unit"])
        self.assertEqual("60.0", first_rows[0]["candidate.angular_velocity.threshold"])
        self.assertEqual(str(1 / 3), first_rows[0]["candidate.angular_velocity.margin"])
        self.assertEqual("0.75", first_rows[0]["candidate.angular_velocity.weight"])
        self.assertEqual("terminal_angle_below_threshold", first_rows[0]["candidate.angular_velocity.skip_reason"])
        self.assertEqual('{"terminal_angle": 55.0}', first_rows[0]["candidate.angular_velocity.parameters"])
        self.assertIn("confirmation.head_at_hip.skip_reason", first_fields)

    def test_diagnostic_run_writes_requested_feature_csv(self) -> None:
        project = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            diagnostics = root / "diagnostics"
            diagnostics.mkdir()
            html = root / "report.html"
            features = root / "features.csv"
            with patch.dict(os.environ, {
                "TERENTIY_DATABASE_URL": "postgresql+psycopg://user:pass@db:5432/terentiy",
                "TERENTIY_TOKEN_PEPPER": "test-pepper",
            }, clear=False):
                result = run(project / "tests" / "fixtures" / "server.toml", diagnostics, html, features)

            self.assertEqual(html, result)
            self.assertTrue(html.is_file())
            self.assertTrue(features.is_file())
            with features.open(encoding="utf-8", newline="") as stream:
                self.assertEqual(feature_fieldnames(), csv.DictReader(stream).fieldnames)

    def test_pose_rejection_labels_explain_keypoint_span_hysteresis(self) -> None:
        analysis = {"pose_diagnostics": {"raw_candidates": 2, "accepted_candidates": 0, "rejected_by_rule": {
            "MinimumKeypointSpanRule.initial": 1,
            "MinimumKeypointSpanRule.tracked": 1,
        }}}

        rendered = _pose_candidates(analysis, [])

        self.assertIn("слишком малый размах keypoints у новой детекции (строгий порог): 1", rendered)
        self.assertIn("слишком малый размах keypoints у уже отслеживаемого человека (пониженный порог): 1", rendered)

    def test_ml_diagnostics_are_append_only_jsonl_partitioned_by_date(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            sink = JsonlMlDiagnosticSink(Path(directory), "worker-1")
            sink.append("ml_analysis", {"agent_id": "agent-1", "fall_detected": False, "analysis": {"fall": {
                "candidate_score": 0.0, "candidate_score_required": 1.0,
                "confirmation_score": 0.0, "confirmation_score_required": 1.0,
                "track_reports": [],
            }}})
            paths = list(Path(directory).rglob("*.jsonl"))
            self.assertEqual(1, len(paths))
            rows = [json.loads(line) for line in paths[0].read_text(encoding="utf-8").splitlines()]
        self.assertEqual("ml_analysis", rows[0]["event_type"])
        self.assertEqual("worker-1", rows[0]["worker_id"])
        self.assertEqual("agent-1", rows[0]["agent_id"])

    def test_ml_diagnostic_report_shows_compact_pose_tracking_and_reason_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frame = root / "media" / "frame" / "ab" / "frame.jpg"
            frame.parent.mkdir(parents=True)
            frame.write_bytes(b"\xff\xd8jpeg")
            report = root / "report" / "ml-diagnostic-report.html"
            html = render_report([
                {
                    "event_type": "ml_analysis", "job_id": "job-1", "frame_id": "frame-1", "agent_id": "agent-1",
                    "captured_at": "2026-09-23T10:00:00Z", "storage_key": "frame/ab/frame.jpg",
                    "source_video_name": "fragment-01.mp4", "source_video_started_at_seconds": 0,
                    "source_video_ended_at_seconds": 20, "source_video_offset_seconds": 4.5,
                    "analysis": {"tracking": [{"track_id": 7, "method": "pose_recovery"}],
                                 "pose_diagnostics": {"attempts": [{"person_index": 0, "selected": "rotated_90",
                                     "attempts": [{"retry_reasons": ["missing_lower_body"]}]}]},
                                 "processing_time_ms": 12.5, "poses": [{"track_id": 7, "keypoints": [{}, {}]}], "fall": {
                        "detected": True, "status": "fall_confirmed", "track_id": 7,
                        "candidate_score": 1.0, "candidate_score_required": 1.0,
                        "confirmation_score": 1.0, "confirmation_score_required": 1.0,
                        "track_reports": [{
                            "track_id": 7, "status": "fall_confirmed",
                            "candidate_score": 1.0, "confirmation_score": 1.0,
                            "minimum_candidate_score": 1.0, "minimum_confirmation_score": 1.0,
                            "rule_results": [
                                {"rule": "angular_velocity", "stage": "candidate", "value": 80.0,
                                 "unit": "deg/s", "threshold": 60.0, "passed": True, "score": 1.0, "weight": 1.0},
                                {"rule": "terminal_body_angle", "stage": "confirmation", "value": 70.0,
                                 "unit": "deg", "threshold": 55.0, "passed": True, "score": 1.0, "weight": 1.0},
                            ],
                        }],
                    }},
                    "debug_image_path": "2026-09-23/frame-analysis.jpg",
                },
                {"event_type": "ml_job_persisted", "job_id": "job-1", "event_id": "event-1"},
            ], root / "media", report, root / "debug")
        self.assertIn("Кадр №", html)
        self.assertIn("Найдено pose", html)
        self.assertIn("Track ID", html)
        self.assertNotIn("Observation №", html)
        self.assertIn("Причина", html)
        self.assertIn("Инференс, мс", html)
        self.assertIn("Детекция", html)
        self.assertIn("&quot;решение&quot;: &quot;ПАДЕНИЕ&quot;", html)
        self.assertIn("привязка треков", html)
        self.assertIn("pose_recovery", html)
        self.assertIn("Качество pose и повторные попытки", html)
        self.assertIn("missing_lower_body", html)
        self.assertIn("rotated_90", html)
        self.assertIn("&quot;track_id&quot;: 7", html)
        self.assertIn("&quot;оценка кандидата&quot;: &quot;1.0 / 1.0&quot;", html)
        self.assertIn("&quot;оценка подтверждения&quot;: &quot;1.0 / 1.0&quot;", html)
        self.assertIn("&quot;люди (детектор)&quot;: 0", html)
        self.assertIn("правила не оценивались", html)
        self.assertNotIn("&quot;rule_results&quot;", html)
        self.assertIn(">7</td>", html)
        self.assertIn(">1</td>", html)
        self.assertIn("кадр недоступен", html)
        self.assertIn("Видео-фрагмент: fragment-01.mp4", html)
        self.assertIn('id="fragment-1"', html)
        self.assertIn("Конфигурация правил текущего запуска", html)

    def test_media_storage_and_hashes_are_persistent_and_bounded(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            storage = FileSystemMediaStorage(Path(directory))
            stored = storage.put("00000000-0000-0000-0000-000000000001", MediaKind.FRAME, ".jpg", b"\xff\xd8jpeg")
            self.assertEqual(b"\xff\xd8jpeg", storage.read(stored.storage_key))
            storage.delete(stored.storage_key)
            self.assertFalse((Path(directory) / stored.storage_key).exists())

    def test_password_and_token_hashes_do_not_store_raw_secrets(self) -> None:
        encoded = password_hash("123456")
        self.assertNotIn("123456", encoded)
        self.assertTrue(password_matches("123456", encoded))
        self.assertFalse(password_matches("654321", encoded))
        self.assertNotEqual(token_hash("token", "pepper"), token_hash("token", "other-pepper"))
