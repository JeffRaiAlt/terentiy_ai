from __future__ import annotations

import json
import unittest
from datetime import datetime, timezone
from uuid import uuid4

# unittest discovery starts at ``server/tests``; importing the generic
# ``tests`` package here can instead resolve the repository-level test suite.
import test_api_flow as flow


class CurrentFrameTests(unittest.TestCase):
    """``GET /api/v1/agents/{agent_id}/cameras/{camera_id}/current-frame`` (mobile-server 2.0.0-draft)."""

    setUp = flow.ApiFlowTests.setUp
    tearDown = flow.ApiFlowTests.tearDown

    def _activate(self) -> None:
        agent = self.client.post("/api/v1/agents/activate", json={
            "installation_code": "INSTALL-TEST", "agent_name": "edge-1", "camera_id": "camera-1", "software_version": "1",
        }).json()
        self.agent_id = agent["agent_id"]
        self.agent_headers = {"Authorization": f"Bearer {agent['device_token']}"}
        mobile = self.client.post("/api/v1/mobile/activate", json={
            "installation_code": "INSTALL-TEST", "device_id": "phone-1", "pin": "123456",
        })
        self.assertEqual(201, mobile.status_code, mobile.text)
        self.phone = {"Authorization": f"Bearer {mobile.json()['access_token']}"}
        self.url = f"/api/v1/agents/{self.agent_id}/cameras/camera-1/current-frame"

    def _upload(self) -> str:
        frame_id = str(uuid4())
        metadata = {
            "frame_id": frame_id, "camera_id": "camera-1", "width": 640, "height": 480,
            "captured_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        }
        response = self.client.post(
            f"/api/v1/agents/{self.agent_id}/frames",
            headers=self.agent_headers,
            data={"metadata": json.dumps(metadata)},
            files={"image": ("frame.jpg", b"\xff\xd8" + frame_id.encode(), "image/jpeg")},
        )
        self.assertEqual(202, response.status_code, response.text)
        return frame_id

    def test_returns_latest_frame_in_contract_shape(self) -> None:
        self._activate()
        before = self.client.get(self.url, headers=self.phone)
        self.assertEqual(404, before.status_code)
        self.assertEqual("camera_unavailable", before.json()["code"])

        self._upload()
        latest = self._upload()
        response = self.client.get(self.url, headers=self.phone)
        self.assertEqual(200, response.status_code, response.text)
        body = response.json()
        self.assertEqual({"frame_id", "media_id", "captured_at", "width", "height"}, set(body))
        self.assertEqual(latest, body["frame_id"])
        self.assertEqual((640, 480), (body["width"], body["height"]))
        image = self.client.get(f"/api/v1/media/{body['media_id']}", headers=self.phone)
        self.assertEqual(b"\xff\xd8" + latest.encode(), image.content)

    def test_wrong_camera_unknown_agent_and_agent_token_are_rejected(self) -> None:
        self._activate()
        self._upload()
        other_camera = self.client.get(f"/api/v1/agents/{self.agent_id}/cameras/other/current-frame", headers=self.phone)
        self.assertEqual(404, other_camera.status_code)
        self.assertEqual("agent_not_found", other_camera.json()["code"])
        unknown = self.client.get(
            "/api/v1/agents/00000000-0000-0000-0000-00000000ffff/cameras/camera-1/current-frame", headers=self.phone,
        )
        self.assertEqual("agent_not_found", unknown.json()["code"])
        as_agent = self.client.get(self.url, headers=self.agent_headers)
        self.assertIn(as_agent.status_code, (401, 403))


if __name__ == "__main__":
    unittest.main()
