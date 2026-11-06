"""Translate ML output into a complete camera observation."""
from typing import Any

from terentiy_server.application.common import as_utc
from terentiy_server.application.repositories import FrameRecord
from terentiy_server.domain.monitoring import Observation
from terentiy_server.domain.zones import support_points


class ObservationFactory:
    def from_frame(self, frame: FrameRecord, analysis: dict[str, Any]) -> Observation:
        people, poses = analysis.get("people"), analysis.get("poses", [])
        if not isinstance(people, list) or not isinstance(poses, list):
            return Observation(as_utc(frame.captured_at), frame.width, frame.height, False, [], False)
        points = []
        complete = True
        for person in people:
            matched = [pose for pose in poses if self._same_person(person, pose)]
            _, candidates = support_points({"people": [person], "poses": matched}, frame.width, frame.height)
            complete = complete and bool(candidates)
            points.extend(point for point, _ in candidates)
        if not people and poses:
            _, candidates = support_points(analysis, frame.width, frame.height)
            points = [point for point, _ in candidates]
            complete = len(points) == len(poses)
        return Observation(as_utc(frame.captured_at), frame.width, frame.height, bool(people or poses), points, complete)

    @staticmethod
    def _same_person(person: Any, pose: Any) -> bool:
        if not isinstance(person, dict) or not isinstance(pose, dict):
            return False
        if person.get("track_id") is not None and person.get("track_id") == pose.get("track_id"):
            return True
        return person.get("bbox_xyxy") is not None and person.get("bbox_xyxy") == pose.get("bbox_xyxy")
