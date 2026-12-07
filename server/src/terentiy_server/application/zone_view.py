"""Track the camera view without changing the saved reference frame or contour."""
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timedelta
import logging
from typing import Any
from uuid import uuid4

from terentiy_server.application.common import utc_iso
from terentiy_server.application.monitoring_records import MonitoringEventRecord
from terentiy_server.application.repositories import FrameRecord, ZoneRecord
from terentiy_server.application.service_interfaces import MediaService
from terentiy_server.application.unit_of_work import ServerUnitOfWork
from terentiy_server.config.settings import MonitoringConfig
from terentiy_server.domain.zones import InvalidZone, parse_polygon


READY = "ready"
WAITING = "waiting"
UNAVAILABLE = "unavailable"
REDRAW = "redraw"


@dataclass(frozen=True)
class ViewFeatures:
    gray: Any
    mask: Any
    points: Any
    descriptors: Any


def zone_view_record(view: dict[str, Any], zone: ZoneRecord) -> dict[str, Any]:
    record = view.get("zones", {}).get(zone.id, {})
    return record if record.get("version") == zone.version else {}


def zone_view_status(view: dict[str, Any], zone: ZoneRecord) -> str:
    return zone_view_record(view, zone).get("status", READY)


def _notify(uow: ServerUnitOfWork, zones: list[ZoneRecord], kind: str, now: datetime) -> None:
    if not zones:
        return
    first = zones[0]
    agent = uow.agents.agent(first.agent_id)
    payload = {"zone_ids": [zone.id for zone in zones]}
    if len(zones) == 1:
        payload["zone_name"] = first.name
    uow.monitoring.save_event(MonitoringEventRecord(
        str(uuid4()), agent.household_id, first.agent_id, first.camera_id, kind, now, payload,
    ))


def warn_about_unavailable_views(
    view: dict[str, Any], zones: list[ZoneRecord], uow: ServerUnitOfWork, now: datetime, config: MonitoringConfig,
) -> None:
    affected = []
    timeout = timedelta(seconds=config.zone_view_unavailable_timeout_seconds)
    for zone in zones:
        record = zone_view_record(view, zone)
        since = record.get("unavailable_since")
        if not since or record.get("status") == REDRAW or now - datetime.fromisoformat(since) < timeout:
            continue
        record["status"] = UNAVAILABLE
        if zone.enabled and not record.get("warning_sent"):
            affected.append(zone)
            record["warning_sent"] = True
    _notify(uow, affected, "camera_view_unavailable", now)


class ZoneViewTracker:
    def __init__(self, storage: MediaService, config: MonitoringConfig) -> None:
        self.storage = storage
        self.config = config
        self.references: OrderedDict[str, ViewFeatures] = OrderedDict()

    def project(
        self, frame: FrameRecord, analysis: dict[str, Any], zones: list[ZoneRecord],
        state: dict[str, Any], uow: ServerUnitOfWork, now: datetime,
    ) -> dict[str, list[list[float]]]:
        old = state.get("zone_view", {})
        records: dict[str, Any] = {}
        projections = {}
        changed = []
        current = None
        transforms = {}
        for zone in zones:
            previous = zone_view_record(old, zone)
            if previous.get("status") == REDRAW:
                records[zone.id] = previous
                continue
            outside = False
            if zone.reference_frame_id == frame.id:
                polygon = zone.polygon
            else:
                if zone.reference_media_id not in transforms:
                    if not transforms:
                        current = self._features(frame.media_id, uow, analysis=analysis)
                    reference = self._reference(zone.reference_media_id, uow)
                    transforms[zone.reference_media_id] = self._transform(reference, current)
                polygon, outside = self._polygon(zone.polygon, transforms[zone.reference_media_id])
            if zone.state == "bound":
                record = self._update_status(previous, polygon, outside, now)
                if record["status"] == REDRAW and zone.enabled and not previous.get("warning_sent"):
                    changed.append(zone)
                if record["status"] != READY:
                    polygon = None
            else:
                record = {"status": READY}
            if polygon is not None:
                projections[zone.id] = polygon
            records[zone.id] = {**record, "version": zone.version, "polygon": polygon}

        view = {"frame_id": frame.id, "zones": records}
        state["zone_view"] = view
        _notify(uow, changed, "camera_shifted", now)
        warn_about_unavailable_views(view, zones, uow, now, self.config)
        return projections

    def _update_status(
        self, previous: dict[str, Any], polygon: list[list[float]] | None, outside: bool, now: datetime,
    ) -> dict[str, Any]:
        status = previous.get("status", READY)
        required = self.config.zone_view_confirmation_frames
        recovered = previous.get("recovery_frames", 0) + 1 if polygon is not None else 0
        if polygon is not None and (status == READY or recovered >= required):
            return {"status": READY}

        outside_frames = previous.get("outside_frames", 0) + 1 if outside else 0
        if outside_frames >= required:
            return {"status": REDRAW}

        return {
            "status": UNAVAILABLE if status == UNAVAILABLE else WAITING,
            "unavailable_since": previous.get("unavailable_since", utc_iso(now)),
            "outside_frames": outside_frames,
            "recovery_frames": recovered,
            "warning_sent": previous.get("warning_sent", False),
        }

    def _reference(self, media_id: str, uow: ServerUnitOfWork) -> ViewFeatures | None:
        if media_id not in self.references:
            features = self._features(media_id, uow)
            if features is None:
                return None
            self.references[media_id] = features
            if len(self.references) > 64:
                self.references.popitem(last=False)
        self.references.move_to_end(media_id)
        return self.references[media_id]

    def _features(
        self, media_id: str, uow: ServerUnitOfWork, *, analysis: dict[str, Any] | None = None,
    ) -> ViewFeatures | None:
        import cv2
        import numpy as np

        media = uow.frames.media(media_id)
        if media is None:
            return None
        try:
            content = self.storage.read(media.storage_key)
            if not content:
                return None
            gray = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        except (OSError, cv2.error):
            logging.getLogger(__name__).warning("Unable to read zone view media | media_id=%s", media_id)
            return None
        if gray is None:
            return None
        source_height, source_width = gray.shape
        scale = min(1.0, 640 / max(gray.shape))
        width, height = round(source_width * scale), round(source_height * scale)
        if min(width, height) < 64:
            return None
        if scale < 1:
            gray = cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)

        mask = np.full(gray.shape, 255, dtype=np.uint8)
        # Exclude camera timestamps along the edges and detected foreground people.
        mask[:height // 10] = mask[-(height // 16):] = 0
        for person in ((analysis or {}).get("people") or []):
            box = person.get("bbox_xyxy") if isinstance(person, dict) else None
            if not isinstance(box, (list, tuple)) or len(box) != 4 or not np.isfinite(box).all():
                continue
            x1, y1, x2, y2 = (round(value * scale) for value in box)
            mask[max(0, y1 - 8):max(0, y2 + 8), max(0, x1 - 8):max(0, x2 + 8)] = 0

        points, descriptors = cv2.ORB_create(nfeatures=1200).detectAndCompute(gray, mask)
        return ViewFeatures(gray, mask, np.array([point.pt for point in points], dtype=np.float32), descriptors)

    def _transform(self, reference: ViewFeatures | None, current: ViewFeatures | None) -> Any:
        if reference is None or current is None:
            return None
        import numpy as np

        source_height, source_width = reference.gray.shape
        target_height, target_width = current.gray.shape
        if abs(source_width / source_height - target_width / target_height) > 0.02:
            return None
        size = np.array([source_width, source_height])
        matched = self._descriptor_pairs(reference, current)
        fitted = None
        if matched is not None:
            source, target = matched
            fitted = self._fit(source, target * size / [target_width, target_height], size, min_inliers=20)
        if fitted is None:
            source, target = self._edge_pairs(reference, current)
            fitted = self._fit(source, target, size, min_inliers=8)
        if fitted is None:
            return None
        matrix, support = fitted

        def apply(points):
            pixels = np.asarray(points) * size
            return (pixels @ matrix[:, :2].T + matrix[:, 2]) / size

        return apply, support

    @staticmethod
    def _descriptor_pairs(reference: ViewFeatures, current: ViewFeatures) -> tuple[Any, Any] | None:
        import cv2

        left, right = reference.descriptors, current.descriptors
        if left is None or right is None or min(len(left), len(right)) < 20:
            return None
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

        def matches(source, target) -> dict[int, int]:
            return {
                pair[0].queryIdx: pair[0].trainIdx for pair in matcher.knnMatch(source, target, k=2)
                if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance
            }

        forward = matches(left, right)
        reverse = matches(right, left)
        pairs = [(source, target) for source, target in forward.items() if reverse.get(target) == source]
        if len(pairs) < 20:
            return None
        source, target = zip(*pairs)
        return reference.points[list(source)], current.points[list(target)]

    def _edge_pairs(self, reference: ViewFeatures, current: ViewFeatures) -> tuple[list, list]:
        """Match nearby edges when lighting changes enough to invalidate feature descriptors."""
        import cv2
        import numpy as np

        def edges(image):
            x = cv2.Sobel(image, cv2.CV_32F, 1, 0)
            y = cv2.Sobel(image, cv2.CV_32F, 0, 1)
            return cv2.magnitude(x, y)

        height, width = reference.gray.shape
        radius = 14
        search_x = max(1, round(width * self.config.zone_view_search_radius_percent / 100))
        search_y = max(1, round(height * self.config.zone_view_search_radius_percent / 100))
        corners = cv2.goodFeaturesToTrack(reference.gray, 100, 0.008, 20, mask=reference.mask, blockSize=9)
        if corners is None:
            return [], []
        before = edges(reference.gray)
        after = edges(cv2.resize(current.gray, (width, height)))
        visible = cv2.resize(current.mask, (width, height), interpolation=cv2.INTER_NEAREST)
        source, target = [], []
        for x, y in corners.reshape(-1, 2).round().astype(int):
            if min(x, y, width - x - 1, height - y - 1) < radius:
                continue
            patch = before[y - radius:y + radius + 1, x - radius:x + radius + 1]
            left, top = max(0, x - radius - search_x), max(0, y - radius - search_y)
            right, bottom = min(width, x + radius + search_x + 1), min(height, y + radius + search_y + 1)
            scores = cv2.matchTemplate(after[top:bottom, left:right], patch, cv2.TM_CCOEFF_NORMED)
            _, best, _, (u, v) = cv2.minMaxLoc(scores)
            matched_x, matched_y = left + u + radius, top + v + radius
            if best < 0.58 or not visible[matched_y, matched_x]:
                continue
            scores[max(0, v - 3):v + 4, max(0, u - 3):u + 4] = -1
            if best - float(np.max(scores)) >= 0.055:
                source.append((x, y))
                target.append((matched_x, matched_y))
        return source, target

    @staticmethod
    def _fit(source, target, size, *, min_inliers: int) -> Any:
        import cv2
        import numpy as np

        if len(source) < min_inliers:
            return None
        src, dst = np.float32(source), np.float32(target)
        matrix, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.5)
        if matrix is None or inliers is None or not np.isfinite(matrix).all():
            return None
        support = src[inliers.ravel() != 0] / size
        if len(support) < max(min_inliers, len(src) * 0.6) or np.any(np.ptp(support, axis=0) < 0.25):
            return None
        return matrix, support

    @staticmethod
    def _polygon(polygon: list[list[float]], transform: Any) -> tuple[list[list[float]] | None, bool]:
        if transform is None:
            return None, False
        import numpy as np

        apply, support = transform
        points = np.asarray(polygon)
        moved = apply(points)
        if not np.isfinite(moved).all():
            return None, False
        vertex_shift = np.linalg.norm(moved - points, axis=1).max()
        distances = np.linalg.norm(points[:, None] - support, axis=2).min(axis=1)
        # A near-stationary camera can keep a contour that reaches a quiet image edge,
        # provided the rest of that contour is supported by nearby features.
        radius = 0.27 if vertex_shift < 0.015 and np.median(distances) < 0.18 else 0.22
        if distances.max() > radius:
            return None, False
        if np.any((moved < 0) | (moved > 1)):
            return None, True
        if vertex_shift < 0.002:
            return polygon, False
        try:
            return parse_polygon(moved.tolist(), minimum_area=1e-9), False
        except InvalidZone:
            return None, False
