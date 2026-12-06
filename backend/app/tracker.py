from dataclasses import dataclass, field
from typing import List, Tuple, Dict
import math
import numpy as np
from scipy.optimize import linear_sum_assignment


def compute_iou(box_a: List[float], box_b: List[float]) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0
    area_a = max(1e-6, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1e-6, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return float(inter_area / (area_a + area_b - inter_area))


@dataclass
class TrackState:
    track_id: int
    class_name: str
    bbox: List[float]
    confidence: float
    last_timestamp: float
    vx: float = 0.0
    vy: float = 0.0
    speed_px_s: float = 0.0
    prev_speed_px_s: float = 0.0
    missed_frames: int = 0
    hits: int = 1
    history: List[Tuple[float, float, float]] = field(default_factory=list)  # (t, cx, cy)

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.bbox[0] + self.bbox[2]) * 0.5, (self.bbox[1] + self.bbox[3]) * 0.5)

    @property
    def size(self) -> Tuple[float, float]:
        return (max(1.0, self.bbox[2] - self.bbox[0]), max(1.0, self.bbox[3] - self.bbox[1]))


class MultiObjectTracker:
    """
    Deterministic Hungarian IoU + normalized centroid distance tracker
    with exponentially smoothed velocity estimation in pixels/second.
    """

    def __init__(self, max_missed: int = 5, iou_threshold: float = 0.20, max_norm_dist: float = 2.2):
        self.max_missed = max_missed
        self.iou_threshold = iou_threshold
        self.max_norm_dist = max_norm_dist
        self.next_id = 1
        self.tracks: Dict[int, TrackState] = {}

    def update(
        self,
        detections: List[Tuple[str, float, List[float]]],  # (class_name, conf, [x1,y1,x2,y2])
        timestamp_sec: float,
    ) -> List[TrackState]:
        active_ids = list(self.tracks.keys())

        if not active_ids:
            for cls_name, conf, bbox in detections:
                self._create_track(cls_name, conf, bbox, timestamp_sec)
            return list(self.tracks.values())

        if not detections:
            to_delete = []
            for tid in active_ids:
                self.tracks[tid].missed_frames += 1
                if self.tracks[tid].missed_frames > self.max_missed:
                    to_delete.append(tid)
            for tid in to_delete:
                del self.tracks[tid]
            return []

        n_tracks = len(active_ids)
        n_dets = len(detections)
        cost_matrix = np.full((n_tracks, n_dets), 1e6, dtype=np.float64)

        for i, tid in enumerate(active_ids):
            tr = self.tracks[tid]
            dt = max(1e-3, timestamp_sec - tr.last_timestamp)
            pred_cx = tr.center[0] + tr.vx * dt
            pred_cy = tr.center[1] + tr.vy * dt
            tw, th = tr.size
            diag = math.hypot(tw, th)
            pred_box = [
                pred_cx - tw * 0.5,
                pred_cy - th * 0.5,
                pred_cx + tw * 0.5,
                pred_cy + th * 0.5,
            ]

            for j, (cls_name, _, d_box) in enumerate(detections):
                iou = max(compute_iou(tr.bbox, d_box), compute_iou(pred_box, d_box))
                dcx = (d_box[0] + d_box[2]) * 0.5
                dcy = (d_box[1] + d_box[3]) * 0.5
                norm_dist = math.hypot(dcx - pred_cx, dcy - pred_cy) / max(24.0, diag)

                if iou >= self.iou_threshold or norm_dist <= self.max_norm_dist:
                    class_penalty = 0.0 if cls_name == tr.class_name else 0.35
                    cost_matrix[i, j] = (1.0 - iou) * 0.65 + norm_dist * 0.35 + class_penalty

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        matched_tracks = set()
        matched_dets = set()

        for r, c in zip(row_ind, col_ind):
            if cost_matrix[r, c] >= 1e5:
                continue
            tid = active_ids[r]
            cls_name, conf, d_box = detections[c]
            self._update_track(self.tracks[tid], cls_name, conf, d_box, timestamp_sec)
            matched_tracks.add(tid)
            matched_dets.add(c)

        # Increment missed for unmatched tracks
        to_delete = []
        for tid in active_ids:
            if tid not in matched_tracks:
                self.tracks[tid].missed_frames += 1
                if self.tracks[tid].missed_frames > self.max_missed:
                    to_delete.append(tid)
        for tid in to_delete:
            del self.tracks[tid]

        # Create new tracks for unmatched detections
        for j, (cls_name, conf, d_box) in enumerate(detections):
            if j not in matched_dets:
                self._create_track(cls_name, conf, d_box, timestamp_sec)

        return [tr for tr in self.tracks.values() if tr.missed_frames == 0]

    def _create_track(self, cls_name: str, conf: float, bbox: List[float], timestamp_sec: float) -> TrackState:
        tid = self.next_id
        self.next_id += 1
        cx = (bbox[0] + bbox[2]) * 0.5
        cy = (bbox[1] + bbox[3]) * 0.5
        tr = TrackState(
            track_id=tid,
            class_name=cls_name,
            bbox=bbox,
            confidence=conf,
            last_timestamp=timestamp_sec,
            history=[(timestamp_sec, cx, cy)],
        )
        self.tracks[tid] = tr
        return tr

    def _update_track(
        self,
        tr: TrackState,
        cls_name: str,
        conf: float,
        bbox: List[float],
        timestamp_sec: float,
    ) -> None:
        old_cx, old_cy = tr.center
        new_cx = (bbox[0] + bbox[2]) * 0.5
        new_cy = (bbox[1] + bbox[3]) * 0.5
        dt = max(1e-3, timestamp_sec - tr.last_timestamp)

        inst_vx = (new_cx - old_cx) / dt
        inst_vy = (new_cy - old_cy) / dt
        alpha = 0.55
        tr.vx = alpha * inst_vx + (1.0 - alpha) * tr.vx
        tr.vy = alpha * inst_vy + (1.0 - alpha) * tr.vy
        tr.prev_speed_px_s = tr.speed_px_s
        tr.speed_px_s = math.hypot(tr.vx, tr.vy)

        tr.bbox = bbox
        tr.confidence = conf
        tr.class_name = cls_name
        tr.last_timestamp = timestamp_sec
        tr.missed_frames = 0
        tr.hits += 1
        tr.history.append((timestamp_sec, new_cx, new_cy))
        if len(tr.history) > 30:
            tr.history.pop(0)
