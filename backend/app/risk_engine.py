from typing import List, Dict, Tuple, Optional
import math
from app.tracker import TrackState, compute_iou
from app.schemas import PairInteraction, RiskEvent, RiskLevel
from app.config import AppSettings


def _edge_distance_px(box_a: List[float], box_b: List[float]) -> float:
    """Minimum Euclidean gap between two axis-aligned bounding boxes (0 if overlapping)."""
    dx = max(0.0, max(box_a[0], box_b[0]) - min(box_a[2], box_b[2]))
    dy = max(0.0, max(box_a[1], box_b[1]) - min(box_a[3], box_b[3]))
    return math.hypot(dx, dy)


def _approx_distance_meters(edge_px: float, box_a: List[float], box_b: List[float], cls_a: str, cls_b: str) -> float:
    """
    Image-plane heuristic distance estimate in meters based on bounding-box apparent height.
    Assumes typical vehicle/pedestrian height (~1.65m). Without camera calibration this is approximate.
    """
    h_a = max(12.0, box_a[3] - box_a[1])
    h_b = max(12.0, box_b[3] - box_b[1])
    ref_h = 0.5 * (h_a + h_b)
    nominal_height_m = 1.65
    if "bus" in (cls_a, cls_b) or "truck" in (cls_a, cls_b):
        nominal_height_m = 2.4
    px_per_meter = ref_h / nominal_height_m
    return round(edge_px / max(6.0, px_per_meter), 2)


def analyze_frame_interactions(
    tracks: List[TrackState],
    settings: AppSettings,
) -> Tuple[List[PairInteraction], Dict[int, RiskLevel], RiskLevel]:
    """
    Computes pairwise distances, closing rates, Time-to-Collision (TTC),
    and per-object / frame-level risk levels.
    """
    interactions: List[PairInteraction] = []
    track_risks: Dict[int, RiskLevel] = {tr.track_id: "NORMAL" for tr in tracks}
    frame_risk: RiskLevel = "NORMAL"

    rank = {"NORMAL": 0, "WARNING": 1, "HIGH RISK": 2}

    n = len(tracks)
    for i in range(n):
        for j in range(i + 1, n):
            a = tracks[i]
            b = tracks[j]
            edge_px = _edge_distance_px(a.bbox, b.bbox)
            iou = compute_iou(a.bbox, b.bbox)

            acx, acy = a.center
            bcx, bcy = b.center
            rx, ry = bcx - acx, bcy - acy
            center_dist = math.hypot(rx, ry)

            # Relative velocity of B wrt A
            rvx = b.vx - a.vx
            rvy = b.vy - a.vy

            if center_dist > 1e-3:
                closing_speed = -(rx * rvx + ry * rvy) / center_dist
            else:
                closing_speed = 0.0

            approx_m = _approx_distance_meters(edge_px, a.bbox, b.bbox, a.class_name, b.class_name)

            # Estimate TTC when feasible: objects must be meaningfully closing in
            ttc: Optional[float] = None
            if iou > 0.05 and closing_speed > 8.0:
                ttc = 0.0
            elif closing_speed > 18.0 and edge_px > 0.0:
                # Check closest point of approach along linear trajectories
                rel_speed_sq = rvx * rvx + rvy * rvy
                t_cpa = -(rx * rvx + ry * rvy) / max(1e-3, rel_speed_sq)
                if t_cpa > 0.0:
                    cpa_dist = math.hypot(rx + rvx * t_cpa, ry + rvy * t_cpa)
                    avg_radius = 0.25 * (
                        (a.bbox[2] - a.bbox[0]) + (a.bbox[3] - a.bbox[1]) +
                        (b.bbox[2] - b.bbox[0]) + (b.bbox[3] - b.bbox[1])
                    )
                    if cpa_dist <= avg_radius * 1.45:
                        raw_ttc = edge_px / closing_speed
                        if raw_ttc <= 12.0:
                            ttc = round(raw_ttc, 2)

            # Determine pair risk level
            pair_risk: RiskLevel = "NORMAL"
            if iou >= 0.14 or (ttc is not None and ttc <= settings.ttc_high_risk_seconds) or (
                approx_m <= 1.2 and closing_speed > 25.0
            ):
                pair_risk = "HIGH RISK"
            elif (
                (ttc is not None and ttc <= settings.ttc_warning_seconds)
                or approx_m <= 2.6
                or iou >= 0.04
            ):
                pair_risk = "WARNING"

            # Only store non-trivial / close interactions to keep payload focused
            if pair_risk != "NORMAL" or approx_m <= 8.0 or (ttc is not None and ttc <= 6.0):
                interactions.append(
                    PairInteraction(
                        track_a=a.track_id,
                        class_a=a.class_name,
                        track_b=b.track_id,
                        class_b=b.class_name,
                        approx_distance_m=approx_m,
                        edge_distance_px=round(edge_px, 1),
                        closing_speed_px_s=round(closing_speed, 1),
                        ttc_seconds=ttc,
                        iou=round(iou, 3),
                        risk_level=pair_risk,
                    )
                )

            if rank[pair_risk] > rank[track_risks[a.track_id]]:
                track_risks[a.track_id] = pair_risk
            if rank[pair_risk] > rank[track_risks[b.track_id]]:
                track_risks[b.track_id] = pair_risk
            if rank[pair_risk] > rank[frame_risk]:
                frame_risk = pair_risk

    interactions.sort(key=lambda p: (0 if p.risk_level == "HIGH RISK" else 1 if p.risk_level == "WARNING" else 2, p.approx_distance_m))
    return interactions, track_risks, frame_risk


class NearMissEventAggregator:
    """
    Aggregates frame-by-frame pair interactions into coherent temporal episodes:
    - NEAR_MISS: High-risk / warning convergence followed by separation without sustained crash overlap.
    - POTENTIAL_COLLISION: Sustained overlap (IoU >= 0.14 for >=2 frames) or sharp deceleration during overlap.
    - CONFIRMED_COLLISION: Only emitted when strong multi-frame visual overlap (>=0.28 IoU for >=3 frames)
      coincides with significant deceleration (>50% speed drop).
    """

    def __init__(self):
        self.pair_history: Dict[Tuple[int, int], List[dict]] = {}

    def record_frame(
        self,
        timestamp_sec: float,
        tracks: List[TrackState],
        interactions: List[PairInteraction],
    ) -> None:
        track_map = {t.track_id: t for t in tracks}
        for inter in interactions:
            if inter.risk_level == "NORMAL":
                continue
            key = (min(inter.track_a, inter.track_b), max(inter.track_a, inter.track_b))
            ta = track_map.get(inter.track_a)
            tb = track_map.get(inter.track_b)
            decel_ratio = 0.0
            if ta and ta.prev_speed_px_s > 25.0:
                decel_ratio = max(decel_ratio, (ta.prev_speed_px_s - ta.speed_px_s) / ta.prev_speed_px_s)
            if tb and tb.prev_speed_px_s > 25.0:
                decel_ratio = max(decel_ratio, (tb.prev_speed_px_s - tb.speed_px_s) / tb.prev_speed_px_s)

            self.pair_history.setdefault(key, []).append(
                {
                    "t": timestamp_sec,
                    "class_a": inter.class_a,
                    "class_b": inter.class_b,
                    "dist_m": inter.approx_distance_m,
                    "ttc": inter.ttc_seconds,
                    "iou": inter.iou,
                    "closing": inter.closing_speed_px_s,
                    "risk": inter.risk_level,
                    "decel_ratio": decel_ratio,
                }
            )

    def finalize_events(
        self,
        frame_timeline: List[dict],
        analysis_id: str,
    ) -> List[RiskEvent]:
        events: List[RiskEvent] = []
        idx = 1

        for (tid_a, tid_b), records in self.pair_history.items():
            # Split into contiguous episodes (gap <= 1.2s)
            episodes: List[List[dict]] = []
            current: List[dict] = []
            for r in records:
                if not current or (r["t"] - current[-1]["t"]) <= 1.2:
                    current.append(r)
                else:
                    episodes.append(current)
                    current = [r]
            if current:
                episodes.append(current)

            for ep in episodes:
                has_high = any(r["risk"] == "HIGH RISK" for r in ep)
                max_iou = max(r["iou"] for r in ep)
                high_iou_frames = sum(1 for r in ep if r["iou"] >= 0.14)
                strong_iou_frames = sum(1 for r in ep if r["iou"] >= 0.28)
                max_decel = max(r["decel_ratio"] for r in ep)
                ttcs = [r["ttc"] for r in ep if r["ttc"] is not None]
                min_ttc = min(ttcs) if ttcs else None
                min_dist = min(r["dist_m"] for r in ep)
                peak_rec = min(ep, key=lambda r: (0 if r["risk"] == "HIGH RISK" else 1, r["dist_m"]))

                # Check if objects separated after peak (last distance > min_dist * 1.25 or negative closing)
                separated_after = (ep[-1]["dist_m"] > min_dist * 1.25) or (ep[-1]["closing"] < -10.0)

                if strong_iou_frames >= 3 and max_decel >= 0.50:
                    ev_type = "CONFIRMED_COLLISION"
                    severity: RiskLevel = "HIGH RISK"
                    note = "Strong visual collision cues observed (sustained box overlap + abrupt deceleration)."
                elif high_iou_frames >= 2 or (max_iou >= 0.16 and not separated_after):
                    ev_type = "POTENTIAL_COLLISION"
                    severity = "HIGH RISK"
                    note = "Visual overlap persisted without clear separation; potential collision (unconfirmed without ground truth)."
                elif has_high or (min_ttc is not None and min_ttc <= 2.2) or (len(ep) >= 2 and separated_after):
                    ev_type = "NEAR_MISS"
                    severity = "HIGH RISK" if has_high else "WARNING"
                    note = "Rapid convergence / critical TTC followed by separation or evasion."
                else:
                    ev_type = "PROXIMITY_WARNING"
                    severity = "WARNING"
                    note = "Close vehicle/pedestrian spacing within warning threshold."

                # Cross-check if CNN-LSTM or CNN flagged this window
                cnn_flagged = any(
                    ep[0]["t"] - 0.3 <= ft["t"] <= ep[-1]["t"] + 0.3 and ft.get("model_a_risk") in ("WARNING", "HIGH RISK")
                    for ft in frame_timeline
                )
                lstm_flagged = any(
                    ep[0]["t"] - 0.3 <= ft["t"] <= ep[-1]["t"] + 0.3 and ft.get("model_b_risk") in ("WARNING", "HIGH RISK")
                    for ft in frame_timeline
                )
                if cnn_flagged and lstm_flagged:
                    detected_by = "consensus"
                elif lstm_flagged:
                    detected_by = "model_b_cnn_lstm"
                elif cnn_flagged:
                    detected_by = "model_a_cnn"
                else:
                    detected_by = "kinematic"

                events.append(
                    RiskEvent(
                        event_id=f"{analysis_id}-ev-{idx}",
                        event_type=ev_type,
                        severity=severity,
                        detected_by=detected_by,
                        start_sec=round(ep[0]["t"], 2),
                        end_sec=round(ep[-1]["t"], 2),
                        peak_timestamp_sec=round(peak_rec["t"], 2),
                        involved_tracks=[tid_a, tid_b],
                        involved_classes=[ep[0]["class_a"], ep[0]["class_b"]],
                        min_ttc_seconds=round(min_ttc, 2) if min_ttc is not None else None,
                        min_approx_distance_m=round(min_dist, 2),
                        max_iou=round(max_iou, 3),
                        confidence_note=note,
                        evidence_summary=(
                            f"{ep[0]['class_a'].title()} #{tid_a} & {ep[0]['class_b'].title()} #{tid_b}: "
                            f"min approx gap {min_dist:.2f}m, max IoU {max_iou:.2f}"
                            + (f", min TTC {min_ttc:.2f}s" if min_ttc is not None else "")
                        ),
                    )
                )
                idx += 1

        events.sort(key=lambda e: e.start_sec)
        return events
