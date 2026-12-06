from typing import List, Dict, Optional
from app.schemas import FrameAnalysisPoint, GroundTruthEvent, GroundTruthEvaluation


def _intervals_overlap(a_start: float, a_end: float, b_start: float, b_end: float, tol: float = 0.75) -> bool:
    return max(a_start - tol, b_start) <= min(a_end + tol, b_end)


def _extract_predicted_windows(
    timeline: List[FrameAnalysisPoint],
    model_key: str,
) -> List[tuple[float, float]]:
    """Collapse consecutive WARNING / HIGH RISK frames for a model into event windows."""
    windows: List[tuple[float, float]] = []
    start: Optional[float] = None
    last: Optional[float] = None

    for pt in timeline:
        lvl = pt.model_a_risk_level if model_key == "a" else pt.model_b_risk_level
        is_alert = lvl in ("WARNING", "HIGH RISK")
        if is_alert:
            if start is None:
                start = pt.timestamp_sec
            last = pt.timestamp_sec
        else:
            if start is not None and last is not None:
                windows.append((start, last))
                start = None
                last = None
    if start is not None and last is not None:
        windows.append((start, last))
    return windows


def _compute_prf(pred_windows: List[tuple[float, float]], gt_events: List[GroundTruthEvent]) -> Dict[str, Optional[float]]:
    if not gt_events:
        return {"precision": None, "recall": None, "f1_score": None, "tp": 0, "fp": 0, "fn": 0}

    matched_gt = set()
    tp = 0
    fp = 0

    for p_start, p_end in pred_windows:
        hit_idx = None
        for idx, gt in enumerate(gt_events):
            if idx not in matched_gt and _intervals_overlap(p_start, p_end, gt.start_sec, gt.end_sec):
                hit_idx = idx
                break
        if hit_idx is not None:
            matched_gt.add(hit_idx)
            tp += 1
        else:
            fp += 1

    fn = len(gt_events) - len(matched_gt)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def evaluate_against_ground_truth(
    timeline: List[FrameAnalysisPoint],
    gt_events: Optional[List[GroundTruthEvent]],
    has_model_a: bool,
    has_model_b: bool,
) -> GroundTruthEvaluation:
    if not gt_events:
        return GroundTruthEvaluation(
            has_ground_truth=False,
            note="Ground-truth labels were not provided for this video. Precision, Recall, and F1 are omitted rather than fabricated.",
            ground_truth_count=0,
            model_a_metrics=None,
            model_b_metrics=None,
        )

    pred_a = _extract_predicted_windows(timeline, "a") if has_model_a else []
    pred_b = _extract_predicted_windows(timeline, "b") if has_model_b else []

    return GroundTruthEvaluation(
        has_ground_truth=True,
        note=f"Evaluated against {len(gt_events)} user-supplied ground-truth interval(s) (±0.75s tolerance).",
        ground_truth_count=len(gt_events),
        model_a_metrics=_compute_prf(pred_a, gt_events) if has_model_a else None,
        model_b_metrics=_compute_prf(pred_b, gt_events) if has_model_b else None,
    )
