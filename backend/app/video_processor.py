from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import shutil
import subprocess
import time
import uuid

import cv2
import numpy as np

from app.config import AppSettings, PROCESSED_DIR
from app.evaluation import evaluate_against_ground_truth
from app.models_pipeline import model_suite
from app.risk_engine import NearMissEventAggregator, analyze_frame_interactions
from app.schemas import (
    FrameAnalysisPoint,
    GroundTruthEvent,
    LatencyBreakdown,
    ModelPerformanceStats,
    RiskLevel,
    VideoAnalysisResult,
)
from app.tracker import MultiObjectTracker, TrackState


RISK_COLORS_BGR: Dict[RiskLevel, Tuple[int, int, int]] = {
    "NORMAL": (113, 204, 46),      # Green
    "WARNING": (36, 179, 245),     # Amber
    "HIGH RISK": (68, 68, 239),    # Red
}


def _find_ffmpeg_exe() -> Optional[str]:
    sys_ffmpeg = shutil.which("ffmpeg")
    if sys_ffmpeg:
        return sys_ffmpeg
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _transcode_to_h264(raw_path: Path, final_path: Path) -> Tuple[bool, Optional[str]]:
    ffmpeg_exe = _find_ffmpeg_exe()
    if not ffmpeg_exe:
        return False, "FFmpeg binary not found."
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(raw_path),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(final_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return False, proc.stderr[-500:] if proc.stderr else "FFmpeg transcoding failed."
    return True, None


def _annotate_frame(
    frame: np.ndarray,
    tracks: List[TrackState],
    track_risks: Dict[int, RiskLevel],
    interactions: list,
    frame_idx: int,
    timestamp_sec: float,
    kin_risk: RiskLevel,
    score_a: Optional[float],
    risk_a: Optional[RiskLevel],
    score_b: Optional[float],
    risk_b: Optional[RiskLevel],
) -> np.ndarray:
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    # Draw interaction warning lines between close / risky pairs
    track_map = {t.track_id: t for t in tracks}
    for inter in interactions:
        if inter.risk_level == "NORMAL":
            continue
        ta = track_map.get(inter.track_a)
        tb = track_map.get(inter.track_b)
        if not ta or not tb:
            continue
        pt1 = (int(ta.center[0]), int(ta.center[1]))
        pt2 = (int(tb.center[0]), int(tb.center[1]))
        color = RISK_COLORS_BGR[inter.risk_level]
        cv2.line(canvas, pt1, pt2, color, 2, cv2.LINE_AA)
        mid = ((pt1[0] + pt2[0]) // 2, (pt1[1] + pt2[1]) // 2)
        ttc_str = f"TTC {inter.ttc_seconds:.1f}s" if inter.ttc_seconds is not None else f"{inter.approx_distance_m:.1f}m"
        cv2.putText(
            canvas,
            ttc_str,
            (mid[0] - 28, max(20, mid[1] - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            2,
            cv2.LINE_AA,
        )

    # Draw bounding boxes and tracking IDs
    for tr in tracks:
        x1, y1, x2, y2 = [int(round(v)) for v in tr.bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        risk = track_risks.get(tr.track_id, "NORMAL")
        color = RISK_COLORS_BGR[risk]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        label = f"#{tr.track_id} {tr.class_name.upper()} {tr.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ly = max(th + 6, y1)
        cv2.rectangle(canvas, (x1, ly - th - 6), (x1 + tw + 8, ly), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 4, ly - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (10, 12, 16),
            1,
            cv2.LINE_AA,
        )

        # Velocity vector arrow
        if tr.speed_px_s > 12.0:
            cx, cy = int(tr.center[0]), int(tr.center[1])
            tip = (int(cx + tr.vx * 0.25), int(cy + tr.vy * 0.25))
            cv2.arrowedLine(canvas, (cx, cy), tip, (240, 200, 80), 2, tipLength=0.25)

    # Top telemetry HUD overlay
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, 38), (11, 15, 23), -1)
    cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0, canvas)

    hud_left = f"ROADGUARD AI | t={timestamp_sec:.2f}s | Frame {frame_idx} | Obj: {len(tracks)}"
    cv2.putText(canvas, hud_left, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (226, 232, 240), 1, cv2.LINE_AA)

    parts = [f"KIN:{kin_risk}"]
    if score_a is not None and risk_a is not None:
        parts.append(f"CNN:{score_a:.2f}({risk_a})")
    if score_b is not None and risk_b is not None:
        parts.append(f"LSTM:{score_b:.2f}({risk_b})")
    hud_right = " | ".join(parts)
    (rw, _), _ = cv2.getTextSize(hud_right, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
    right_color = RISK_COLORS_BGR[risk_b or risk_a or kin_risk]
    cv2.putText(canvas, hud_right, (max(12, w - rw - 12), 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, right_color, 1, cv2.LINE_AA)

    return canvas


def process_video_pipeline(
    input_path: Path,
    original_filename: str,
    original_video_url: str,
    settings: AppSettings,
    analysis_id: Optional[str] = None,
    ground_truth: Optional[List[GroundTruthEvent]] = None,
) -> VideoAnalysisResult:
    aid = analysis_id or uuid.uuid4().hex[:12]
    t_pipeline_start = time.perf_counter()

    # Ensure AI models are loaded before opening video
    model_suite.ensure_loaded()

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open uploaded video '{original_filename}'.")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if src_fps <= 0.1 or src_fps > 240.0:
        src_fps = 25.0
    total_src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Video stream has invalid dimensions (0x0).")

    # Cap width for fast encoding while keeping aspect ratio if very large (>1280px)
    scale = 1.0
    if width > 1280:
        scale = 1280.0 / width
    out_w = int(round(width * scale))
    out_h = int(round(height * scale))
    # H.264 requires even dimensions
    out_w = out_w if out_w % 2 == 0 else out_w - 1
    out_h = out_h if out_h % 2 == 0 else out_h - 1

    frame_stride = max(1, int(round(src_fps / min(settings.processing_fps, src_fps))))
    out_fps = max(1.0, src_fps / frame_stride)

    raw_out_path = PROCESSED_DIR / f"{aid}_raw.mp4"
    final_out_path = PROCESSED_DIR / f"{aid}_annotated.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_out_path), fourcc, out_fps, (out_w, out_h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("OpenCV VideoWriter failed to initialize output stream.")

    tracker = MultiObjectTracker()
    aggregator = NearMissEventAggregator()
    seq_buffer: deque = deque(maxlen=8)

    run_model_a = settings.selected_model in ("both", "cnn")
    run_model_b = settings.selected_model in ("both", "cnn_lstm")

    yolo_times: List[float] = []
    track_risk_times: List[float] = []
    cnn_times: List[float] = []
    lstm_times: List[float] = []

    unique_track_classes: Dict[int, str] = {}
    timeline: List[FrameAnalysisPoint] = []
    raw_timeline_for_events: List[dict] = []

    frame_idx = 0
    analyzed_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_stride != 0:
                frame_idx += 1
                continue

            if scale != 1.0:
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

            timestamp_sec = frame_idx / src_fps

            # 1. Pretrained YOLO object detection
            detections, yolo_ms = model_suite.detect_objects(frame, settings.confidence_threshold)
            yolo_times.append(yolo_ms)

            # 2. Multi-object tracking + pairwise distance / TTC / near-miss risk
            t_tr0 = time.perf_counter()
            active_tracks = tracker.update(detections, timestamp_sec)
            for tr in active_tracks:
                unique_track_classes[tr.track_id] = tr.class_name
            interactions, track_risks, kin_risk = analyze_frame_interactions(active_tracks, settings)
            aggregator.record_frame(timestamp_sec, active_tracks, interactions)
            tr_ms = (time.perf_counter() - t_tr0) * 1000.0
            track_risk_times.append(tr_ms)

            # 3. Shared PyTorch CNN spatial feature extraction (needed for Model A and/or Model B)
            frame_emb, emb_ms = model_suite.extract_cnn_embedding(frame)
            kin_vec = model_suite.build_kinematic_vector(active_tracks, interactions)
            seq_buffer.append((frame_emb, kin_vec))

            score_a: Optional[float] = None
            risk_a: Optional[RiskLevel] = None
            if run_model_a:
                score_a, risk_a, head_a_ms = model_suite.run_model_a_frame_cnn(
                    frame_emb, active_tracks, interactions, settings
                )
                cnn_times.append(emb_ms + head_a_ms)

            score_b: Optional[float] = None
            risk_b: Optional[RiskLevel] = None
            if run_model_b:
                score_b, risk_b, head_b_ms = model_suite.run_model_b_temporal_lstm(
                    seq_buffer, active_tracks, interactions, settings
                )
                lstm_times.append((0.0 if run_model_a else emb_ms) + head_b_ms)

            annotated = _annotate_frame(
                frame=frame,
                tracks=active_tracks,
                track_risks=track_risks,
                interactions=interactions,
                frame_idx=frame_idx,
                timestamp_sec=timestamp_sec,
                kin_risk=kin_risk,
                score_a=score_a,
                risk_a=risk_a,
                score_b=score_b,
                risk_b=risk_b,
            )
            writer.write(annotated)

            veh_count = sum(1 for t in active_tracks if t.class_name != "pedestrian")
            ped_count = sum(1 for t in active_tracks if t.class_name == "pedestrian")
            min_dist = min((p.approx_distance_m for p in interactions), default=None)
            ttcs = [p.ttc_seconds for p in interactions if p.ttc_seconds is not None]
            min_ttc = min(ttcs) if ttcs else None
            max_closing = max((p.closing_speed_px_s for p in interactions), default=0.0)

            timeline.append(
                FrameAnalysisPoint(
                    frame_index=frame_idx,
                    timestamp_sec=round(timestamp_sec, 2),
                    vehicle_count=veh_count,
                    pedestrian_count=ped_count,
                    min_approx_distance_m=round(min_dist, 2) if min_dist is not None else None,
                    min_ttc_seconds=round(min_ttc, 2) if min_ttc is not None else None,
                    max_closing_speed_px_s=round(max_closing, 1),
                    kinematic_risk_level=kin_risk,
                    model_a_cnn_score=score_a,
                    model_a_risk_level=risk_a,
                    model_b_lstm_score=score_b,
                    model_b_risk_level=risk_b,
                    interactions=interactions[:5],
                )
            )
            raw_timeline_for_events.append(
                {"t": timestamp_sec, "model_a_risk": risk_a, "model_b_risk": risk_b}
            )
            analyzed_count += 1
            frame_idx += 1
    finally:
        cap.release()
        writer.release()

    if analyzed_count == 0:
        if raw_out_path.exists():
            raw_out_path.unlink(missing_ok=True)
        raise RuntimeError("No frames could be decoded from the uploaded video.")

    # 4. FFmpeg H.264 transcoding for browser playback & download
    t_enc0 = time.perf_counter()
    ok, ff_err = _transcode_to_h264(raw_out_path, final_out_path)
    if ok and final_out_path.exists():
        raw_out_path.unlink(missing_ok=True)
    else:
        # Fallback to OpenCV mp4v if FFmpeg is unavailable, though H.264 is strongly preferred
        shutil.move(str(raw_out_path), str(final_out_path))
    encoding_ms = (time.perf_counter() - t_enc0) * 1000.0

    events = aggregator.finalize_events(raw_timeline_for_events, aid)

    class_counts: Dict[str, int] = {
        "car": 0,
        "bus": 0,
        "truck": 0,
        "motorcycle": 0,
        "pedestrian": 0,
    }
    for cls_name in unique_track_classes.values():
        class_counts[cls_name] = class_counts.get(cls_name, 0) + 1

    near_misses = sum(1 for e in events if e.event_type == "NEAR_MISS")
    pot_collisions = sum(1 for e in events if e.event_type == "POTENTIAL_COLLISION")
    conf_collisions = sum(1 for e in events if e.event_type == "CONFIRMED_COLLISION")

    overall_risk: RiskLevel = "NORMAL"
    if any(e.severity == "HIGH RISK" for e in events) or any(
        pt.kinematic_risk_level == "HIGH RISK" or pt.model_b_risk_level == "HIGH RISK"
        for pt in timeline
    ):
        overall_risk = "HIGH RISK"
    elif any(e.severity == "WARNING" for e in events) or any(
        pt.kinematic_risk_level == "WARNING" or pt.model_b_risk_level == "WARNING"
        for pt in timeline
    ):
        overall_risk = "WARNING"

    model_a_stats = None
    if run_model_a and cnn_times:
        model_a_stats = ModelPerformanceStats(
            model_name="Model A — Frame-Based CNN",
            architecture="MobileNetV3-Small (ImageNet) + Spatial Risk Head",
            is_experimental_prototype=True,
            prototype_notice=(
                "Experimental Prototype: Uses pretrained ImageNet CNN spatial features + geometric proximity cues; "
                "risk head is not trained on labeled crash datasets."
            ),
            avg_inference_ms=round(float(np.mean(cnn_times)), 2),
            p95_inference_ms=round(float(np.percentile(cnn_times, 95)), 2),
            total_inference_ms=round(float(np.sum(cnn_times)), 1),
            warning_frames=sum(1 for pt in timeline if pt.model_a_risk_level == "WARNING"),
            high_risk_frames=sum(1 for pt in timeline if pt.model_a_risk_level == "HIGH RISK"),
            normal_frames=sum(1 for pt in timeline if pt.model_a_risk_level == "NORMAL"),
            detected_events=sum(1 for e in events if e.detected_by in ("model_a_cnn", "consensus")),
            near_miss_events=sum(
                1 for e in events if e.event_type == "NEAR_MISS" and e.detected_by in ("model_a_cnn", "consensus")
            ),
            potential_collision_events=sum(
                1
                for e in events
                if e.event_type in ("POTENTIAL_COLLISION", "CONFIRMED_COLLISION")
                and e.detected_by in ("model_a_cnn", "consensus")
            ),
        )

    model_b_stats = None
    if run_model_b and lstm_times:
        model_b_stats = ModelPerformanceStats(
            model_name="Model B — Temporal CNN-LSTM",
            architecture="MobileNetV3-Small + 8-Frame Sequence PyTorch LSTM + Trajectory Dynamics",
            is_experimental_prototype=True,
            prototype_notice=(
                "Experimental Prototype: Combines pretrained CNN frame sequence embeddings + kinematic trajectory vectors "
                "in an unfinetuned PyTorch LSTM temporal head. No crash classifier weights are fabricated."
            ),
            avg_inference_ms=round(float(np.mean(lstm_times)), 2),
            p95_inference_ms=round(float(np.percentile(lstm_times, 95)), 2),
            total_inference_ms=round(float(np.sum(lstm_times)), 1),
            warning_frames=sum(1 for pt in timeline if pt.model_b_risk_level == "WARNING"),
            high_risk_frames=sum(1 for pt in timeline if pt.model_b_risk_level == "HIGH RISK"),
            normal_frames=sum(1 for pt in timeline if pt.model_b_risk_level == "NORMAL"),
            detected_events=sum(1 for e in events if e.detected_by in ("model_b_cnn_lstm", "consensus")),
            near_miss_events=sum(
                1 for e in events if e.event_type == "NEAR_MISS" and e.detected_by in ("model_b_cnn_lstm", "consensus")
            ),
            potential_collision_events=sum(
                1
                for e in events
                if e.event_type in ("POTENTIAL_COLLISION", "CONFIRMED_COLLISION")
                and e.detected_by in ("model_b_cnn_lstm", "consensus")
            ),
        )

    evaluation = evaluate_against_ground_truth(
        timeline=timeline,
        gt_events=ground_truth,
        has_model_a=run_model_a,
        has_model_b=run_model_b,
    )

    total_ms = (time.perf_counter() - t_pipeline_start) * 1000.0
    duration_sec = round((total_src_frames / src_fps) if total_src_frames > 0 else (analyzed_count / out_fps), 2)

    return VideoAnalysisResult(
        analysis_id=aid,
        filename=original_filename,
        created_at=datetime.now(timezone.utc).isoformat(),
        status="completed",
        error_message=ff_err if not ok else None,
        is_demo=False,
        video_metadata={
            "width": out_w,
            "height": out_h,
            "source_fps": round(src_fps, 2),
            "analyzed_fps": round(out_fps, 2),
            "total_source_frames": total_src_frames,
            "analyzed_frames": analyzed_count,
            "duration_seconds": duration_sec,
            "ffmpeg_h264": "enabled" if ok else "fallback_mp4v",
        },
        settings_used=settings.model_dump(),
        original_video_url=original_video_url,
        processed_video_url=f"/api/videos/{aid}/processed",
        total_unique_objects=len(unique_track_classes),
        class_counts=class_counts,
        total_near_miss_events=near_misses,
        total_potential_collisions=pot_collisions,
        total_confirmed_collisions=conf_collisions,
        overall_risk_level=overall_risk,
        latency_breakdown=LatencyBreakdown(
            yolo_detection_ms=round(float(np.sum(yolo_times)), 1),
            tracking_and_risk_ms=round(float(np.sum(track_risk_times)), 1),
            model_a_cnn_ms=round(float(np.sum(cnn_times)), 1) if cnn_times else 0.0,
            model_b_cnn_lstm_ms=round(float(np.sum(lstm_times)), 1) if lstm_times else 0.0,
            video_annotation_and_ffmpeg_ms=round(encoding_ms, 1),
            total_pipeline_ms=round(total_ms, 1),
        ),
        model_a_stats=model_a_stats,
        model_b_stats=model_b_stats,
        events=events,
        timeline=timeline,
        evaluation=evaluation,
    )
