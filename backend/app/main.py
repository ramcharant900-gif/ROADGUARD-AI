from pathlib import Path
from typing import List, Optional
import json
import shutil
import uuid

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import (
    ALLOWED_VIDEO_EXTENSIONS,
    AppSettings,
    PROCESSED_DIR,
    RESULTS_FILE,
    UPLOAD_DIR,
    load_settings,
    save_settings,
)
from app.demo_data import get_demo_dashboard_payload
from app.evaluation import evaluate_against_ground_truth
from app.models_pipeline import model_suite
from app.schemas import GroundTruthEvent, VideoAnalysisResult
from app.video_processor import _find_ffmpeg_exe, process_video_pipeline


app = FastAPI(
    title="ROADGUARD AI API",
    description="Intelligent Road Accident Detection and Early Warning System Backend",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _load_analyses() -> List[VideoAnalysisResult]:
    if not RESULTS_FILE.exists():
        return []
    try:
        raw = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
        return [VideoAnalysisResult(**item) for item in raw]
    except Exception:
        return []


def _save_analyses(items: List[VideoAnalysisResult]) -> None:
    payload = [item.model_dump() for item in items]
    RESULTS_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")


@app.get("/api/health")
def health_check():
    ffmpeg_exe = _find_ffmpeg_exe()
    return {
        "status": "ok",
        "service": "ROADGUARD AI",
        "device": str(model_suite.device),
        "models_loaded": model_suite.yolo_model is not None and model_suite.cnn_backbone is not None,
        "load_error": model_suite.load_error,
        "ffmpeg_available": ffmpeg_exe is not None,
        "ffmpeg_path": ffmpeg_exe,
    }


@app.get("/api/settings", response_model=AppSettings)
def get_settings():
    return load_settings()


@app.put("/api/settings", response_model=AppSettings)
def update_settings(new_settings: AppSettings):
    if new_settings.high_risk_threshold <= new_settings.warning_risk_threshold:
        raise HTTPException(
            status_code=400,
            detail="high_risk_threshold must be strictly greater than warning_risk_threshold.",
        )
    if new_settings.ttc_high_risk_seconds >= new_settings.ttc_warning_seconds:
        raise HTTPException(
            status_code=400,
            detail="ttc_high_risk_seconds must be strictly smaller than ttc_warning_seconds.",
        )
    return save_settings(new_settings)


@app.get("/api/dashboard")
def get_dashboard():
    analyses = [a for a in _load_analyses() if a.status == "completed"]
    if not analyses:
        return get_demo_dashboard_payload()

    total_vehicles = sum(
        sum(v for k, v in a.class_counts.items() if k != "pedestrian")
        for a in analyses
    )
    total_pedestrians = sum(a.class_counts.get("pedestrian", 0) for a in analyses)
    near_misses = sum(a.total_near_miss_events for a in analyses)
    pot_collisions = sum(a.total_potential_collisions for a in analyses)
    conf_collisions = sum(a.total_confirmed_collisions for a in analyses)

    risk_rank = {"NORMAL": 0, "WARNING": 1, "HIGH RISK": 2}
    overall_risk = max((a.overall_risk_level for a in analyses), key=lambda r: risk_rank[r])

    normal_frames = 0
    warning_frames = 0
    high_risk_frames = 0
    for a in analyses:
        for pt in a.timeline:
            lvl = pt.model_b_risk_level or pt.model_a_risk_level or pt.kinematic_risk_level
            if lvl == "HIGH RISK":
                high_risk_frames += 1
            elif lvl == "WARNING":
                warning_frames += 1
            else:
                normal_frames += 1

    model_a_latencies = [a.model_a_stats.avg_inference_ms for a in analyses if a.model_a_stats]
    model_b_latencies = [a.model_b_stats.avg_inference_ms for a in analyses if a.model_b_stats]

    return {
        "is_demo": False,
        "demo_notice": None,
        "summary": {
            "videos_analyzed": len(analyses),
            "total_vehicles_detected": total_vehicles,
            "total_pedestrians_detected": total_pedestrians,
            "near_miss_events": near_misses,
            "potential_collisions": pot_collisions,
            "confirmed_collisions": conf_collisions,
            "overall_risk_level": overall_risk,
        },
        "risk_distribution": [
            {"name": "NORMAL", "count": normal_frames, "color": "#22c55e"},
            {"name": "WARNING", "count": warning_frames, "color": "#f59e0b"},
            {"name": "HIGH RISK", "count": high_risk_frames, "color": "#ef4444"},
        ],
        "recent_detections": [
            {
                "analysis_id": a.analysis_id,
                "filename": a.filename,
                "created_at": a.created_at,
                "vehicles": sum(v for k, v in a.class_counts.items() if k != "pedestrian"),
                "near_misses": a.total_near_miss_events,
                "accident_alerts": a.total_potential_collisions + a.total_confirmed_collisions,
                "risk_level": a.overall_risk_level,
                "is_demo": False,
            }
            for a in reversed(analyses[-10:])
        ],
        "model_performance_summary": {
            "is_demo": False,
            "note": "Aggregated from real analyzed video runs. Both risk heads are experimental prototypes.",
            "model_a": {
                "name": "Model A — Frame-Based CNN",
                "status": "Experimental Prototype",
                "avg_latency_ms": round(sum(model_a_latencies) / len(model_a_latencies), 2) if model_a_latencies else None,
                "events_flagged": sum(a.model_a_stats.detected_events for a in analyses if a.model_a_stats),
            },
            "model_b": {
                "name": "Model B — Temporal CNN-LSTM",
                "status": "Experimental Prototype",
                "avg_latency_ms": round(sum(model_b_latencies) / len(model_b_latencies), 2) if model_b_latencies else None,
                "events_flagged": sum(a.model_b_stats.detected_events for a in analyses if a.model_b_stats),
            },
        },
    }


@app.post("/api/videos/upload", response_model=VideoAnalysisResult)
async def upload_and_analyze_video(
    file: UploadFile = File(...),
    ground_truth_json: Optional[str] = Form(default=None),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing uploaded filename.")

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{ext}'. Allowed formats: MP4, AVI, MOV.",
        )

    gt_events: Optional[List[GroundTruthEvent]] = None
    if ground_truth_json and ground_truth_json.strip():
        try:
            raw_gt = json.loads(ground_truth_json)
            if not isinstance(raw_gt, list):
                raise ValueError("Ground-truth JSON must be an array of interval objects.")
            gt_events = [GroundTruthEvent(**item) for item in raw_gt]
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid ground_truth_json: {exc}")

    aid = uuid.uuid4().hex[:12]
    saved_input = UPLOAD_DIR / f"{aid}{ext}"

    try:
        with saved_input.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to save uploaded file: {exc}")
    finally:
        await file.close()

    settings = load_settings()
    try:
        result = process_video_pipeline(
            input_path=saved_input,
            original_filename=file.filename,
            original_video_url=f"/api/videos/{aid}/original",
            settings=settings,
            analysis_id=aid,
            ground_truth=gt_events,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Video inference failed: {exc}",
        )

    analyses = _load_analyses()
    analyses.append(result)
    _save_analyses(analyses)
    return result


@app.get("/api/analyses", response_model=List[VideoAnalysisResult])
def list_analyses():
    return list(reversed(_load_analyses()))


@app.get("/api/analyses/{analysis_id}", response_model=VideoAnalysisResult)
def get_analysis(analysis_id: str):
    for item in _load_analyses():
        if item.analysis_id == analysis_id:
            return item
    raise HTTPException(status_code=404, detail="Analysis not found.")


@app.delete("/api/analyses/{analysis_id}")
def delete_analysis(analysis_id: str):
    analyses = _load_analyses()
    remaining = [a for a in analyses if a.analysis_id != analysis_id]
    if len(remaining) == len(analyses):
        raise HTTPException(status_code=404, detail="Analysis not found.")
    _save_analyses(remaining)

    for p in list(UPLOAD_DIR.glob(f"{analysis_id}.*")) + list(PROCESSED_DIR.glob(f"{analysis_id}*")):
        p.unlink(missing_ok=True)
    return {"deleted": analysis_id}


@app.post("/api/analyses/{analysis_id}/evaluate", response_model=VideoAnalysisResult)
def evaluate_analysis_ground_truth(analysis_id: str, gt_events: List[GroundTruthEvent]):
    analyses = _load_analyses()
    for idx, item in enumerate(analyses):
        if item.analysis_id == analysis_id:
            eval_res = evaluate_against_ground_truth(
                timeline=item.timeline,
                gt_events=gt_events,
                has_model_a=item.model_a_stats is not None,
                has_model_b=item.model_b_stats is not None,
            )
            item.evaluation = eval_res
            analyses[idx] = item
            _save_analyses(analyses)
            return item
    raise HTTPException(status_code=404, detail="Analysis not found.")


@app.get("/api/videos/{analysis_id}/original")
def get_original_video(analysis_id: str):
    matches = list(UPLOAD_DIR.glob(f"{analysis_id}.*"))
    if not matches:
        raise HTTPException(status_code=404, detail="Original video not found.")
    path = matches[0]
    return FileResponse(path, filename=path.name)


@app.get("/api/videos/{analysis_id}/processed")
def get_processed_video(analysis_id: str, download: bool = Query(default=False)):
    path = PROCESSED_DIR / f"{analysis_id}_annotated.mp4"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Processed video not found.")
    headers = {}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="roadguard_{analysis_id}_annotated.mp4"'
    return FileResponse(path, media_type="video/mp4", headers=headers)


# Serve built React frontend in production / Replit
FRONTEND_DIST = Path(__file__).resolve().parent.parent.parent / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        target = FRONTEND_DIST / full_path
        if target.is_file():
            return FileResponse(target)
        return FileResponse(FRONTEND_DIST / "index.html")
