from typing import List, Optional, Dict, Literal
from pydantic import BaseModel, Field


RiskLevel = Literal["NORMAL", "WARNING", "HIGH RISK"]
EventCategory = Literal["NEAR_MISS", "POTENTIAL_COLLISION", "CONFIRMED_COLLISION", "PROXIMITY_WARNING"]


class DetectedObjectSummary(BaseModel):
    track_id: int
    class_name: str
    confidence: float
    bbox: List[float]  # [x1, y1, x2, y2]
    velocity_px_s: List[float]  # [vx, vy]
    speed_px_s: float
    risk_level: RiskLevel


class PairInteraction(BaseModel):
    track_a: int
    class_a: str
    track_b: int
    class_b: str
    approx_distance_m: float
    edge_distance_px: float
    closing_speed_px_s: float
    ttc_seconds: Optional[float] = None
    iou: float
    risk_level: RiskLevel


class FrameAnalysisPoint(BaseModel):
    frame_index: int
    timestamp_sec: float
    vehicle_count: int
    pedestrian_count: int
    min_approx_distance_m: Optional[float] = None
    min_ttc_seconds: Optional[float] = None
    max_closing_speed_px_s: float = 0.0
    kinematic_risk_level: RiskLevel = "NORMAL"
    model_a_cnn_score: Optional[float] = None
    model_a_risk_level: Optional[RiskLevel] = None
    model_b_lstm_score: Optional[float] = None
    model_b_risk_level: Optional[RiskLevel] = None
    interactions: List[PairInteraction] = Field(default_factory=list)


class RiskEvent(BaseModel):
    event_id: str
    event_type: EventCategory
    severity: RiskLevel
    detected_by: Literal["kinematic", "model_a_cnn", "model_b_cnn_lstm", "consensus"]
    start_sec: float
    end_sec: float
    peak_timestamp_sec: float
    involved_tracks: List[int]
    involved_classes: List[str]
    min_ttc_seconds: Optional[float] = None
    min_approx_distance_m: Optional[float] = None
    max_iou: float = 0.0
    confidence_note: str
    evidence_summary: str


class ModelPerformanceStats(BaseModel):
    model_name: str
    architecture: str
    is_experimental_prototype: bool = True
    prototype_notice: str
    avg_inference_ms: float
    p95_inference_ms: float
    total_inference_ms: float
    warning_frames: int
    high_risk_frames: int
    normal_frames: int
    detected_events: int
    near_miss_events: int
    potential_collision_events: int


class GroundTruthEvent(BaseModel):
    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., ge=0.0)
    label: Literal["near_miss", "collision", "warning"] = "near_miss"
    description: Optional[str] = None


class GroundTruthEvaluation(BaseModel):
    has_ground_truth: bool
    note: str
    ground_truth_count: int = 0
    model_a_metrics: Optional[Dict[str, Optional[float]]] = None
    model_b_metrics: Optional[Dict[str, Optional[float]]] = None


class LatencyBreakdown(BaseModel):
    yolo_detection_ms: float
    tracking_and_risk_ms: float
    model_a_cnn_ms: float
    model_b_cnn_lstm_ms: float
    video_annotation_and_ffmpeg_ms: float
    total_pipeline_ms: float


class VideoAnalysisResult(BaseModel):
    analysis_id: str
    filename: str
    created_at: str
    status: Literal["completed", "failed"]
    error_message: Optional[str] = None
    is_demo: bool = False
    video_metadata: Dict[str, float | int | str]
    settings_used: Dict[str, float | str]
    original_video_url: str
    processed_video_url: Optional[str] = None
    total_unique_objects: int
    class_counts: Dict[str, int]
    total_near_miss_events: int
    total_potential_collisions: int
    total_confirmed_collisions: int
    overall_risk_level: RiskLevel
    latency_breakdown: LatencyBreakdown
    model_a_stats: Optional[ModelPerformanceStats] = None
    model_b_stats: Optional[ModelPerformanceStats] = None
    events: List[RiskEvent] = Field(default_factory=list)
    timeline: List[FrameAnalysisPoint] = Field(default_factory=list)
    evaluation: GroundTruthEvaluation
