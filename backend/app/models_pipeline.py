from collections import deque
from typing import Dict, List, Optional, Tuple
import time
import math
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from ultralytics import YOLO

from app.config import AppSettings, MODELS_DIR, TARGET_COCO_CLASSES
from app.schemas import PairInteraction, RiskLevel
from app.tracker import TrackState


class SpatialRiskHead(nn.Module):
    """Lightweight PyTorch frame-level spatial risk scorer (Experimental Prototype)."""

    def __init__(self, embed_dim: int = 576):
        super().__init__()
        torch.manual_seed(42)
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 16),
            nn.ReLU(),
        )
        self.spatial_gate = nn.Linear(16 + 4, 1)

    def forward(self, frame_emb: torch.Tensor, spatial_cues: torch.Tensor) -> torch.Tensor:
        z = self.proj(frame_emb)
        combined = torch.cat([z, spatial_cues], dim=-1)
        raw = torch.sigmoid(self.spatial_gate(combined))
        return raw


class TemporalCNNLSTMNet(nn.Module):
    """
    Lightweight PyTorch CNN-LSTM temporal sequence model (Experimental Prototype).
    Combines spatial CNN embeddings with kinematic trajectory vectors across T consecutive frames.
    """

    def __init__(self, cnn_dim: int = 576, kin_dim: int = 6, hidden_dim: int = 96):
        super().__init__()
        torch.manual_seed(1337)
        self.spatial_compress = nn.Sequential(
            nn.Linear(cnn_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
        )
        self.lstm = nn.LSTM(
            input_size=64 + kin_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, cnn_seq: torch.Tensor, kin_seq: torch.Tensor) -> torch.Tensor:
        # cnn_seq: (B, T, 576), kin_seq: (B, T, 6)
        spatial = self.spatial_compress(cnn_seq)
        seq_in = torch.cat([spatial, kin_seq], dim=-1)
        lstm_out, _ = self.lstm(seq_in)
        last_hidden = lstm_out[:, -1, :]
        return torch.sigmoid(self.head(last_hidden))


class RoadGuardModelSuite:
    """
    Holds the pretrained YOLO detector, shared ImageNet MobileNetV3-Small CNN backbone,
    Model A (Frame-Based CNN), and Model B (Temporal CNN-LSTM).
    """

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.yolo_model: Optional[YOLO] = None
        self.cnn_backbone: Optional[nn.Module] = None
        self.frame_head: Optional[SpatialRiskHead] = None
        self.temporal_net: Optional[TemporalCNNLSTMNet] = None
        self.load_error: Optional[str] = None

        self.preprocess = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def ensure_loaded(self) -> None:
        if self.yolo_model is not None and self.cnn_backbone is not None:
            return
        try:
            yolo_path = MODELS_DIR / "yolov8n.pt"
            self.yolo_model = YOLO(str(yolo_path))

            weights = models.MobileNet_V3_Small_Weights.DEFAULT
            backbone = models.mobilenet_v3_small(weights=weights)
            # Keep feature extractor + avgpool -> 576-d embedding
            backbone.classifier = nn.Identity()
            backbone.eval()
            backbone.to(self.device)
            self.cnn_backbone = backbone

            self.frame_head = SpatialRiskHead(embed_dim=576).to(self.device).eval()
            self.temporal_net = TemporalCNNLSTMNet(cnn_dim=576, kin_dim=6, hidden_dim=96).to(self.device).eval()
            self.load_error = None
        except Exception as exc:
            self.load_error = f"Model initialization failed: {exc}"
            raise RuntimeError(self.load_error) from exc

    def detect_objects(
        self, frame_bgr: np.ndarray, confidence_threshold: float
    ) -> Tuple[List[Tuple[str, float, List[float]]], float]:
        self.ensure_loaded()
        t0 = time.perf_counter()
        results = self.yolo_model.predict(
            source=frame_bgr,
            conf=confidence_threshold,
            classes=list(TARGET_COCO_CLASSES.keys()),
            verbose=False,
            device=0 if self.device.type == "cuda" else "cpu",
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        detections: List[Tuple[str, float, List[float]]] = []
        if results and len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            xyxy_list = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            for box, conf, cls_id in zip(xyxy_list, confs, clss):
                cls_name = TARGET_COCO_CLASSES.get(int(cls_id))
                if cls_name is None:
                    continue
                detections.append((cls_name, float(conf), [float(v) for v in box]))
        return detections, elapsed_ms

    @torch.no_grad()
    def extract_cnn_embedding(self, frame_bgr: np.ndarray) -> Tuple[torch.Tensor, float]:
        self.ensure_loaded()
        t0 = time.perf_counter()
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        tensor = self.preprocess(frame_rgb).unsqueeze(0).to(self.device)
        emb = self.cnn_backbone(tensor)  # (1, 576)
        emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return emb, elapsed_ms

    @torch.no_grad()
    def run_model_a_frame_cnn(
        self,
        frame_emb: torch.Tensor,
        tracks: List[TrackState],
        interactions: List[PairInteraction],
        settings: AppSettings,
    ) -> Tuple[float, RiskLevel, float]:
        """
        Model A: Frame-Based CNN
        Evaluates individual frame spatial representation + instantaneous proximity cues.
        """
        t0 = time.perf_counter()
        max_iou = max((p.iou for p in interactions), default=0.0)
        min_dist = min((p.approx_distance_m for p in interactions), default=12.0)
        inv_min_dist = min(1.0, 1.8 / max(0.35, min_dist)) if interactions else 0.0
        density = min(1.0, len(tracks) / 14.0)
        overlap_ratio = min(1.0, sum(1 for p in interactions if p.iou > 0.03) / 3.0)

        spatial_cues = torch.tensor(
            [[max_iou, inv_min_dist, density, overlap_ratio]],
            dtype=torch.float32,
            device=self.device,
        )
        proto_logit = float(self.frame_head(frame_emb, spatial_cues).item())

        # Spatial frame risk score blends instantaneous geometric proximity with CNN spatial activation
        spatial_heuristic = min(1.0, 0.55 * max_iou * 2.5 + 0.45 * inv_min_dist + 0.12 * overlap_ratio)
        score = round(min(0.99, max(0.02, 0.25 * proto_logit + 0.75 * spatial_heuristic)), 4)

        level = _score_to_risk(score, settings)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return score, level, elapsed_ms

    @torch.no_grad()
    def run_model_b_temporal_lstm(
        self,
        seq_buffer: deque,
        tracks: List[TrackState],
        interactions: List[PairInteraction],
        settings: AppSettings,
    ) -> Tuple[float, RiskLevel, float]:
        """
        Model B: Temporal CNN-LSTM (Experimental Prototype)
        Processes a sequence of T consecutive frame embeddings + kinematic trajectory vectors.
        """
        t0 = time.perf_counter()
        if len(seq_buffer) == 0:
            return 0.05, "NORMAL", 0.0

        cnn_list = [item[0] for item in seq_buffer]  # each (1, 576)
        kin_list = [item[1] for item in seq_buffer]  # each (1, 6)

        cnn_seq = torch.cat(cnn_list, dim=0).unsqueeze(0)  # (1, T, 576)
        kin_seq = torch.cat(kin_list, dim=0).unsqueeze(0)  # (1, T, 6)

        lstm_prob = float(self.temporal_net(cnn_seq, kin_seq).item())

        # Temporal trajectory dynamics across the window: closing velocity, TTC urgency, acceleration instability
        recent_kins = kin_seq.squeeze(0).cpu().numpy()  # (T, 6)
        inv_dist_curr = float(recent_kins[-1, 0])
        closing_curr = float(recent_kins[-1, 1])
        inv_ttc_curr = float(recent_kins[-1, 2])
        iou_curr = float(recent_kins[-1, 3])
        converging_ratio = float(recent_kins[-1, 5])

        dist_trend = float(recent_kins[-1, 0] - recent_kins[0, 0]) if len(recent_kins) > 1 else 0.0
        temporal_trajectory_cue = min(
            1.0,
            max(
                0.0,
                0.38 * inv_ttc_curr
                + 0.28 * max(0.0, closing_curr)
                + 0.24 * inv_dist_curr
                + 0.25 * min(1.0, iou_curr * 2.8)
                + 0.18 * max(0.0, dist_trend)
                + 0.12 * converging_ratio,
            ),
        )

        score = round(min(0.99, max(0.02, 0.22 * lstm_prob + 0.78 * temporal_trajectory_cue)), 4)
        level = _score_to_risk(score, settings)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return score, level, elapsed_ms

    def build_kinematic_vector(
        self,
        tracks: List[TrackState],
        interactions: List[PairInteraction],
    ) -> torch.Tensor:
        min_dist = min((p.approx_distance_m for p in interactions), default=12.0)
        inv_min_dist = min(1.0, 1.8 / max(0.35, min_dist)) if interactions else 0.0

        max_closing = max((p.closing_speed_px_s for p in interactions), default=0.0)
        norm_closing = min(1.0, max(0.0, max_closing / 180.0))

        ttcs = [p.ttc_seconds for p in interactions if p.ttc_seconds is not None]
        min_ttc = min(ttcs) if ttcs else None
        inv_ttc = min(1.0, 1.5 / max(0.25, min_ttc)) if min_ttc is not None else 0.0

        max_iou = max((p.iou for p in interactions), default=0.0)
        mean_speed = (sum(t.speed_px_s for t in tracks) / len(tracks)) if tracks else 0.0
        mean_speed_norm = min(1.0, mean_speed / 220.0)

        converging = sum(1 for p in interactions if p.closing_speed_px_s > 15.0)
        converging_ratio = min(1.0, converging / max(1, len(interactions))) if interactions else 0.0

        return torch.tensor(
            [[inv_min_dist, norm_closing, inv_ttc, max_iou, mean_speed_norm, converging_ratio]],
            dtype=torch.float32,
            device=self.device,
        )


def _score_to_risk(score: float, settings: AppSettings) -> RiskLevel:
    if score >= settings.high_risk_threshold:
        return "HIGH RISK"
    if score >= settings.warning_risk_threshold:
        return "WARNING"
    return "NORMAL"


# Singleton shared across FastAPI requests
model_suite = RoadGuardModelSuite()
