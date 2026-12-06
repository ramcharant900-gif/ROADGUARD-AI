import json
import os
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_FILE = DATA_DIR / "analyses.json"
SETTINGS_FILE = DATA_DIR / "settings.json"
MODELS_DIR = BASE_DIR / "weights"

for _d in (DATA_DIR, UPLOAD_DIR, PROCESSED_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("YOLO_CONFIG_DIR", str(DATA_DIR / "ultralytics"))
os.environ.setdefault("TORCH_HOME", str(MODELS_DIR / "torch"))

TARGET_COCO_CLASSES = {
    0: "pedestrian",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov"}


class AppSettings(BaseModel):
    confidence_threshold: float = Field(default=0.35, ge=0.1, le=0.95)
    processing_fps: float = Field(default=6.0, ge=1.0, le=30.0)
    warning_risk_threshold: float = Field(default=0.45, ge=0.1, le=0.9)
    high_risk_threshold: float = Field(default=0.72, ge=0.2, le=0.98)
    ttc_warning_seconds: float = Field(default=3.0, ge=0.5, le=10.0)
    ttc_high_risk_seconds: float = Field(default=1.4, ge=0.2, le=5.0)
    selected_model: Literal["both", "cnn", "cnn_lstm"] = "both"


def load_settings() -> AppSettings:
    if SETTINGS_FILE.exists():
        try:
            raw = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            return AppSettings(**raw)
        except Exception:
            pass
    default = AppSettings()
    save_settings(default)
    return default


def save_settings(settings: AppSettings) -> AppSettings:
    SETTINGS_FILE.write_text(settings.model_dump_json(indent=2), encoding="utf-8")
    return settings
