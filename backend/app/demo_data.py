from datetime import datetime, timezone


def get_demo_dashboard_payload() -> dict:
    """
    Strictly labeled demonstration preview data shown ONLY when no real videos
    have been processed yet. Never mixed with real inference results.
    """
    return {
        "is_demo": True,
        "demo_notice": (
            "DEMONSTRATION PREVIEW DATA — No real videos have been processed yet. "
            "Upload an MP4, AVI, or MOV video in Video Analysis to populate live YOLO, CNN, and CNN-LSTM metrics."
        ),
        "summary": {
            "videos_analyzed": 0,
            "total_vehicles_detected": 48,
            "total_pedestrians_detected": 7,
            "near_miss_events": 3,
            "potential_collisions": 1,
            "confirmed_collisions": 0,
            "overall_risk_level": "WARNING",
        },
        "risk_distribution": [
            {"name": "NORMAL", "count": 142, "color": "#22c55e"},
            {"name": "WARNING", "count": 24, "color": "#f59e0b"},
            {"name": "HIGH RISK", "count": 8, "color": "#ef4444"},
        ],
        "recent_detections": [
            {
                "analysis_id": "demo-sample-01",
                "filename": "intersection_cam_preview.mp4 (Demo Sample)",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "vehicles": 31,
                "near_misses": 2,
                "accident_alerts": 1,
                "risk_level": "HIGH RISK",
                "is_demo": True,
            },
            {
                "analysis_id": "demo-sample-02",
                "filename": "highway_merge_preview.mp4 (Demo Sample)",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "vehicles": 17,
                "near_misses": 1,
                "accident_alerts": 0,
                "risk_level": "WARNING",
                "is_demo": True,
            },
        ],
        "model_performance_summary": {
            "is_demo": True,
            "note": "Preview baseline placeholders only — real inference latency and event counts appear after processing a video.",
            "model_a": {
                "name": "Model A — Frame-Based CNN",
                "status": "Experimental Prototype",
                "avg_latency_ms": None,
                "events_flagged": 2,
            },
            "model_b": {
                "name": "Model B — Temporal CNN-LSTM",
                "status": "Experimental Prototype",
                "avg_latency_ms": None,
                "events_flagged": 3,
            },
        },
    }
