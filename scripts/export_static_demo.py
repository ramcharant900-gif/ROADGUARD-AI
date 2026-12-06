"""Copy saved analyses from backend/data into frontend/public/demo/ for the static GitHub Pages build.

Usage: python scripts/export_static_demo.py [analysis_id ...]
With no ids, exports the most recent completed analysis. Re-run after processing new video.
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "backend" / "data"
OUT = ROOT / "frontend" / "public" / "demo"


def main(ids):
    analyses = [a for a in json.loads((SRC / "analyses.json").read_text(encoding="utf-8")) if a["status"] == "completed"]
    if ids:
        chosen = [a for a in analyses if a["analysis_id"] in ids]
    else:
        chosen = analyses[-1:]
    if not chosen:
        sys.exit("No matching completed analyses found.")

    (OUT / "videos").mkdir(parents=True, exist_ok=True)
    for old in (OUT / "videos").glob("*.mp4"):
        old.unlink()
    for a in chosen:
        video = SRC / "processed" / f"{a['analysis_id']}_annotated.mp4"
        if not video.exists():
            sys.exit(f"Missing processed video: {video}")
        shutil.copy2(video, OUT / "videos" / video.name)

    # Newest first, as the API returns them.
    (OUT / "analyses.json").write_text(json.dumps(list(reversed(chosen)), separators=(",", ":")), encoding="utf-8")
    print(f"Exported {len(chosen)} analysis(es) to {OUT}")


if __name__ == "__main__":
    main(sys.argv[1:])
