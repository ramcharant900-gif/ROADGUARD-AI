# ---- build frontend ----
FROM node:20-slim AS frontend
WORKDIR /app
COPY . .
RUN npm install && npm run build

# ---- backend + serve ----
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libglib2.0-0 libgl1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app

COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r backend/requirements.txt

COPY . .
COPY --from=frontend /app/dist ./dist

# pre-download model weights so first request isn't slow
RUN python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')" || true

WORKDIR /app/backend
EXPOSE 7860
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
