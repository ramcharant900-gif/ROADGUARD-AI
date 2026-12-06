#!/usr/bin/env bash
set -e

echo "=== ROADGUARD AI Startup ==="

# 1. Install Python dependencies
if [ ! -d "backend/.venv" ]; then
  python3 -m venv backend/.venv || true
fi

if [ -f "backend/.venv/bin/python" ]; then
  PY_BIN="backend/.venv/bin/python"
else
  PY_BIN="python3"
fi

$PY_BIN -m pip install --upgrade pip
$PY_BIN -m pip install -r backend/requirements.txt

# 2. Build React frontend if not already built
if [ ! -d "frontend/node_modules" ]; then
  (cd frontend && npm install)
fi

if [ ! -d "frontend/dist" ]; then
  (cd frontend && npm run build)
fi

# 3. Launch unified FastAPI server (serves API + built React frontend on port 8000)
cd backend
exec $PY_BIN -m uvicorn app.main:app --host 0.0.0.0 --port 8000
