// Two ways to run the frontend:
//  - Live mode: talks to the FastAPI backend. Set VITE_API_BASE to the backend's URL
//    when the frontend is hosted elsewhere (e.g. GitHub Pages); leave it empty when
//    the backend serves the frontend itself or Vite proxies /api in development.
//  - Static demo mode (VITE_STATIC_DEMO=true): no backend. Reads saved analysis
//    results from public/demo/ so the site can be hosted on GitHub Pages.
//    Uploading new video needs the Python backend and is disabled there.

export const API_BASE = (import.meta.env.VITE_API_BASE || '').replace(/\/+$/, '');
export const STATIC_DEMO = import.meta.env.VITE_STATIC_DEMO === 'true';

const DEMO_BASE = `${import.meta.env.BASE_URL}demo/`;
const SETTINGS_KEY = 'roadguard.settings';

async function handleResponse(res) {
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data?.detail) msg = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail);
    } catch {
      const text = await res.text().catch(() => '');
      if (text) msg = text;
    }
    throw new Error(msg);
  }
  return res.json();
}

// Video URLs from the backend are root-relative ("/api/videos/..."); point them at the API host.
function withApiHost(analysis) {
  if (!analysis || !API_BASE) return analysis;
  const fix = (url) => (url && url.startsWith('/') ? `${API_BASE}${url}` : url);
  return {
    ...analysis,
    original_video_url: fix(analysis.original_video_url),
    processed_video_url: fix(analysis.processed_video_url),
  };
}

// ---------------------------------------------------------------------------
// Static demo mode
// ---------------------------------------------------------------------------

let demoCache = null;

async function loadDemoAnalyses() {
  if (!demoCache) {
    const res = await fetch(`${DEMO_BASE}analyses.json`);
    const raw = await handleResponse(res);
    demoCache = raw.map((a) => ({
      ...a,
      // The original upload is not published; the annotated output is.
      original_video_url: null,
      processed_video_url: `${DEMO_BASE}videos/${a.analysis_id}_annotated.mp4`,
    }));
  }
  return demoCache;
}

const DEFAULT_SETTINGS = {
  confidence_threshold: 0.35,
  processing_fps: 6.0,
  warning_risk_threshold: 0.45,
  high_risk_threshold: 0.72,
  ttc_warning_seconds: 3.0,
  ttc_high_risk_seconds: 1.4,
  selected_model: 'both',
};

function sum(arr) {
  return arr.reduce((t, v) => t + v, 0);
}

// Mirrors get_dashboard() in backend/app/main.py.
function buildDashboard(analyses) {
  const done = analyses.filter((a) => a.status === 'completed');
  const vehicles = (a) => sum(Object.entries(a.class_counts).filter(([k]) => k !== 'pedestrian').map(([, v]) => v));
  const rank = { NORMAL: 0, WARNING: 1, 'HIGH RISK': 2 };
  const overall = done.reduce((best, a) => (rank[a.overall_risk_level] > rank[best] ? a.overall_risk_level : best), 'NORMAL');

  let normal = 0;
  let warning = 0;
  let high = 0;
  for (const a of done) {
    for (const pt of a.timeline) {
      const lvl = pt.model_b_risk_level || pt.model_a_risk_level || pt.kinematic_risk_level;
      if (lvl === 'HIGH RISK') high += 1;
      else if (lvl === 'WARNING') warning += 1;
      else normal += 1;
    }
  }

  const avg = (vals) => (vals.length ? Math.round((sum(vals) / vals.length) * 100) / 100 : null);
  const aStats = done.filter((a) => a.model_a_stats).map((a) => a.model_a_stats);
  const bStats = done.filter((a) => a.model_b_stats).map((a) => a.model_b_stats);

  return {
    is_demo: false,
    demo_notice: null,
    summary: {
      videos_analyzed: done.length,
      total_vehicles_detected: sum(done.map(vehicles)),
      total_pedestrians_detected: sum(done.map((a) => a.class_counts.pedestrian || 0)),
      near_miss_events: sum(done.map((a) => a.total_near_miss_events)),
      potential_collisions: sum(done.map((a) => a.total_potential_collisions)),
      confirmed_collisions: sum(done.map((a) => a.total_confirmed_collisions)),
      overall_risk_level: overall,
    },
    risk_distribution: [
      { name: 'NORMAL', count: normal, color: '#22c55e' },
      { name: 'WARNING', count: warning, color: '#f59e0b' },
      { name: 'HIGH RISK', count: high, color: '#ef4444' },
    ],
    recent_detections: done.slice(0, 10).map((a) => ({
      analysis_id: a.analysis_id,
      filename: a.filename,
      created_at: a.created_at,
      vehicles: vehicles(a),
      near_misses: a.total_near_miss_events,
      accident_alerts: a.total_potential_collisions + a.total_confirmed_collisions,
      risk_level: a.overall_risk_level,
      is_demo: false,
    })),
    model_performance_summary: {
      is_demo: false,
      note: 'Aggregated from saved analysis runs of the real pipeline. Both risk heads are experimental prototypes.',
      model_a: {
        name: 'Model A — Frame-Based CNN',
        status: 'Experimental Prototype',
        avg_latency_ms: avg(aStats.map((s) => s.avg_inference_ms)),
        events_flagged: sum(aStats.map((s) => s.detected_events)),
      },
      model_b: {
        name: 'Model B — Temporal CNN-LSTM',
        status: 'Experimental Prototype',
        avg_latency_ms: avg(bStats.map((s) => s.avg_inference_ms)),
        events_flagged: sum(bStats.map((s) => s.detected_events)),
      },
    },
  };
}

// Mirrors backend/app/evaluation.py.
function predictedWindows(timeline, key) {
  const windows = [];
  let start = null;
  let last = null;
  for (const pt of timeline) {
    const lvl = key === 'a' ? pt.model_a_risk_level : pt.model_b_risk_level;
    if (lvl === 'WARNING' || lvl === 'HIGH RISK') {
      if (start === null) start = pt.timestamp_sec;
      last = pt.timestamp_sec;
    } else if (start !== null) {
      windows.push([start, last]);
      start = null;
      last = null;
    }
  }
  if (start !== null) windows.push([start, last]);
  return windows;
}

function computePrf(pred, gt) {
  const tol = 0.75;
  const overlap = (as, ae, bs, be) => Math.max(as - tol, bs) <= Math.min(ae + tol, be);
  const matched = new Set();
  let tp = 0;
  let fp = 0;
  for (const [ps, pe] of pred) {
    const hit = gt.findIndex((g, i) => !matched.has(i) && overlap(ps, pe, g.start_sec, g.end_sec));
    if (hit >= 0) {
      matched.add(hit);
      tp += 1;
    } else {
      fp += 1;
    }
  }
  const fn = gt.length - matched.size;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const r4 = (v) => Math.round(v * 10000) / 10000;
  return { precision: r4(precision), recall: r4(recall), f1_score: r4(f1), tp, fp, fn };
}

function evaluate(analysis, gtEvents) {
  for (const g of gtEvents) {
    if (typeof g.start_sec !== 'number' || typeof g.end_sec !== 'number' || g.start_sec < 0 || g.end_sec < 0) {
      throw new Error('Each ground-truth event needs numeric start_sec and end_sec of 0 or more.');
    }
  }
  const hasA = !!analysis.model_a_stats;
  const hasB = !!analysis.model_b_stats;
  if (!gtEvents.length) {
    return {
      has_ground_truth: false,
      note: 'Ground-truth labels were not provided for this video. Precision, Recall, and F1 are omitted rather than fabricated.',
      ground_truth_count: 0,
      model_a_metrics: null,
      model_b_metrics: null,
    };
  }
  return {
    has_ground_truth: true,
    note: `Evaluated against ${gtEvents.length} user-supplied ground-truth interval(s) (±0.75s tolerance). Computed in your browser; not saved.`,
    ground_truth_count: gtEvents.length,
    model_a_metrics: hasA ? computePrf(predictedWindows(analysis.timeline, 'a'), gtEvents) : null,
    model_b_metrics: hasB ? computePrf(predictedWindows(analysis.timeline, 'b'), gtEvents) : null,
  };
}

function validateSettings(s) {
  if (s.high_risk_threshold <= s.warning_risk_threshold) {
    throw new Error('high_risk_threshold must be strictly greater than warning_risk_threshold.');
  }
  if (s.ttc_high_risk_seconds >= s.ttc_warning_seconds) {
    throw new Error('ttc_high_risk_seconds must be strictly smaller than ttc_warning_seconds.');
  }
}

const staticApi = {
  async fetchHealth() {
    return { status: 'static', service: 'ROADGUARD AI', device: 'n/a', models_loaded: false, ffmpeg_available: false };
  },
  async fetchDashboard() {
    return buildDashboard(await loadDemoAnalyses());
  },
  async fetchSettings() {
    try {
      const saved = JSON.parse(localStorage.getItem(SETTINGS_KEY) || 'null');
      return { ...DEFAULT_SETTINGS, ...(saved || {}) };
    } catch {
      return { ...DEFAULT_SETTINGS };
    }
  },
  async saveSettings(settings) {
    validateSettings(settings);
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
    return settings;
  },
  async fetchAnalyses() {
    return [...(await loadDemoAnalyses())];
  },
  async deleteAnalysis(analysisId) {
    // Only hides it for this visit; the published file is unchanged.
    demoCache = (await loadDemoAnalyses()).filter((a) => a.analysis_id !== analysisId);
    return { deleted: analysisId };
  },
  async uploadVideo() {
    throw new Error(
      'This is the static GitHub Pages demo. Analyzing new video needs the Python backend (YOLOv8 + PyTorch + FFmpeg); see the README to run it locally.'
    );
  },
  async submitGroundTruthEvaluation(analysisId, gtEvents) {
    const list = await loadDemoAnalyses();
    const idx = list.findIndex((a) => a.analysis_id === analysisId);
    if (idx < 0) throw new Error('Analysis not found.');
    const updated = { ...list[idx], evaluation: evaluate(list[idx], gtEvents) };
    demoCache = list.map((a, i) => (i === idx ? updated : a));
    return updated;
  },
};

// ---------------------------------------------------------------------------
// Live backend
// ---------------------------------------------------------------------------

const liveApi = {
  async fetchHealth() {
    return handleResponse(await fetch(`${API_BASE}/api/health`));
  },
  async fetchDashboard() {
    const d = await handleResponse(await fetch(`${API_BASE}/api/dashboard`));
    return d;
  },
  async fetchSettings() {
    return handleResponse(await fetch(`${API_BASE}/api/settings`));
  },
  async saveSettings(settings) {
    const res = await fetch(`${API_BASE}/api/settings`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(settings),
    });
    return handleResponse(res);
  },
  async fetchAnalyses() {
    const list = await handleResponse(await fetch(`${API_BASE}/api/analyses`));
    return list.map(withApiHost);
  },
  async deleteAnalysis(analysisId) {
    return handleResponse(await fetch(`${API_BASE}/api/analyses/${analysisId}`, { method: 'DELETE' }));
  },
  async uploadVideo(file, groundTruthJson = '') {
    const formData = new FormData();
    formData.append('file', file);
    if (groundTruthJson && groundTruthJson.trim()) {
      formData.append('ground_truth_json', groundTruthJson.trim());
    }
    const res = await fetch(`${API_BASE}/api/videos/upload`, { method: 'POST', body: formData });
    return withApiHost(await handleResponse(res));
  },
  async submitGroundTruthEvaluation(analysisId, gtEvents) {
    const res = await fetch(`${API_BASE}/api/analyses/${analysisId}/evaluate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(gtEvents),
    });
    return withApiHost(await handleResponse(res));
  },
};

const api = STATIC_DEMO ? staticApi : liveApi;

export const fetchHealth = () => api.fetchHealth();
export const fetchDashboard = () => api.fetchDashboard();
export const fetchSettings = () => api.fetchSettings();
export const saveSettings = (s) => api.saveSettings(s);
export const fetchAnalyses = () => api.fetchAnalyses();
export const deleteAnalysis = (id) => api.deleteAnalysis(id);
export const uploadVideo = (file, gt) => api.uploadVideo(file, gt);
export const submitGroundTruthEvaluation = (id, gt) => api.submitGroundTruthEvaluation(id, gt);
