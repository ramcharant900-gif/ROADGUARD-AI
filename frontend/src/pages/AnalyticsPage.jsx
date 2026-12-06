import React, { useState } from 'react';
import { BarChart3, Clock, Info, Target } from 'lucide-react';
import {
  BarChart,
  Bar,
  LineChart,
  Line,
  PieChart,
  Pie,
  Cell,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from 'recharts';

export default function AnalyticsPage({
  activeAnalysis,
  analyses,
  onSelectAnalysis,
  onEvaluateGroundTruth,
  onNavigate,
}) {
  const [gtText, setGtText] = useState(
    '[{"start_sec": 1.5, "end_sec": 3.5, "label": "near_miss", "description": "Example labeled event"}]'
  );
  const [evalError, setEvalError] = useState(null);
  const [evalBusy, setEvalBusy] = useState(false);

  if (!activeAnalysis) {
    return (
      <div className="bg-[#0e141f] border border-slate-800 rounded-xl p-8 text-center space-y-3">
        <BarChart3 className="w-10 h-10 text-blue-400 mx-auto" />
        <h2 className="text-lg font-semibold text-slate-100">Analytics &amp; Telemetry</h2>
        <p className="text-sm text-slate-400 max-w-md mx-auto">
          Process at least one video to view real inference latency breakdowns, CNN vs. CNN-LSTM comparison charts, risk distributions, and optional ground-truth evaluation.
        </p>
        <button
          onClick={() => onNavigate('video-analysis')}
          className="px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-sm font-medium"
        >
          Analyze Video
        </button>
      </div>
    );
  }

  const { latency_breakdown: lb, model_a_stats: ma, model_b_stats: mb, timeline, evaluation } =
    activeAnalysis;

  const latencyChartData = [
    { stage: 'YOLO Detect', ms: lb.yolo_detection_ms },
    { stage: 'Track & Risk', ms: lb.tracking_and_risk_ms },
    { stage: 'Model A (CNN)', ms: lb.model_a_cnn_ms },
    { stage: 'Model B (LSTM)', ms: lb.model_b_cnn_lstm_ms },
    { stage: 'FFmpeg Encode', ms: lb.video_annotation_and_ffmpeg_ms },
  ];

  const comparisonCounts = [
    {
      metric: 'Warning Frames',
      modelA: ma ? ma.warning_frames : 0,
      modelB: mb ? mb.warning_frames : 0,
    },
    {
      metric: 'High-Risk Frames',
      modelA: ma ? ma.high_risk_frames : 0,
      modelB: mb ? mb.high_risk_frames : 0,
    },
    {
      metric: 'Flagged Events',
      modelA: ma ? ma.detected_events : 0,
      modelB: mb ? mb.detected_events : 0,
    },
  ];

  const riskCounts = {
    NORMAL: timeline.filter((t) => (t.model_b_risk_level || t.model_a_risk_level || t.kinematic_risk_level) === 'NORMAL').length,
    WARNING: timeline.filter((t) => (t.model_b_risk_level || t.model_a_risk_level || t.kinematic_risk_level) === 'WARNING').length,
    'HIGH RISK': timeline.filter((t) => (t.model_b_risk_level || t.model_a_risk_level || t.kinematic_risk_level) === 'HIGH RISK').length,
  };

  const pieData = [
    { name: 'NORMAL', value: riskCounts.NORMAL, color: '#22c55e' },
    { name: 'WARNING', value: riskCounts.WARNING, color: '#f59e0b' },
    { name: 'HIGH RISK', value: riskCounts['HIGH RISK'], color: '#ef4444' },
  ];

  const timelineData = timeline.map((pt) => ({
    time: `${pt.timestamp_sec}s`,
    vehicles: pt.vehicle_count,
    ttc: pt.min_ttc_seconds,
    cnnScore: pt.model_a_cnn_score !== null ? Number((pt.model_a_cnn_score * 100).toFixed(1)) : null,
    lstmScore: pt.model_b_lstm_score !== null ? Number((pt.model_b_lstm_score * 100).toFixed(1)) : null,
  }));

  const handleComputeMetrics = async () => {
    setEvalError(null);
    setEvalBusy(true);
    try {
      const parsed = JSON.parse(gtText);
      if (!Array.isArray(parsed)) throw new Error('JSON must be an array of interval objects.');
      await onEvaluateGroundTruth(activeAnalysis.analysis_id, parsed);
    } catch (err) {
      setEvalError(err.message || 'Invalid ground-truth JSON');
    } finally {
      setEvalBusy(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-slate-100 tracking-tight">Analytics &amp; Evaluation</h1>
          <p className="text-sm text-slate-400 mt-1">
            Measured inference latency, model comparison counts, event timeline, and ground-truth metrics
          </p>
        </div>

        {analyses.length > 1 && (
          <select
            value={activeAnalysis.analysis_id}
            onChange={(e) => onSelectAnalysis(e.target.value)}
            className="bg-[#0e141f] border border-slate-700 rounded-lg px-3 py-2 text-xs text-slate-200"
          >
            {analyses.map((a) => (
              <option key={a.analysis_id} value={a.analysis_id}>
                {a.filename}
              </option>
            ))}
          </select>
        )}
      </div>

      {/* Latency Breakdown + Event Counts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-[#0e141f] border border-slate-800/80 rounded-xl p-5">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-100">Processing Latency Breakdown (ms)</h2>
              <p className="text-xs text-slate-400">
                Total pipeline time: <span className="font-mono text-blue-400">{lb.total_pipeline_ms} ms</span>
              </p>
            </div>
            <Clock className="w-4 h-4 text-blue-400" />
          </div>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={latencyChartData} layout="vertical" margin={{ left: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1f293d" />
                <XAxis type="number" stroke="#94a3b8" fontSize={11} unit=" ms" />
                <YAxis dataKey="stage" type="category" stroke="#94a3b8" fontSize={11} width={95} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0b0f17',
                    borderColor: '#1f293d',
                    borderRadius: '8px',
                    fontSize: '12px',
                  }}
                />
                <Bar dataKey="ms" fill="#3b82f6" radius={[0, 6, 6, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="bg-[#0e141f] border border-slate-800/80 rounded-xl p-5">
          <div className="mb-4">
            <h2 className="text-sm font-semibold text-slate-100">
              Model A (CNN) vs. Model B (CNN-LSTM) Event Counts
            </h2>
            <p className="text-xs text-slate-400">
              Per-frame avg inference: CNN {ma ? `${ma.avg_inference_ms}ms` : 'N/A'} · CNN-LSTM{' '}
              {mb ? `${mb.avg_inference_ms}ms` : 'N/A'}
            </p>
          </div>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={comparisonCounts}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1f293d" />
                <XAxis dataKey="metric" stroke="#94a3b8" fontSize={11} />
                <YAxis stroke="#94a3b8" fontSize={11} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0b0f17',
                    borderColor: '#1f293d',
                    borderRadius: '8px',
                    fontSize: '12px',
                  }}
                />
                <Legend />
                <Bar dataKey="modelA" name="Model A (Frame CNN)" fill="#3b82f6" radius={[6, 6, 0, 0]} />
                <Bar dataKey="modelB" name="Model B (Temporal CNN-LSTM)" fill="#10b981" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Event Timeline + Risk Distribution */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 bg-[#0e141f] border border-slate-800/80 rounded-xl p-5">
          <h2 className="text-sm font-semibold text-slate-100 mb-1">Event &amp; Risk Score Timeline</h2>
          <p className="text-xs text-slate-400 mb-4">Temporal evolution of risk scores and tracked vehicle counts</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={timelineData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1f293d" />
                <XAxis dataKey="time" stroke="#94a3b8" fontSize={11} />
                <YAxis stroke="#94a3b8" fontSize={11} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0b0f17',
                    borderColor: '#1f293d',
                    borderRadius: '8px',
                    fontSize: '12px',
                  }}
                />
                <Legend />
                <Line type="monotone" dataKey="cnnScore" name="Model A Risk (%)" stroke="#3b82f6" dot={false} strokeWidth={2} />
                <Line type="monotone" dataKey="lstmScore" name="Model B Risk (%)" stroke="#10b981" dot={false} strokeWidth={2} />
                <Line type="monotone" dataKey="vehicles" name="Vehicles" stroke="#f59e0b" dot={false} strokeWidth={1.5} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="bg-[#0e141f] border border-slate-800/80 rounded-xl p-5">
          <h2 className="text-sm font-semibold text-slate-100 mb-1">Risk Distribution</h2>
          <p className="text-xs text-slate-400 mb-4">Proportion of analyzed frames by risk level</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={pieData}
                  dataKey="value"
                  nameKey="name"
                  cx="50%"
                  cy="50%"
                  innerRadius={48}
                  outerRadius={78}
                  paddingAngle={3}
                >
                  {pieData.map((entry, idx) => (
                    <Cell key={idx} fill={entry.color} />
                  ))}
                </Pie>
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0b0f17',
                    borderColor: '#1f293d',
                    borderRadius: '8px',
                    fontSize: '12px',
                  }}
                />
                <Legend />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Ground-Truth Precision / Recall / F1 */}
      <div className="bg-[#0e141f] border border-slate-800/80 rounded-xl p-5 space-y-4">
        <div className="flex items-center gap-2">
          <Target className="w-4 h-4 text-blue-400" />
          <h2 className="text-sm font-semibold text-slate-100">
            Precision, Recall &amp; F1 Score (Ground-Truth Evaluation)
          </h2>
        </div>

        <div className="flex items-start gap-2.5 p-3 rounded-lg bg-[#0b0f17] border border-slate-800 text-xs text-slate-300">
          <Info className="w-4 h-4 text-blue-400 shrink-0 mt-0.5" />
          <span>{evaluation.note}</span>
        </div>

        {evaluation.has_ground_truth && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {[
              { title: 'Model A (Frame-Based CNN)', m: evaluation.model_a_metrics },
              { title: 'Model B (Temporal CNN-LSTM)', m: evaluation.model_b_metrics },
            ].map(({ title, m }) => (
              <div key={title} className="p-4 rounded-lg bg-[#0b0f17] border border-slate-800">
                <p className="text-xs font-semibold text-slate-200 mb-3">{title}</p>
                {m ? (
                  <div className="grid grid-cols-3 gap-3 font-mono">
                    <div>
                      <span className="text-[11px] text-slate-400 block">Precision</span>
                      <span className="text-lg font-bold text-blue-400">{m.precision}</span>
                    </div>
                    <div>
                      <span className="text-[11px] text-slate-400 block">Recall</span>
                      <span className="text-lg font-bold text-emerald-400">{m.recall}</span>
                    </div>
                    <div>
                      <span className="text-[11px] text-slate-400 block">F1 Score</span>
                      <span className="text-lg font-bold text-slate-100">{m.f1_score}</span>
                    </div>
                  </div>
                ) : (
                  <p className="text-xs text-slate-500">Model not run in this analysis.</p>
                )}
              </div>
            ))}
          </div>
        )}

        <div className="pt-2 space-y-2">
          <label className="block text-xs font-medium text-slate-400">
            Supply / Update Ground-Truth Event Intervals (JSON) to compute real Precision, Recall &amp; F1:
          </label>
          <textarea
            rows={3}
            value={gtText}
            onChange={(e) => setGtText(e.target.value)}
            className="w-full bg-[#07090d] border border-slate-700 rounded-lg p-3 text-xs font-mono text-slate-200"
          />
          {evalError && <p className="text-xs text-red-400">{evalError}</p>}
          <button
            onClick={handleComputeMetrics}
            disabled={evalBusy}
            className="px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-xs font-semibold"
          >
            {evalBusy ? 'Evaluating...' : 'Compute Precision / Recall / F1'}
          </button>
        </div>
      </div>
    </div>
  );
}
