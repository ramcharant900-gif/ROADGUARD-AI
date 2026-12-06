import React from 'react';
import { Cpu, GitCompare, Info, Layers } from 'lucide-react';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from 'recharts';
import { PrototypeBadge } from '../components/Badges';

export default function ComparisonPage({ activeAnalysis, analyses, onSelectAnalysis, onNavigate }) {
  if (!activeAnalysis) {
    return (
      <div className="bg-[#0e141f] border border-slate-800 rounded-xl p-8 text-center space-y-3">
        <GitCompare className="w-10 h-10 text-blue-400 mx-auto" />
        <h2 className="text-lg font-semibold text-slate-100">CNN vs. CNN-LSTM Comparison</h2>
        <p className="text-sm text-slate-400 max-w-md mx-auto">
          Process a video to compare Model A (Frame-Based CNN) and Model B (Temporal CNN-LSTM) risk trajectories, latency, and near-miss sensitivity side-by-side.
        </p>
        <button
          onClick={() => onNavigate('video-analysis')}
          className="px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-sm font-medium"
        >
          Upload Video to Compare
        </button>
      </div>
    );
  }

  const { model_a_stats: ma, model_b_stats: mb, timeline } = activeAnalysis;

  const chartData = timeline.map((pt) => ({
    time: `${pt.timestamp_sec}s`,
    modelA: pt.model_a_cnn_score !== null ? Number((pt.model_a_cnn_score * 100).toFixed(1)) : null,
    modelB: pt.model_b_lstm_score !== null ? Number((pt.model_b_lstm_score * 100).toFixed(1)) : null,
  }));

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-slate-100 tracking-tight">
            CNN vs. CNN-LSTM Pipeline Comparison
          </h1>
          <p className="text-sm text-slate-400 mt-1">
            Comparing individual-frame spatial risk scoring (Model A) against 8-frame temporal trajectory modelling (Model B)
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

      {/* Prototype Transparency Banner */}
      <div className="flex items-start gap-3 p-4 rounded-xl bg-blue-500/10 border border-blue-500/25 text-xs text-slate-300">
        <Info className="w-4 h-4 text-blue-400 shrink-0 mt-0.5" />
        <div>
          <p className="font-semibold text-blue-300">Experimental Prototype Notice</p>
          <p className="mt-0.5">
            Both PyTorch pipelines extract real spatial embeddings using pretrained ImageNet MobileNetV3-Small weights.
            Model B additionally models 8-frame sequences through a PyTorch <code className="text-blue-200">nn.LSTM</code> fused with tracked kinematic trajectories.
            Because no labeled accident/near-miss training checkpoint is bundled, both risk heads are marked as Experimental Prototypes.
          </p>
        </div>
      </div>

      {/* Model A & Model B Architecture Cards */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-[#0e141f] border border-slate-800/80 rounded-xl p-5 space-y-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2.5">
              <div className="p-2 rounded-lg bg-blue-500/10 border border-blue-500/20 text-blue-400">
                <Cpu className="w-5 h-5" />
              </div>
              <div>
                <h2 className="text-base font-semibold text-slate-100">Model A: Frame-Based CNN</h2>
                <p className="text-xs text-slate-400">Single-frame spatial features + instantaneous proximity</p>
              </div>
            </div>
            <PrototypeBadge />
          </div>

          {ma ? (
            <>
              <p className="text-xs text-slate-400">{ma.prototype_notice}</p>
              <div className="grid grid-cols-3 gap-3 pt-2">
                <div className="bg-[#0b0f17] border border-slate-800 rounded-lg p-3">
                  <p className="text-[11px] text-slate-400 uppercase">Avg Inference</p>
                  <p className="text-lg font-mono font-bold text-blue-400">{ma.avg_inference_ms} ms</p>
                </div>
                <div className="bg-[#0b0f17] border border-slate-800 rounded-lg p-3">
                  <p className="text-[11px] text-slate-400 uppercase">Warning Frames</p>
                  <p className="text-lg font-mono font-bold text-amber-400">{ma.warning_frames}</p>
                </div>
                <div className="bg-[#0b0f17] border border-slate-800 rounded-lg p-3">
                  <p className="text-[11px] text-slate-400 uppercase">High-Risk Frames</p>
                  <p className="text-lg font-mono font-bold text-red-400">{ma.high_risk_frames}</p>
                </div>
              </div>
            </>
          ) : (
            <p className="text-sm text-slate-400">Model A was disabled in Settings for this run.</p>
          )}
        </div>

        <div className="bg-[#0e141f] border border-slate-800/80 rounded-xl p-5 space-y-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2.5">
              <div className="p-2 rounded-lg bg-emerald-500/10 border border-emerald-500/20 text-emerald-400">
                <Layers className="w-5 h-5" />
              </div>
              <div>
                <h2 className="text-base font-semibold text-slate-100">Model B: Temporal CNN-LSTM</h2>
                <p className="text-xs text-slate-400">8-frame sequence LSTM + movement &amp; TTC dynamics</p>
              </div>
            </div>
            <PrototypeBadge />
          </div>

          {mb ? (
            <>
              <p className="text-xs text-slate-400">{mb.prototype_notice}</p>
              <div className="grid grid-cols-3 gap-3 pt-2">
                <div className="bg-[#0b0f17] border border-slate-800 rounded-lg p-3">
                  <p className="text-[11px] text-slate-400 uppercase">Avg Inference</p>
                  <p className="text-lg font-mono font-bold text-emerald-400">{mb.avg_inference_ms} ms</p>
                </div>
                <div className="bg-[#0b0f17] border border-slate-800 rounded-lg p-3">
                  <p className="text-[11px] text-slate-400 uppercase">Warning Frames</p>
                  <p className="text-lg font-mono font-bold text-amber-400">{mb.warning_frames}</p>
                </div>
                <div className="bg-[#0b0f17] border border-slate-800 rounded-lg p-3">
                  <p className="text-[11px] text-slate-400 uppercase">High-Risk Frames</p>
                  <p className="text-lg font-mono font-bold text-red-400">{mb.high_risk_frames}</p>
                </div>
              </div>
            </>
          ) : (
            <p className="text-sm text-slate-400">Model B was disabled in Settings for this run.</p>
          )}
        </div>
      </div>

      {/* Temporal Risk Score Overlay Chart */}
      <div className="bg-[#0e141f] border border-slate-800/80 rounded-xl p-5">
        <div className="mb-4">
          <h2 className="text-sm font-semibold text-slate-100">
            Risk Score Trajectory (%) — Frame-Based CNN vs. Temporal CNN-LSTM
          </h2>
          <p className="text-xs text-slate-400">
            Observe how Model B reacts to approaching trajectories and closing speeds across consecutive frames
          </p>
        </div>
        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1f293d" />
              <XAxis dataKey="time" stroke="#94a3b8" fontSize={11} />
              <YAxis domain={[0, 100]} stroke="#94a3b8" fontSize={11} unit="%" />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#0b0f17',
                  borderColor: '#1f293d',
                  borderRadius: '8px',
                  fontSize: '12px',
                }}
              />
              <Legend />
              {ma && (
                <Line
                  type="monotone"
                  dataKey="modelA"
                  name="Model A (Frame CNN)"
                  stroke="#3b82f6"
                  strokeWidth={2}
                  dot={false}
                />
              )}
              {mb && (
                <Line
                  type="monotone"
                  dataKey="modelB"
                  name="Model B (Temporal CNN-LSTM)"
                  stroke="#10b981"
                  strokeWidth={2}
                  dot={false}
                />
              )}
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
