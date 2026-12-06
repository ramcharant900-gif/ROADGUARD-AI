import React from 'react';
import {
  Activity,
  AlertTriangle,
  Car,
  Cpu,
  Info,
  ShieldAlert,
  ShieldCheck,
  Video,
} from 'lucide-react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  Cell,
} from 'recharts';
import { PrototypeBadge, RiskBadge, StatCard } from '../components/Badges';

export default function DashboardPage({ dashboard, analyses, onNavigate, onSelectAnalysis }) {
  if (!dashboard) {
    return (
      <div className="p-6 text-slate-400 text-sm">Loading dashboard telemetry...</div>
    );
  }

  const { is_demo, demo_notice, summary, risk_distribution, recent_detections, model_performance_summary } =
    dashboard;

  const accidentAlerts = (summary.potential_collisions || 0) + (summary.confirmed_collisions || 0);

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <div className="flex items-center gap-2.5">
            <h1 className="text-2xl font-bold text-slate-100 tracking-tight">
              Traffic Surveillance Overview
            </h1>
            {is_demo && (
              <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-amber-500/15 text-amber-300 border border-amber-500/30">
                DEMONSTRATION DATA
              </span>
            )}
          </div>
          <p className="text-sm text-slate-400 mt-1">
            Intelligent Road Accident Detection &amp; Early Warning System — Frame-Based CNN vs. Temporal CNN-LSTM
          </p>
        </div>

        <button
          onClick={() => onNavigate('video-analysis')}
          className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-sm font-medium transition-colors shadow-lg shadow-blue-950/50"
        >
          <Video className="w-4 h-4" />
          Analyze New Video
        </button>
      </div>

      {is_demo && demo_notice && (
        <div className="flex items-start gap-3 p-4 rounded-xl bg-amber-500/10 border border-amber-500/30 text-amber-200 text-sm">
          <Info className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
          <div>
            <p className="font-semibold text-amber-300">Demonstration Preview Active</p>
            <p className="text-amber-200/80 mt-0.5">{demo_notice}</p>
          </div>
        </div>
      )}

      {/* KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <StatCard
          title="Total Vehicles Detected"
          value={summary.total_vehicles_detected}
          subtitle={`${summary.total_pedestrians_detected || 0} pedestrians tracked`}
          icon={Car}
          accent="blue"
        />
        <StatCard
          title="Near-Miss Events"
          value={summary.near_miss_events}
          subtitle="High convergence / critical TTC"
          icon={AlertTriangle}
          accent="amber"
        />
        <StatCard
          title="Accident Alerts"
          value={accidentAlerts}
          subtitle={`${summary.confirmed_collisions} confirmed · ${summary.potential_collisions} potential`}
          icon={ShieldAlert}
          accent="red"
        />
        <div className="bg-[#0e141f] border border-slate-800/80 rounded-xl p-4 flex flex-col justify-between">
          <div className="flex items-start justify-between">
            <div>
              <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
                System Risk Overview
              </p>
              <div className="mt-2.5">
                <RiskBadge level={summary.overall_risk_level} />
              </div>
            </div>
            <div className="p-2.5 rounded-lg border bg-emerald-500/10 border-emerald-500/20 text-emerald-400">
              <ShieldCheck className="w-5 h-5" />
            </div>
          </div>
          <p className="text-xs text-slate-400 mt-3">
            {summary.videos_analyzed} real video{summary.videos_analyzed === 1 ? '' : 's'} analyzed
          </p>
        </div>
      </div>

      {/* Main Grid: Risk Distribution + Model Performance Summary */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="bg-[#0e141f] border border-slate-800/80 rounded-xl p-5">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-100">Risk Level Overview</h2>
              <p className="text-xs text-slate-400">
                Frame classification counts {is_demo ? '(Demo Sample)' : '(Live Inference)'}
              </p>
            </div>
            <Activity className="w-4 h-4 text-blue-400" />
          </div>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={risk_distribution}>
                <XAxis dataKey="name" stroke="#94a3b8" fontSize={12} tickLine={false} />
                <YAxis stroke="#94a3b8" fontSize={12} tickLine={false} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0b0f17',
                    borderColor: '#1f293d',
                    borderRadius: '8px',
                    fontSize: '12px',
                  }}
                />
                <Bar dataKey="count" radius={[6, 6, 0, 0]}>
                  {risk_distribution.map((entry, index) => (
                    <Cell key={`cell-${index}`} fill={entry.color} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lg:col-span-2 bg-[#0e141f] border border-slate-800/80 rounded-xl p-5 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-3">
              <div>
                <h2 className="text-sm font-semibold text-slate-100">Model Performance Summary</h2>
                <p className="text-xs text-slate-400">{model_performance_summary.note}</p>
              </div>
              <Cpu className="w-4 h-4 text-blue-400" />
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mt-4">
              {/* Model A */}
              <div className="p-4 rounded-lg bg-[#0b0f17] border border-slate-800">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-sm font-semibold text-slate-100">
                    {model_performance_summary.model_a.name}
                  </span>
                  <PrototypeBadge />
                </div>
                <p className="text-xs text-slate-400 mt-1">
                  MobileNetV3-Small spatial features + instantaneous proximity cues
                </p>
                <div className="grid grid-cols-2 gap-3 mt-4 pt-3 border-t border-slate-800/80">
                  <div>
                    <p className="text-[11px] text-slate-400 uppercase">Avg Latency</p>
                    <p className="text-lg font-mono font-semibold text-blue-400">
                      {model_performance_summary.model_a.avg_latency_ms !== null
                        ? `${model_performance_summary.model_a.avg_latency_ms} ms`
                        : 'Pending Video'}
                    </p>
                  </div>
                  <div>
                    <p className="text-[11px] text-slate-400 uppercase">Events Flagged</p>
                    <p className="text-lg font-mono font-semibold text-slate-100">
                      {model_performance_summary.model_a.events_flagged}
                    </p>
                  </div>
                </div>
              </div>

              {/* Model B */}
              <div className="p-4 rounded-lg bg-[#0b0f17] border border-slate-800">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-sm font-semibold text-slate-100">
                    {model_performance_summary.model_b.name}
                  </span>
                  <PrototypeBadge />
                </div>
                <p className="text-xs text-slate-400 mt-1">
                  8-frame CNN sequence + PyTorch LSTM trajectory dynamics
                </p>
                <div className="grid grid-cols-2 gap-3 mt-4 pt-3 border-t border-slate-800/80">
                  <div>
                    <p className="text-[11px] text-slate-400 uppercase">Avg Latency</p>
                    <p className="text-lg font-mono font-semibold text-blue-400">
                      {model_performance_summary.model_b.avg_latency_ms !== null
                        ? `${model_performance_summary.model_b.avg_latency_ms} ms`
                        : 'Pending Video'}
                    </p>
                  </div>
                  <div>
                    <p className="text-[11px] text-slate-400 uppercase">Events Flagged</p>
                    <p className="text-lg font-mono font-semibold text-slate-100">
                      {model_performance_summary.model_b.events_flagged}
                    </p>
                  </div>
                </div>
              </div>
            </div>
          </div>

          <div className="mt-4 pt-3 border-t border-slate-800/70 flex items-center justify-between text-xs text-slate-400">
            <span>Precision / Recall / F1 computed strictly when ground-truth labels are supplied.</span>
            <button
              onClick={() => onNavigate('comparison')}
              className="text-blue-400 hover:text-blue-300 font-medium"
            >
              Inspect Pipeline Comparison →
            </button>
          </div>
        </div>
      </div>

      {/* Recent Detection History */}
      <div className="bg-[#0e141f] border border-slate-800/80 rounded-xl overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-800/80 flex items-center justify-between">
          <div>
            <h2 className="text-sm font-semibold text-slate-100">Recent Detection History</h2>
            <p className="text-xs text-slate-400">
              {is_demo ? 'Sample placeholder entries (Demonstration Data)' : 'Completed YOLOv8 + PyTorch video analyses'}
            </p>
          </div>
          {analyses.length > 0 && (
            <span className="text-xs text-slate-400">{analyses.length} stored runs</span>
          )}
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="bg-[#0b0f17] text-xs uppercase text-slate-400">
              <tr>
                <th className="px-5 py-3">Video Source</th>
                <th className="px-5 py-3">Vehicles</th>
                <th className="px-5 py-3">Near-Misses</th>
                <th className="px-5 py-3">Accident Alerts</th>
                <th className="px-5 py-3">Risk Level</th>
                <th className="px-5 py-3 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {recent_detections.map((item) => (
                <tr key={item.analysis_id} className="hover:bg-slate-800/30 transition-colors">
                  <td className="px-5 py-3.5 font-medium text-slate-200">
                    {item.filename}
                  </td>
                  <td className="px-5 py-3.5 font-mono text-slate-300">{item.vehicles}</td>
                  <td className="px-5 py-3.5 font-mono text-amber-400">{item.near_misses}</td>
                  <td className="px-5 py-3.5 font-mono text-red-400">{item.accident_alerts}</td>
                  <td className="px-5 py-3.5">
                    <RiskBadge level={item.risk_level} />
                  </td>
                  <td className="px-5 py-3.5 text-right">
                    {item.is_demo ? (
                      <span className="text-xs text-slate-500">Demo Entry</span>
                    ) : (
                      <button
                        onClick={() => {
                          onSelectAnalysis(item.analysis_id);
                          onNavigate('video-analysis');
                        }}
                        className="text-xs font-medium text-blue-400 hover:text-blue-300"
                      >
                        View Result
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
