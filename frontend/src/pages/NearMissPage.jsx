import React from 'react';
import { AlertTriangle, Compass, Info, ShieldAlert, Timer } from 'lucide-react';
import { RiskBadge } from '../components/Badges';

export default function NearMissPage({ activeAnalysis, analyses, onSelectAnalysis, onNavigate }) {
  if (!activeAnalysis) {
    return (
      <div className="bg-[#0e141f] border border-slate-800 rounded-xl p-8 text-center space-y-3">
        <AlertTriangle className="w-10 h-10 text-amber-400 mx-auto" />
        <h2 className="text-lg font-semibold text-slate-100">No Analyzed Video Selected</h2>
        <p className="text-sm text-slate-400 max-w-md mx-auto">
          Upload and process a traffic video first to inspect pairwise distances, closing speeds, Time-to-Collision (TTC), and near-miss vs. collision classification.
        </p>
        <button
          onClick={() => onNavigate('video-analysis')}
          className="px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-sm font-medium"
        >
          Go to Video Analysis
        </button>
      </div>
    );
  }

  const events = activeAnalysis.events || [];
  const riskyFrames = (activeAnalysis.timeline || []).filter(
    (f) => f.interactions && f.interactions.length > 0
  );

  const badgeForType = (type) => {
    const map = {
      NEAR_MISS: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
      POTENTIAL_COLLISION: 'bg-red-500/15 text-red-300 border-red-500/40',
      CONFIRMED_COLLISION: 'bg-red-600/25 text-red-200 border-red-500',
      PROXIMITY_WARNING: 'bg-blue-500/15 text-blue-300 border-blue-500/30',
    };
    return (
      <span className={`px-2 py-0.5 rounded text-[11px] font-semibold border ${map[type] || ''}`}>
        {type.replace('_', ' ')}
      </span>
    );
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-slate-100 tracking-tight">
            Near-Miss &amp; Collision Detection
          </h1>
          <p className="text-sm text-slate-400 mt-1">
            Pairwise vehicle spacing, relative closing velocity, Time-to-Collision (TTC), and event evidence classification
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

      {/* Methodology Note */}
      <div className="flex items-start gap-3 p-4 rounded-xl bg-blue-500/10 border border-blue-500/25 text-xs text-slate-300">
        <Info className="w-4 h-4 text-blue-400 shrink-0 mt-0.5" />
        <p>
          <strong>Distance &amp; Collision Basis:</strong> Distances are image-space estimates scaled by apparent object height (approximate without camera calibration).
          <strong className="ml-1">Potential Collisions</strong> indicate persistent bounding-box overlap;
          <strong className="ml-1">Confirmed Collisions</strong> are flagged only when strong multi-frame overlap (&ge;0.28 IoU) coincides with abrupt deceleration (&ge;50% speed drop);
          <strong className="ml-1">Near-Misses</strong> capture converging/critical-TTC episodes followed by separation.
        </p>
      </div>

      {/* Summary Counts */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <div className="bg-[#0e141f] border border-slate-800 rounded-xl p-4">
          <div className="flex items-center justify-between">
            <span className="text-xs uppercase text-slate-400">Near-Miss Events</span>
            <AlertTriangle className="w-4 h-4 text-amber-400" />
          </div>
          <p className="text-2xl font-mono font-bold text-amber-400 mt-2">
            {activeAnalysis.total_near_miss_events}
          </p>
        </div>
        <div className="bg-[#0e141f] border border-slate-800 rounded-xl p-4">
          <div className="flex items-center justify-between">
            <span className="text-xs uppercase text-slate-400">Potential Collisions</span>
            <ShieldAlert className="w-4 h-4 text-red-400" />
          </div>
          <p className="text-2xl font-mono font-bold text-red-400 mt-2">
            {activeAnalysis.total_potential_collisions}
          </p>
        </div>
        <div className="bg-[#0e141f] border border-slate-800 rounded-xl p-4">
          <div className="flex items-center justify-between">
            <span className="text-xs uppercase text-slate-400">Confirmed Collisions</span>
            <Timer className="w-4 h-4 text-red-500" />
          </div>
          <p className="text-2xl font-mono font-bold text-slate-100 mt-2">
            {activeAnalysis.total_confirmed_collisions}
          </p>
        </div>
      </div>

      {/* Detected Episodes Table */}
      <div className="bg-[#0e141f] border border-slate-800/80 rounded-xl overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-800">
          <h2 className="text-sm font-semibold text-slate-100">Detected Risk Episodes</h2>
        </div>
        {events.length === 0 ? (
          <div className="p-6 text-sm text-emerald-400">
            No near-miss or collision episodes exceeded the warning thresholds in this video.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-[#0b0f17] uppercase text-slate-400">
                <tr>
                  <th className="px-4 py-3">Window</th>
                  <th className="px-4 py-3">Classification</th>
                  <th className="px-4 py-3">Severity</th>
                  <th className="px-4 py-3">Min TTC</th>
                  <th className="px-4 py-3">Min Approx Dist</th>
                  <th className="px-4 py-3">Detected By</th>
                  <th className="px-4 py-3">Visual Evidence</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {events.map((ev) => (
                  <tr key={ev.event_id} className="hover:bg-slate-800/30">
                    <td className="px-4 py-3 font-mono text-slate-200 whitespace-nowrap">
                      {ev.start_sec}s – {ev.end_sec}s
                    </td>
                    <td className="px-4 py-3">{badgeForType(ev.event_type)}</td>
                    <td className="px-4 py-3">
                      <RiskBadge level={ev.severity} />
                    </td>
                    <td className="px-4 py-3 font-mono text-slate-200">
                      {ev.min_ttc_seconds !== null ? `${ev.min_ttc_seconds}s` : 'N/A'}
                    </td>
                    <td className="px-4 py-3 font-mono text-slate-200">
                      {ev.min_approx_distance_m !== null ? `~${ev.min_approx_distance_m}m` : 'N/A'}
                    </td>
                    <td className="px-4 py-3 font-mono text-blue-300">{ev.detected_by}</td>
                    <td className="px-4 py-3 text-slate-300 max-w-md">
                      <p className="font-medium text-slate-200">{ev.evidence_summary}</p>
                      <p className="text-slate-400 mt-0.5">{ev.confidence_note}</p>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Pairwise Kinematic Log */}
      <div className="bg-[#0e141f] border border-slate-800/80 rounded-xl overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-800 flex items-center gap-2">
          <Compass className="w-4 h-4 text-blue-400" />
          <h2 className="text-sm font-semibold text-slate-100">
            Frame-Level Pairwise Interactions (Top Close Pairs)
          </h2>
        </div>
        <div className="max-h-80 overflow-y-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-[#0b0f17] uppercase text-slate-400 sticky top-0">
              <tr>
                <th className="px-4 py-2.5">Time</th>
                <th className="px-4 py-2.5">Pair</th>
                <th className="px-4 py-2.5">Approx Dist</th>
                <th className="px-4 py-2.5">Closing Speed</th>
                <th className="px-4 py-2.5">TTC</th>
                <th className="px-4 py-2.5">IoU</th>
                <th className="px-4 py-2.5">Risk</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {riskyFrames.slice(0, 60).flatMap((pt) =>
                pt.interactions.slice(0, 2).map((inter, i) => (
                  <tr key={`${pt.frame_index}-${i}`} className="hover:bg-slate-800/20">
                    <td className="px-4 py-2 font-mono text-slate-300">{pt.timestamp_sec}s</td>
                    <td className="px-4 py-2 text-slate-200">
                      #{inter.track_a} ({inter.class_a}) ↔ #{inter.track_b} ({inter.class_b})
                    </td>
                    <td className="px-4 py-2 font-mono text-slate-300">~{inter.approx_distance_m}m</td>
                    <td className="px-4 py-2 font-mono text-slate-300">{inter.closing_speed_px_s} px/s</td>
                    <td className="px-4 py-2 font-mono text-amber-300">
                      {inter.ttc_seconds !== null ? `${inter.ttc_seconds}s` : 'N/A'}
                    </td>
                    <td className="px-4 py-2 font-mono text-slate-400">{inter.iou}</td>
                    <td className="px-4 py-2">
                      <RiskBadge level={inter.risk_level} />
                    </td>
                  </tr>
                ))
              )}
              {riskyFrames.length === 0 && (
                <tr>
                  <td colSpan={7} className="px-4 py-6 text-center text-slate-400">
                    No close pairwise interactions recorded in this video.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
