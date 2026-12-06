import React from 'react';

export function RiskBadge({ level }) {
  const styles = {
    NORMAL: 'bg-emerald-500/15 text-emerald-400 border-emerald-500/30',
    WARNING: 'bg-amber-500/15 text-amber-400 border-amber-500/30',
    'HIGH RISK': 'bg-red-500/15 text-red-400 border-red-500/40 animate-pulse',
  };
  return (
    <span
      className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-xs font-semibold border tracking-wide ${
        styles[level] || 'bg-slate-700/40 text-slate-300 border-slate-600'
      }`}
    >
      <span
        className={`w-1.5 h-1.5 rounded-full ${
          level === 'HIGH RISK'
            ? 'bg-red-400'
            : level === 'WARNING'
            ? 'bg-amber-400'
            : 'bg-emerald-400'
        }`}
      />
      {level}
    </span>
  );
}

export function PrototypeBadge({ label = 'Experimental Prototype' }) {
  return (
    <span className="inline-flex items-center px-2 py-0.5 rounded text-[11px] font-medium bg-blue-500/15 text-blue-300 border border-blue-500/30">
      {label}
    </span>
  );
}

export function StatCard({ title, value, subtitle, icon: Icon, accent = 'blue' }) {
  const accentMap = {
    blue: 'text-blue-400 bg-blue-500/10 border-blue-500/20',
    red: 'text-red-400 bg-red-500/10 border-red-500/20',
    amber: 'text-amber-400 bg-amber-500/10 border-amber-500/20',
    green: 'text-emerald-400 bg-emerald-500/10 border-emerald-500/20',
  };
  return (
    <div className="bg-[#0e141f] border border-slate-800/80 rounded-xl p-4 hover:border-slate-700/80 transition-colors">
      <div className="flex items-start justify-between">
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400">{title}</p>
          <p className="text-2xl font-bold text-slate-100 mt-1.5 font-mono">{value}</p>
          {subtitle && <p className="text-xs text-slate-400 mt-1">{subtitle}</p>}
        </div>
        {Icon && (
          <div className={`p-2.5 rounded-lg border ${accentMap[accent] || accentMap.blue}`}>
            <Icon className="w-5 h-5" />
          </div>
        )}
      </div>
    </div>
  );
}
