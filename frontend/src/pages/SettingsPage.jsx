import React, { useEffect, useState } from 'react';
import { CheckCircle2, Save, Sliders } from 'lucide-react';

export default function SettingsPage({ settings, onSaveSettings }) {
  const [form, setForm] = useState(settings);
  const [savedMsg, setSavedMsg] = useState('');
  const [errMsg, setErrMsg] = useState('');
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    if (settings) setForm(settings);
  }, [settings]);

  if (!form) {
    return <div className="p-6 text-slate-400 text-sm">Loading configuration...</div>;
  }

  const handleSubmit = async (e) => {
    e.preventDefault();
    setSaving(true);
    setSavedMsg('');
    setErrMsg('');
    try {
      await onSaveSettings(form);
      setSavedMsg('Settings saved. Applied to all subsequent video analyses.');
    } catch (err) {
      setErrMsg(err.message || 'Failed to save settings.');
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="max-w-3xl space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-100 tracking-tight">System Settings</h1>
        <p className="text-sm text-slate-400 mt-1">
          Configure YOLO confidence, sampling frame rate, near-miss risk thresholds, and active inference pipeline
        </p>
      </div>

      <form
        onSubmit={handleSubmit}
        className="bg-[#0e141f] border border-slate-800/80 rounded-xl p-6 space-y-6"
      >
        {/* YOLO Confidence */}
        <div>
          <div className="flex justify-between text-sm mb-1.5">
            <label className="font-medium text-slate-200">YOLO Detection Confidence Threshold</label>
            <span className="font-mono text-blue-400">{form.confidence_threshold}</span>
          </div>
          <input
            type="range"
            min="0.1"
            max="0.9"
            step="0.05"
            value={form.confidence_threshold}
            onChange={(e) => setForm({ ...form, confidence_threshold: parseFloat(e.target.value) })}
            className="w-full accent-blue-500"
          />
          <p className="text-xs text-slate-400 mt-1">
            Lower values detect distant vehicles/pedestrians; higher values reduce false positives.
          </p>
        </div>

        {/* Processing Frame Rate */}
        <div>
          <div className="flex justify-between text-sm mb-1.5">
            <label className="font-medium text-slate-200">Video Processing Frame Rate (FPS)</label>
            <span className="font-mono text-blue-400">{form.processing_fps} fps</span>
          </div>
          <input
            type="range"
            min="2"
            max="30"
            step="1"
            value={form.processing_fps}
            onChange={(e) => setForm({ ...form, processing_fps: parseFloat(e.target.value) })}
            className="w-full accent-blue-500"
          />
          <p className="text-xs text-slate-400 mt-1">
            Higher FPS captures finer trajectory motion at the cost of higher CPU/GPU processing latency.
          </p>
        </div>

        {/* Risk Detection Thresholds */}
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-5 pt-2 border-t border-slate-800">
          <div>
            <div className="flex justify-between text-sm mb-1.5">
              <label className="font-medium text-amber-300">WARNING Score Threshold</label>
              <span className="font-mono text-amber-400">{form.warning_risk_threshold}</span>
            </div>
            <input
              type="range"
              min="0.2"
              max="0.75"
              step="0.05"
              value={form.warning_risk_threshold}
              onChange={(e) => setForm({ ...form, warning_risk_threshold: parseFloat(e.target.value) })}
              className="w-full accent-amber-500"
            />
          </div>

          <div>
            <div className="flex justify-between text-sm mb-1.5">
              <label className="font-medium text-red-400">HIGH RISK Score Threshold</label>
              <span className="font-mono text-red-400">{form.high_risk_threshold}</span>
            </div>
            <input
              type="range"
              min="0.4"
              max="0.95"
              step="0.05"
              value={form.high_risk_threshold}
              onChange={(e) => setForm({ ...form, high_risk_threshold: parseFloat(e.target.value) })}
              className="w-full accent-red-500"
            />
          </div>
        </div>

        {/* TTC Thresholds */}
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-5">
          <div>
            <div className="flex justify-between text-sm mb-1.5">
              <label className="font-medium text-slate-200">TTC Warning Threshold (s)</label>
              <span className="font-mono text-amber-400">{form.ttc_warning_seconds}s</span>
            </div>
            <input
              type="range"
              min="1.5"
              max="8.0"
              step="0.5"
              value={form.ttc_warning_seconds}
              onChange={(e) => setForm({ ...form, ttc_warning_seconds: parseFloat(e.target.value) })}
              className="w-full accent-amber-500"
            />
          </div>

          <div>
            <div className="flex justify-between text-sm mb-1.5">
              <label className="font-medium text-slate-200">TTC High-Risk Threshold (s)</label>
              <span className="font-mono text-red-400">{form.ttc_high_risk_seconds}s</span>
            </div>
            <input
              type="range"
              min="0.4"
              max="3.0"
              step="0.2"
              value={form.ttc_high_risk_seconds}
              onChange={(e) => setForm({ ...form, ttc_high_risk_seconds: parseFloat(e.target.value) })}
              className="w-full accent-red-500"
            />
          </div>
        </div>

        {/* Model Selection */}
        <div className="pt-2 border-t border-slate-800">
          <label className="flex items-center gap-2 text-sm font-medium text-slate-200 mb-3">
            <Sliders className="w-4 h-4 text-blue-400" />
            Model Pipeline Selection
          </label>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            {[
              { id: 'both', title: 'Compare Both', desc: 'Run Model A + Model B' },
              { id: 'cnn', title: 'Model A Only', desc: 'Frame-Based CNN' },
              { id: 'cnn_lstm', title: 'Model B Only', desc: 'Temporal CNN-LSTM' },
            ].map((opt) => (
              <button
                type="button"
                key={opt.id}
                onClick={() => setForm({ ...form, selected_model: opt.id })}
                className={`p-3 rounded-lg border text-left transition-colors ${
                  form.selected_model === opt.id
                    ? 'bg-blue-600/20 border-blue-500 text-blue-200'
                    : 'bg-[#0b0f17] border-slate-800 text-slate-300 hover:border-slate-700'
                }`}
              >
                <p className="text-sm font-semibold">{opt.title}</p>
                <p className="text-xs text-slate-400 mt-0.5">{opt.desc}</p>
              </button>
            ))}
          </div>
        </div>

        {savedMsg && (
          <div className="flex items-center gap-2 text-xs text-emerald-400 bg-emerald-500/10 border border-emerald-500/30 rounded-lg p-3">
            <CheckCircle2 className="w-4 h-4" />
            <span>{savedMsg}</span>
          </div>
        )}
        {errMsg && (
          <div className="text-xs text-red-400 bg-red-500/10 border border-red-500/30 rounded-lg p-3">
            {errMsg}
          </div>
        )}

        <div className="flex justify-end">
          <button
            type="submit"
            disabled={saving}
            className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-sm font-semibold transition-colors"
          >
            <Save className="w-4 h-4" />
            {saving ? 'Saving...' : 'Save Configuration'}
          </button>
        </div>
      </form>
    </div>
  );
}
