import React, { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  BarChart3,
  GitCompare,
  LayoutDashboard,
  Settings,
  Shield,
  Video,
} from 'lucide-react';
import {
  deleteAnalysis,
  fetchAnalyses,
  fetchDashboard,
  fetchHealth,
  fetchSettings,
  saveSettings,
  submitGroundTruthEvaluation,
  uploadVideo,
  STATIC_DEMO,
} from './api';
import DashboardPage from './pages/DashboardPage';
import VideoAnalysisPage from './pages/VideoAnalysisPage';
import NearMissPage from './pages/NearMissPage';
import ComparisonPage from './pages/ComparisonPage';
import AnalyticsPage from './pages/AnalyticsPage';
import SettingsPage from './pages/SettingsPage';

const NAV_ITEMS = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { id: 'video-analysis', label: 'Video Analysis', icon: Video },
  { id: 'near-miss', label: 'Near-Miss Detection', icon: AlertTriangle },
  { id: 'comparison', label: 'CNN vs CNN-LSTM', icon: GitCompare },
  { id: 'analytics', label: 'Analytics', icon: BarChart3 },
  { id: 'settings', label: 'Settings', icon: Settings },
];

export default function App() {
  const [page, setPage] = useState('dashboard');
  const [health, setHealth] = useState(null);
  const [dashboard, setDashboard] = useState(null);
  const [settings, setSettings] = useState(null);
  const [analyses, setAnalyses] = useState([]);
  const [activeId, setActiveId] = useState(null);
  const [backendError, setBackendError] = useState(null);

  const loadAll = useCallback(async () => {
    try {
      setBackendError(null);
      const [h, d, s, list] = await Promise.all([
        fetchHealth(),
        fetchDashboard(),
        fetchSettings(),
        fetchAnalyses(),
      ]);
      setHealth(h);
      setDashboard(d);
      setSettings(s);
      setAnalyses(list);
      if (list.length > 0) {
        setActiveId((prev) => (prev && list.some((a) => a.analysis_id === prev) ? prev : list[0].analysis_id));
      } else {
        setActiveId(null);
      }
    } catch (err) {
      setBackendError(err.message || 'Could not reach ROADGUARD AI FastAPI backend.');
    }
  }, []);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  const activeAnalysis = analyses.find((a) => a.analysis_id === activeId) || analyses[0] || null;

  const handleUploadComplete = async (result) => {
    setAnalyses((prev) => [result, ...prev.filter((a) => a.analysis_id !== result.analysis_id)]);
    setActiveId(result.analysis_id);
    const [d, h] = await Promise.all([fetchDashboard(), fetchHealth()]);
    setDashboard(d);
    setHealth(h);
  };

  const handleDeleteAnalysis = async (id) => {
    await deleteAnalysis(id);
    await loadAll();
  };

  const handleSaveSettings = async (next) => {
    const updated = await saveSettings(next);
    setSettings(updated);
  };

  const handleEvaluateGroundTruth = async (id, gtEvents) => {
    const updated = await submitGroundTruthEvaluation(id, gtEvents);
    setAnalyses((prev) => prev.map((a) => (a.analysis_id === id ? updated : a)));
  };

  return (
    <div className="min-h-screen bg-[#07090d] text-slate-100 flex flex-col lg:flex-row">
      {/* Sidebar */}
      <aside className="w-full lg:w-64 bg-[#0b0f17] border-b lg:border-b-0 lg:border-r border-slate-800/80 flex flex-col shrink-0">
        <div className="p-5 border-b border-slate-800/80 flex items-center gap-3">
          <div className="w-9 h-9 rounded-lg bg-blue-600/20 border border-blue-500/40 flex items-center justify-center text-blue-400">
            <Shield className="w-5 h-5" />
          </div>
          <div>
            <p className="text-sm font-bold tracking-wide text-slate-100">ROADGUARD AI</p>
            <p className="text-[11px] text-slate-400">Traffic Safety &amp; Near-Miss</p>
          </div>
        </div>

        <nav className="p-3 flex lg:flex-col gap-1 overflow-x-auto">
          {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
            const active = page === id;
            return (
              <button
                key={id}
                onClick={() => setPage(id)}
                className={`flex items-center gap-3 px-3.5 py-2.5 rounded-lg text-sm font-medium whitespace-nowrap transition-colors ${
                  active
                    ? 'bg-blue-600/15 text-blue-300 border border-blue-500/30'
                    : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/40 border border-transparent'
                }`}
              >
                <Icon className={`w-4 h-4 ${active ? 'text-blue-400' : 'text-slate-500'}`} />
                <span>{label}</span>
              </button>
            );
          })}
        </nav>

        <div className="mt-auto p-4 border-t border-slate-800/80 hidden lg:block">
          <div className="bg-[#0e141f] border border-slate-800 rounded-lg p-3 space-y-1.5 text-xs">
            <div className="flex items-center justify-between">
              <span className="text-slate-400 flex items-center gap-1.5">
                <Activity className="w-3.5 h-3.5 text-emerald-400" />
                Backend API
              </span>
              {STATIC_DEMO ? (
                <span className="text-amber-400 font-mono">STATIC DEMO</span>
              ) : (
                <span className={health ? 'text-emerald-400 font-mono' : 'text-red-400 font-mono'}>
                  {health ? 'ONLINE' : 'OFFLINE'}
                </span>
              )}
            </div>
            {health && !STATIC_DEMO && (
              <>
                <div className="flex justify-between text-[11px] text-slate-400">
                  <span>Compute</span>
                  <span className="font-mono text-slate-300 uppercase">{health.device}</span>
                </div>
                <div className="flex justify-between text-[11px] text-slate-400">
                  <span>FFmpeg H.264</span>
                  <span className="font-mono text-slate-300">
                    {health.ffmpeg_available ? 'READY' : 'MISSING'}
                  </span>
                </div>
              </>
            )}
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 min-w-0 p-5 md:p-8 overflow-y-auto">
        {STATIC_DEMO && (
          <div className="mb-6 p-4 rounded-xl bg-amber-500/10 border border-amber-500/30 text-amber-200 text-sm">
            <strong className="font-semibold">Static demo.</strong> This page shows saved results from a real run of
            the YOLOv8 + CNN / CNN-LSTM pipeline on one traffic clip. Analyzing new video needs the Python backend,
            which GitHub Pages cannot host; see the project README to run it locally.
          </div>
        )}

        {backendError && (
          <div className="mb-6 p-4 rounded-xl bg-red-500/10 border border-red-500/30 text-red-300 text-sm flex items-center justify-between">
            <span>Backend connection error: {backendError}</span>
            <button
              onClick={loadAll}
              className="px-3 py-1 rounded bg-red-500/20 hover:bg-red-500/30 text-xs font-semibold"
            >
              Retry
            </button>
          </div>
        )}

        {page === 'dashboard' && (
          <DashboardPage
            dashboard={dashboard}
            analyses={analyses}
            onNavigate={setPage}
            onSelectAnalysis={setActiveId}
          />
        )}
        {page === 'video-analysis' && (
          <VideoAnalysisPage
            analyses={analyses}
            activeAnalysis={activeAnalysis}
            onSelectAnalysis={setActiveId}
            onUploadComplete={handleUploadComplete}
            onDeleteAnalysis={handleDeleteAnalysis}
            settings={settings}
            uploadFn={uploadVideo}
          />
        )}
        {page === 'near-miss' && (
          <NearMissPage
            activeAnalysis={activeAnalysis}
            analyses={analyses}
            onSelectAnalysis={setActiveId}
            onNavigate={setPage}
          />
        )}
        {page === 'comparison' && (
          <ComparisonPage
            activeAnalysis={activeAnalysis}
            analyses={analyses}
            onSelectAnalysis={setActiveId}
            onNavigate={setPage}
          />
        )}
        {page === 'analytics' && (
          <AnalyticsPage
            activeAnalysis={activeAnalysis}
            analyses={analyses}
            onSelectAnalysis={setActiveId}
            onEvaluateGroundTruth={handleEvaluateGroundTruth}
            onNavigate={setPage}
          />
        )}
        {page === 'settings' && (
          <SettingsPage settings={settings} onSaveSettings={handleSaveSettings} />
        )}
      </main>
    </div>
  );
}
