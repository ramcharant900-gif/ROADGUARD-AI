import React, { useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  Download,
  FileVideo,
  Loader2,
  Play,
  Trash2,
  Upload,
} from 'lucide-react';
import { RiskBadge } from '../components/Badges';
import { STATIC_DEMO } from '../api';

export default function VideoAnalysisPage({
  analyses,
  activeAnalysis,
  onSelectAnalysis,
  onUploadComplete,
  onDeleteAnalysis,
  settings,
  uploadFn,
}) {
  const [selectedFile, setSelectedFile] = useState(null);
  const [localPreviewUrl, setLocalPreviewUrl] = useState(null);
  const [gtJson, setGtJson] = useState('');
  const [showGtInput, setShowGtInput] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  const [error, setError] = useState(null);

  const handleFileChange = (e) => {
    const file = e.target.files?.[0];
    setError(null);
    if (!file) return;
    const ext = file.name.split('.').pop()?.toLowerCase();
    if (!['mp4', 'avi', 'mov'].includes(ext)) {
      setError(`Unsupported file extension '.${ext}'. Please upload an MP4, AVI, or MOV file.`);
      return;
    }
    setSelectedFile(file);
    if (localPreviewUrl) URL.revokeObjectURL(localPreviewUrl);
    setLocalPreviewUrl(URL.createObjectURL(file));
  };

  const handleRunAnalysis = async () => {
    if (!selectedFile) {
      setError('Please select an MP4, AVI, or MOV video file first.');
      return;
    }
    setIsProcessing(true);
    setError(null);
    try {
      const result = await uploadFn(selectedFile, gtJson);
      onUploadComplete(result);
    } catch (err) {
      setError(err.message || 'Video processing failed.');
    } finally {
      setIsProcessing(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-slate-100 tracking-tight">Video Analysis</h1>
          <p className="text-sm text-slate-400 mt-1">
            Upload MP4, AVI, or MOV footage for real YOLOv8 object detection, tracking IDs, and risk overlay rendering
          </p>
        </div>
        {settings && (
          <div className="text-xs text-slate-400 bg-[#0e141f] border border-slate-800 rounded-lg px-3 py-2 font-mono">
            Conf: {settings.confidence_threshold} · FPS: {settings.processing_fps} · Mode: {settings.selected_model.toUpperCase()}
          </div>
        )}
      </div>

      {/* Upload & Run Card */}
      <div className="bg-[#0e141f] border border-slate-800/80 rounded-xl p-5 space-y-4">
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-5 items-center">
          <label className="lg:col-span-2 flex flex-col items-center justify-center border-2 border-dashed border-slate-700 hover:border-blue-500/70 rounded-xl p-6 cursor-pointer bg-[#0b0f17] transition-colors">
            <Upload className="w-8 h-8 text-blue-400 mb-2" />
            <span className="text-sm font-medium text-slate-200">
              {selectedFile ? selectedFile.name : 'Click to select MP4, AVI, or MOV traffic video'}
            </span>
            <span className="text-xs text-slate-400 mt-1">
              {selectedFile
                ? `${(selectedFile.size / (1024 * 1024)).toFixed(2)} MB ready for inference`
                : 'Detects cars, buses, trucks, motorcycles & pedestrians'}
            </span>
            <input
              type="file"
              accept=".mp4,.avi,.mov,video/mp4,video/x-msvideo,video/quicktime"
              className="hidden"
              onChange={handleFileChange}
            />
          </label>

          <div className="flex flex-col gap-3">
            <button
              onClick={handleRunAnalysis}
              disabled={isProcessing || !selectedFile}
              className="w-full inline-flex items-center justify-center gap-2 px-4 py-3 rounded-lg bg-blue-600 hover:bg-blue-500 disabled:bg-slate-800 disabled:text-slate-500 text-white font-semibold text-sm transition-colors"
            >
              {isProcessing ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" />
                  Running YOLO + CNN-LSTM...
                </>
              ) : (
                <>
                  <Play className="w-4 h-4" />
                  Process Video
                </>
              )}
            </button>

            <button
              type="button"
              onClick={() => setShowGtInput((v) => !v)}
              className="text-xs text-slate-400 hover:text-blue-400 text-left underline underline-offset-4"
            >
              {showGtInput ? 'Hide optional ground-truth labels' : '+ Optional: Attach ground-truth event JSON (for Precision/Recall/F1)'}
            </button>
          </div>
        </div>

        {showGtInput && (
          <div className="pt-2">
            <label className="block text-xs font-medium text-slate-300 mb-1.5">
              Optional Ground-Truth Intervals JSON (used strictly to evaluate Precision, Recall &amp; F1)
            </label>
            <textarea
              rows={3}
              value={gtJson}
              onChange={(e) => setGtJson(e.target.value)}
              placeholder='[{"start_sec": 2.0, "end_sec": 4.2, "label": "near_miss", "description": "Sudden lane cut-in"}]'
              className="w-full bg-[#07090d] border border-slate-700 rounded-lg p-3 text-xs font-mono text-slate-200 focus:outline-none focus:border-blue-500"
            />
          </div>
        )}

        {error && (
          <div className="flex items-start gap-2.5 p-3.5 rounded-lg bg-red-500/10 border border-red-500/30 text-red-300 text-sm">
            <AlertCircle className="w-4 h-4 mt-0.5 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {localPreviewUrl && !activeAnalysis && (
          <div className="pt-2">
            <p className="text-xs font-medium text-slate-400 mb-2">Selected Video Preview</p>
            <video
              src={localPreviewUrl}
              controls
              className="w-full max-h-80 rounded-lg bg-black border border-slate-800"
            />
          </div>
        )}
      </div>

      {/* Run selector */}
      {analyses.length > 0 && (
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-medium text-slate-400 mr-1">Processed Videos:</span>
          {analyses.map((a) => (
            <div
              key={a.analysis_id}
              className={`inline-flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs border cursor-pointer transition-colors ${
                activeAnalysis?.analysis_id === a.analysis_id
                  ? 'bg-blue-600/20 border-blue-500 text-blue-300'
                  : 'bg-[#0e141f] border-slate-800 text-slate-300 hover:border-slate-700'
              }`}
            >
              <button
                onClick={() => onSelectAnalysis(a.analysis_id)}
                className="inline-flex items-center gap-1.5"
              >
                <FileVideo className="w-3.5 h-3.5" />
                <span>{a.filename}</span>
              </button>
              <button
                onClick={() => onDeleteAnalysis(a.analysis_id)}
                title="Delete analysis"
                className="text-slate-500 hover:text-red-400"
              >
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            </div>
          ))}
        </div>
      )}

      {/* Active Result Viewer */}
      {activeAnalysis && (
        <div className="space-y-6">
          <div className="bg-[#0e141f] border border-slate-800/80 rounded-xl p-5">
            <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-800">
              <div className="flex items-center gap-3">
                <CheckCircle2 className="w-5 h-5 text-emerald-400" />
                <div>
                  <h2 className="text-base font-semibold text-slate-100">{activeAnalysis.filename}</h2>
                  <p className="text-xs text-slate-400 font-mono">
                    {activeAnalysis.video_metadata.width}x{activeAnalysis.video_metadata.height} ·{' '}
                    {activeAnalysis.video_metadata.analyzed_frames} frames analyzed @{' '}
                    {activeAnalysis.video_metadata.analyzed_fps} fps · Total{' '}
                    {activeAnalysis.latency_breakdown.total_pipeline_ms} ms
                  </p>
                </div>
              </div>

              <div className="flex items-center gap-3">
                <RiskBadge level={activeAnalysis.overall_risk_level} />
                {activeAnalysis.processed_video_url && (
                  <a
                    href={STATIC_DEMO ? activeAnalysis.processed_video_url : `${activeAnalysis.processed_video_url}?download=1`}
                    download
                    className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold transition-colors"
                  >
                    <Download className="w-3.5 h-3.5" />
                    Download Processed Video
                  </a>
                )}
              </div>
            </div>

            {/* Side-by-side Original vs Processed Video */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-5 mt-5">
              <div>
                <p className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
                  Original Uploaded Video
                </p>
                {activeAnalysis.original_video_url ? (
                  <video
                    key={activeAnalysis.original_video_url}
                    src={activeAnalysis.original_video_url}
                    controls
                    className="w-full rounded-lg bg-black border border-slate-800 aspect-video"
                  />
                ) : (
                  <div className="w-full rounded-lg bg-black border border-slate-800 aspect-video flex items-center justify-center text-xs text-slate-500 p-4 text-center">
                    The original upload is not published with this demo.
                  </div>
                )}
              </div>
              <div>
                <p className="text-xs font-semibold uppercase tracking-wider text-blue-400 mb-2">
                  Processed Output (YOLO Bounding Boxes + Tracking IDs + Risk Overlays)
                </p>
                <video
                  key={activeAnalysis.processed_video_url}
                  src={activeAnalysis.processed_video_url}
                  controls
                  className="w-full rounded-lg bg-black border border-blue-500/30 aspect-video"
                />
              </div>
            </div>

            {/* Object Class Breakdown */}
            <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-6 gap-3 mt-5 pt-5 border-t border-slate-800/80">
              <div className="bg-[#0b0f17] border border-slate-800 rounded-lg p-3">
                <p className="text-[11px] text-slate-400 uppercase">Unique IDs</p>
                <p className="text-lg font-mono font-bold text-slate-100">
                  {activeAnalysis.total_unique_objects}
                </p>
              </div>
              {Object.entries(activeAnalysis.class_counts).map(([cls, count]) => (
                <div key={cls} className="bg-[#0b0f17] border border-slate-800 rounded-lg p-3">
                  <p className="text-[11px] text-slate-400 uppercase">{cls}</p>
                  <p className="text-lg font-mono font-bold text-blue-400">{count}</p>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
