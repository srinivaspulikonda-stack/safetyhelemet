import {
  AlertTriangle,
  CreditCard,
  Download,
  Film,
  HardHat,
  Loader2,
  ShieldAlert,
  ShieldCheck,
  Trash2,
  UploadCloud,
  Users,
  Video,
} from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { AuthVideo } from '../components/common/AuthVideo';
import { ModelStatusBanner } from '../components/common/ModelStatusBanner';
import { StatCard } from '../components/common/StatCard';
import { StatusBadge } from '../components/common/StatusBadge';
import { Toast } from '../components/common/Toast';
import { useModelStatus } from '../hooks/useModelStatus';
import { downloadProtectedFile, extractApiError } from '../services/api';
import { detectionService } from '../services/detectionService';
import { playViolationBeep, unlockAlertAudio } from '../utils/sound';

const ALLOWED_EXTS = ['mp4', 'avi', 'mov'];

export function VideoDetectionPage() {
  const modelState = useModelStatus();
  const fileInputRef = useRef(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState('');
  const [frameSkip, setFrameSkip] = useState(2);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [processing, setProcessing] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [toast, setToast] = useState(null);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const handleFileChosen = (file) => {
    setError('');
    setResult(null);
    setUploadProgress(0);
    if (!file) return;

    const ext = file.name.split('.').pop()?.toLowerCase() || '';
    if (!ALLOWED_EXTS.includes(ext)) {
      setError('Please upload an MP4, AVI, or MOV video file.');
      return;
    }
    if (file.size > 150 * 1024 * 1024) {
      setError('Video exceeds the 150 MB size limit.');
      return;
    }

    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
  };

  const handleReset = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(null);
    setPreviewUrl('');
    setResult(null);
    setError('');
    setUploadProgress(0);
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  const handleProcess = async () => {
    if (!selectedFile) return;
    unlockAlertAudio();
    setProcessing(true);
    setError('');
    setResult(null);
    setUploadProgress(0);

    try {
      const data = await detectionService.detectVideo(selectedFile, frameSkip, (event) => {
        if (event.total) {
          setUploadProgress(Math.round((event.loaded / event.total) * 100));
        }
      });
      setResult(data);
      window.dispatchEvent(new Event('shdms:alerts-updated'));
      if (data.no_helmet_count > 0) {
        playViolationBeep({ cooldownMs: 500 });
      }
      setToast({
        type: data.no_helmet_count > 0 ? 'error' : 'success',
        message:
          data.no_helmet_count > 0
            ? `Video processed: ${data.alerts_created} safety alert(s) recorded.`
            : 'Video processed successfully with full helmet compliance.',
      });
    } catch (err) {
      setError(extractApiError(err, 'Video processing failed.'));
    } finally {
      setProcessing(false);
    }
  };

  const handleDownload = async () => {
    if (!result?.processed_video_url) return;
    try {
      await downloadProtectedFile(
        result.processed_video_url,
        result.processed_filename || `helmet_video_${result.id}.mp4`
      );
    } catch (err) {
      setError(extractApiError(err, 'Failed to download processed video.'));
    }
  };

  return (
    <div className="space-y-6">
      <ModelStatusBanner
        status={modelState.status}
        loading={modelState.loading}
        onRefresh={modelState.refresh}
      />

      <div className="bg-white rounded-xl border border-slate-200 p-6 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div>
            <h2 className="text-base font-bold text-slate-900">Upload Site Video for Analysis</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Accepted formats: MP4, AVI, MOV (max 150 MB). Streams frame-by-frame with OpenCV &
              transcodes output to browser-ready H.264 MP4.
            </p>
          </div>
          {selectedFile && (
            <button
              type="button"
              onClick={handleReset}
              disabled={processing}
              className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-600 hover:text-red-600 px-3 py-1.5 rounded-lg border border-slate-200 hover:border-red-200 cursor-pointer"
            >
              <Trash2 className="h-3.5 w-3.5" />
              Clear
            </button>
          )}
        </div>

        <div
          onClick={() => fileInputRef.current?.click()}
          className="border-2 border-dashed border-slate-300 bg-slate-50 hover:border-orange-400 hover:bg-orange-50/40 rounded-xl p-8 text-center transition-colors cursor-pointer"
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".mp4,.avi,.mov,video/mp4,video/x-msvideo,video/quicktime"
            onChange={(e) => handleFileChosen(e.target.files?.[0])}
            className="hidden"
          />
          <UploadCloud className="h-10 w-10 text-orange-500 mx-auto mb-3" />
          <p className="text-sm font-semibold text-slate-800">
            {selectedFile ? selectedFile.name : 'Click to select a video file (MP4, AVI, MOV)'}
          </p>
          <p className="text-xs text-slate-500 mt-1">
            {selectedFile
              ? `${(selectedFile.size / (1024 * 1024)).toFixed(2)} MB • Ready to process`
              : 'Workers are tracked across frames to reduce duplicate counts and alert spam.'}
          </p>
        </div>

        <div className="mt-5 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <label htmlFor="frame-skip" className="text-xs font-semibold text-slate-600">
              Inference Stride (Frame Skip):
            </label>
            <select
              id="frame-skip"
              value={frameSkip}
              onChange={(e) => setFrameSkip(Number(e.target.value))}
              disabled={processing}
              className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-800 focus:outline-none focus:ring-2 focus:ring-orange-500"
            >
              <option value={1}>Every frame (Highest accuracy, slower)</option>
              <option value={2}>Every 2nd frame (Balanced)</option>
              <option value={3}>Every 3rd frame (Faster on CPU)</option>
              <option value={5}>Every 5th frame (Fastest)</option>
            </select>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={handleProcess}
              disabled={!selectedFile || processing || !modelState.status?.model_configured}
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-orange-500 hover:bg-orange-600 disabled:bg-slate-300 disabled:text-slate-500 text-white text-sm font-bold shadow-sm transition-colors cursor-pointer disabled:cursor-not-allowed"
            >
              {processing ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  {uploadProgress < 100 ? `Uploading ${uploadProgress}%...` : 'Processing Frames...'}
                </>
              ) : (
                <>
                  <Film className="h-4 w-4" />
                  Process Video
                </>
              )}
            </button>

            {result && (
              <button
                type="button"
                onClick={handleDownload}
                className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-slate-900 hover:bg-slate-800 text-white text-sm font-semibold transition-colors cursor-pointer"
              >
                <Download className="h-4 w-4" />
                Download Processed Video
              </button>
            )}
          </div>
        </div>

        {processing && (
          <div className="mt-4">
            <div className="h-2 w-full bg-slate-200 rounded-full overflow-hidden">
              <div
                className={`h-full bg-orange-500 transition-all duration-300 ${
                  uploadProgress >= 100 ? 'animate-pulse' : ''
                }`}
                style={{ width: `${Math.max(10, uploadProgress)}%` }}
              />
            </div>
            <p className="text-xs text-slate-500 mt-1.5">
              {uploadProgress < 100
                ? `Uploading video to server (${uploadProgress}%)...`
                : 'Running OpenCV frame extraction, YOLOv8 detection, IoU tracking, and H.264 encoding...'}
            </p>
          </div>
        )}

        {error && (
          <div className="mt-4 rounded-xl border border-red-200 bg-red-50 px-4 py-3 flex items-start gap-2.5 text-sm text-red-800">
            <AlertTriangle className="h-5 w-5 text-red-600 shrink-0 mt-0.5" />
            <span>{error}</span>
          </div>
        )}
      </div>

      {/* Video Previews */}
      {(previewUrl || result) && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="bg-white rounded-xl border border-slate-200 p-4 shadow-sm">
            <h3 className="text-sm font-bold text-slate-900 flex items-center gap-2 mb-3">
              <Video className="h-4 w-4 text-slate-500" />
              Original Uploaded Video
            </h3>
            <div className="aspect-video bg-slate-950 rounded-lg overflow-hidden">
              {previewUrl && <video src={previewUrl} controls playsInline className="w-full h-full" />}
            </div>
          </div>

          <div className="bg-white rounded-xl border border-slate-200 p-4 shadow-sm">
            <div className="flex items-center justify-between mb-3">
              <h3 className="text-sm font-bold text-slate-900 flex items-center gap-2">
                <Film className="h-4 w-4 text-orange-500" />
                Processed Video (YOLOv8 Bounding Boxes)
              </h3>
              {result && <StatusBadge value={result.violation_status} />}
            </div>
            <div className="aspect-video bg-slate-950 rounded-lg overflow-hidden">
              {result ? (
                <AuthVideo src={result.processed_video_url} className="w-full h-full" />
              ) : (
                <div className="w-full h-full flex items-center justify-center text-xs text-slate-400 px-4 text-center">
                  {processing
                    ? 'Processing video frames...'
                    : 'Processed annotated video will appear here.'}
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* Results Statistics */}
      {result && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-7 gap-4">
            <StatCard
              title="Tracked Workers"
              value={result.total_workers}
              subtitle={`Peak in frame: ${result.peak_workers_in_frame}`}
              icon={Users}
              accent="navy"
            />
            <StatCard
              title="Helmet Workers"
              value={result.helmet_count}
              subtitle={`${result.helmet_frame_detections} frame hits`}
              icon={HardHat}
              accent="green"
            />
            <StatCard
              title="No-Helmet Workers"
              value={result.no_helmet_count}
              subtitle={`${result.no_helmet_frame_detections} frame hits`}
              icon={ShieldAlert}
              accent="red"
            />
            <StatCard
              title="Uncertain Workers"
              value={result.uncertain_count || 0}
              subtitle={`${result.uncertain_frame_detections || 0} frame hits`}
              icon={AlertTriangle}
              accent="amber"
            />
            <StatCard
              title="Compliance"
              value={`${Number(result.compliance_percentage).toFixed(1)}%`}
              subtitle={`Avg conf: ${Number(result.average_confidence).toFixed(1)}%`}
              icon={ShieldCheck}
              accent={result.no_helmet_count > 0 || (result.uncertain_count || 0) > 0 ? 'amber' : 'green'}
            />
            <StatCard
              title="Alerts Created"
              value={result.alerts_created}
              subtitle={`${result.frames_processed}/${result.total_frames} frames • ${result.duration_seconds}s`}
              icon={AlertTriangle}
              accent="orange"
            />
            <StatCard
              title="Plates Captured"
              value={result.vehicles_captured || 0}
              subtitle="Saved for fine filing"
              icon={CreditCard}
              accent="navy"
            />
          </div>
        </div>
      )}

      <Toast message={toast?.message} type={toast?.type} onClose={() => setToast(null)} />
    </div>
  );
}
