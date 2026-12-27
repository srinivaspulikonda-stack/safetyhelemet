import {
  AlertTriangle,
  ArrowRight,
  BellRing,
  Camera,
  CameraOff,
  CreditCard,
  Download,
  HardHat,
  Monitor,
  Play,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Square,
  Trash2,
  Users,
  Volume2,
  VolumeX,
  X,
} from 'lucide-react';
import { useCallback, useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { AuthImage } from '../components/common/AuthImage';
import { ConfirmModal } from '../components/common/ConfirmModal';
import { EmptyState } from '../components/common/EmptyState';
import { ModelStatusBanner } from '../components/common/ModelStatusBanner';
import { StatCard } from '../components/common/StatCard';
import { StatusBadge } from '../components/common/StatusBadge';
import { Toast } from '../components/common/Toast';
import { useModelStatus } from '../hooks/useModelStatus';
import { alertService } from '../services/alertService';
import { extractApiError, formatDateTime } from '../services/api';
import { detectionService } from '../services/detectionService';
import { vehicleService } from '../services/vehicleService';
import {
  isAlertSoundEnabled,
  playViolationBeep,
  setAlertSoundEnabled,
  unlockAlertAudio,
} from '../utils/sound';

function generateSessionId() {
  if (typeof crypto !== 'undefined' && crypto.randomUUID) {
    return crypto.randomUUID();
  }
  return `live_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
}

/** Compute rendered video rectangle inside an object-contain <video> element. */
function getContainedVideoRect(videoEl) {
  const elemW = videoEl.clientWidth;
  const elemH = videoEl.clientHeight;
  const vidW = videoEl.videoWidth;
  const vidH = videoEl.videoHeight;
  if (!elemW || !elemH || !vidW || !vidH) {
    return { x: 0, y: 0, width: elemW, height: elemH };
  }
  const elemRatio = elemW / elemH;
  const vidRatio = vidW / vidH;
  let width = elemW;
  let height = elemH;
  let x = 0;
  let y = 0;

  if (vidRatio > elemRatio) {
    height = elemW / vidRatio;
    y = (elemH - height) / 2;
  } else {
    width = elemH * vidRatio;
    x = (elemW - width) / 2;
  }
  return { x, y, width, height };
}

export function LiveCameraPage() {
  const modelState = useModelStatus();
  const modelConfiguredRef = useRef(false);
  const videoRef = useRef(null);
  const overlayCanvasRef = useRef(null);
  const captureCanvasRef = useRef(null);
  const streamRef = useRef(null);
  const timerRef = useRef(null);
  const inFlightRef = useRef(false);
  const abortRef = useRef(null);
  const activeRef = useRef(false);
  const sessionIdRef = useRef('');

  const [cameraActive, setCameraActive] = useState(false);
  const [sourceMode, setSourceMode] = useState('webcam'); // 'webcam' | 'screen'
  const [starting, setStarting] = useState(false);
  const [cameraStatus, setCameraStatus] = useState('Detection stopped');
  const [cameraId, setCameraId] = useState('cam-1');
  const cameraIdRef = useRef('cam-1');
  const fpsTimestampsRef = useRef([]);
  const [activeTracks, setActiveTracks] = useState([]);
  const [devices, setDevices] = useState([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState('');
  const [intervalMs, setIntervalMs] = useState(400);
  const [soundEnabled, setSoundEnabled] = useState(() => isAlertSoundEnabled());
  const soundEnabledRef = useRef(soundEnabled);

  useEffect(() => {
    soundEnabledRef.current = soundEnabled;
    setAlertSoundEnabled(soundEnabled);
  }, [soundEnabled]);

  useEffect(() => {
    cameraIdRef.current = cameraId.trim() || 'cam-1';
  }, [cameraId]);
  const [error, setError] = useState('');
  const [violations, setViolations] = useState([]);
  const [violationsLoading, setViolationsLoading] = useState(false);
  const [vehicleCaptures, setVehicleCaptures] = useState([]);
  const [vehiclesLoading, setVehiclesLoading] = useState(false);
  const [previewAlert, setPreviewAlert] = useState(null);
  const [deleteTarget, setDeleteTarget] = useState(null);
  const [clearModalOpen, setClearModalOpen] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [updatingId, setUpdatingId] = useState(null);
  const [toast, setToast] = useState(null);
  const [stats, setStats] = useState({
    total_workers: 0,
    helmet_count: 0,
    no_helmet_count: 0,
    uncertain_count: 0,
    vehicle_count: 0,
    compliance_percentage: 0,
    violation_status: 'No Workers Detected',
    warning_active: false,
    warning_message: '',
    cooldown_active: false,
    cooldown_remaining_seconds: 0,
    processing_ms: 0,
    fps: 0,
    tracker_type: 'bytetrack',
    frames_sent: 0,
    alerts_triggered: 0,
    vehicles_captured: 0,
  });

  useEffect(() => {
    modelConfiguredRef.current = Boolean(modelState.status?.model_configured);
    if (!cameraActive && !starting) {
      if (modelState.error) {
        setCameraStatus('Backend unavailable');
      } else if (modelState.status && !modelState.status.model_configured) {
        setCameraStatus('Model unavailable');
      }
    }
  }, [modelState.status, modelState.error, cameraActive, starting]);

  const refreshDevices = useCallback(async () => {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) {
      setDevices([]);
      return;
    }
    try {
      const list = await navigator.mediaDevices.enumerateDevices();
      const videoInputs = list.filter((d) => d.kind === 'videoinput');
      setDevices(videoInputs);
      if (videoInputs.length > 0) {
        setSelectedDeviceId((prev) =>
          videoInputs.some((d) => d.deviceId === prev) ? prev : videoInputs[0].deviceId
        );
      } else {
        setSelectedDeviceId('');
      }
    } catch {
      setDevices([]);
    }
  }, []);

  useEffect(() => {
    refreshDevices();
    if (navigator.mediaDevices?.addEventListener) {
      navigator.mediaDevices.addEventListener('devicechange', refreshDevices);
      return () => navigator.mediaDevices.removeEventListener('devicechange', refreshDevices);
    }
    return undefined;
  }, [refreshDevices]);

  const loadViolations = useCallback(async () => {
    setViolationsLoading(true);
    try {
      const res = await alertService.getAlerts({
        detection_type: 'Live Camera',
        page: 1,
        page_size: 20,
      });
      setViolations(res.items || []);
    } catch {
      // Leave existing list intact on transient errors
    } finally {
      setViolationsLoading(false);
    }
  }, []);

  const loadVehicleCaptures = useCallback(async () => {
    setVehiclesLoading(true);
    try {
      const res = await vehicleService.getVehicles({
        source_type: 'Live Camera',
        page: 1,
        page_size: 12,
      });
      setVehicleCaptures(res.items || []);
    } catch {
      // Leave existing captures intact on transient errors
    } finally {
      setVehiclesLoading(false);
    }
  }, []);

  useEffect(() => {
    loadViolations();
    loadVehicleCaptures();
  }, [loadViolations, loadVehicleCaptures]);

  const clearOverlay = useCallback(() => {
    const canvas = overlayCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (ctx) ctx.clearRect(0, 0, canvas.width, canvas.height);
  }, []);

  const drawBoxes = useCallback((detections, videoEl) => {
    const canvas = overlayCanvasRef.current;
    if (!canvas || !videoEl) return;

    const elemW = videoEl.clientWidth;
    const elemH = videoEl.clientHeight;
    if (elemW === 0 || elemH === 0) return;

    canvas.width = elemW;
    canvas.height = elemH;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, elemW, elemH);

    const rect = getContainedVideoRect(videoEl);

    // Draw GREEN (Helmet), RED (No Helmet), and YELLOW (Uncertain) boxes with worker track IDs
    (detections || []).forEach((det) => {
      if (det.label !== 'Helmet' && det.label !== 'No Helmet' && det.label !== 'Uncertain') return;
      const color =
        det.label === 'Helmet'
          ? '#22c55e'
          : det.label === 'No Helmet'
            ? '#ef4444'
            : '#eab308';
      const textColor = det.label === 'Uncertain' ? '#0f172a' : '#ffffff';
      const x1 = rect.x + det.nx1 * rect.width;
      const y1 = rect.y + det.ny1 * rect.height;
      const x2 = rect.x + det.nx2 * rect.width;
      const y2 = rect.y + det.ny2 * rect.height;
      const boxW = x2 - x1;
      const boxH = y2 - y1;
      if (boxW <= 1 || boxH <= 1) return;

      ctx.strokeStyle = color;
      ctx.lineWidth = 3;
      ctx.strokeRect(x1, y1, boxW, boxH);

      const idPrefix = det.track_id != null ? `#${det.track_id} ` : '';
      let labelText = `${det.label} ${(det.confidence * 100).toFixed(1)}%`;
      if (det.label === 'Uncertain') {
        if (det.conflict) {
          labelText = `Uncertain (conflict) ${(det.confidence * 100).toFixed(1)}%`;
        } else if (det.track_state === 'tentative') {
          labelText = 'Uncertain (confirming...)';
        }
      }
      const caption = `${idPrefix}${labelText}`;
      ctx.font = 'bold 12px Inter, system-ui, sans-serif';
      const textWidth = ctx.measureText(caption).width;
      const pillW = textWidth + 12;
      const pillH = 22;
      const pillY = y1 - pillH >= rect.y ? y1 - pillH : y1;

      ctx.fillStyle = color;
      ctx.fillRect(x1, pillY, Math.min(pillW, elemW - x1), pillH);
      ctx.fillStyle = textColor;
      ctx.fillText(caption, x1 + 6, pillY + 15);
    });
  }, []);

  const stopCamera = useCallback(() => {
    const prevSessionId = sessionIdRef.current;
    activeRef.current = false;
    if (timerRef.current) {
      clearTimeout(timerRef.current);
      timerRef.current = null;
    }
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    inFlightRef.current = false;

    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    fpsTimestampsRef.current = [];
    setActiveTracks([]);
    clearOverlay();
    setCameraActive(false);
    setStarting(false);
    setCameraStatus('Detection stopped');
    if (prevSessionId) {
      detectionService.resetLiveSession(prevSessionId).catch(() => {});
    }
  }, [clearOverlay]);

  useEffect(() => {
    return () => {
      stopCamera();
    };
  }, [stopCamera]);

  const scheduleNextFrame = useCallback(
    (delay) => {
      if (!activeRef.current) return;
      timerRef.current = setTimeout(() => {
        runFrameCycle();
      }, delay);
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [intervalMs]
  );

  const runFrameCycle = useCallback(async () => {
    if (!activeRef.current || inFlightRef.current) return;

    // Preview-only mode when trained weights are not configured: never fake detections
    if (!modelConfiguredRef.current) {
      clearOverlay();
      setActiveTracks([]);
      setCameraStatus('Model unavailable');
      scheduleNextFrame(1000);
      return;
    }

    const video = videoRef.current;
    const captureCanvas = captureCanvasRef.current;
    if (!video || !captureCanvas || video.readyState < 2 || video.videoWidth === 0) {
      scheduleNextFrame(250);
      return;
    }

    // Match default YOLO input size (640px) to cut HTTPS upload latency over internet
    const maxWidth = 640;
    const scale = video.videoWidth > maxWidth ? maxWidth / video.videoWidth : 1;
    captureCanvas.width = Math.round(video.videoWidth * scale);
    captureCanvas.height = Math.round(video.videoHeight * scale);
    const ctx = captureCanvas.getContext('2d');
    if (!ctx) {
      scheduleNextFrame(intervalMs);
      return;
    }
    ctx.drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);

    const blob = await new Promise((resolve) =>
      captureCanvas.toBlob(resolve, 'image/jpeg', 0.72)
    );
    if (!blob || !activeRef.current) {
      scheduleNextFrame(intervalMs);
      return;
    }

    inFlightRef.current = true;
    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const data = await detectionService.detectLiveFrame(
        blob,
        sessionIdRef.current,
        controller.signal,
        cameraIdRef.current
      );
      if (!activeRef.current) return;

      const nowMs = performance.now();
      const tsList = fpsTimestampsRef.current;
      tsList.push(nowMs);
      while (tsList.length > 15) tsList.shift();
      const rollingFps =
        tsList.length >= 2
          ? Number((((tsList.length - 1) * 1000) / Math.max(1, tsList[tsList.length - 1] - tsList[0])).toFixed(1))
          : Number(data.fps_estimate || 0);

      const dets = data.detections || [];
      drawBoxes(dets, video);
      setActiveTracks(dets);
      setCameraStatus('Detection running');

      // Only beep on confirmed No Helmet — never on Uncertain
      if (data.no_helmet_count > 0 && soundEnabledRef.current) {
        playViolationBeep({ cooldownMs: 2500 });
      }
      if (data.alert_created) {
        window.dispatchEvent(new Event('shdms:alerts-updated'));
        loadViolations();
        setToast({
          type: 'error',
          message: `No-Helmet violation captured and stored (Alert #${data.alert?.id}).`,
        });
      }
      if (data.vehicle_captured) {
        loadVehicleCaptures();
      }
      setError('');
      setStats((prev) => ({
        total_workers: data.total_workers,
        helmet_count: data.helmet_count,
        no_helmet_count: data.no_helmet_count,
        uncertain_count: data.uncertain_count || 0,
        vehicle_count: data.vehicle_count || 0,
        compliance_percentage: data.compliance_percentage,
        violation_status: data.violation_status,
        warning_active: data.warning_active,
        warning_message: data.warning_message || '',
        cooldown_active: data.cooldown_active,
        cooldown_remaining_seconds: data.cooldown_remaining_seconds || 0,
        processing_ms: data.processing_ms || 0,
        fps: rollingFps,
        tracker_type: data.tracker_type || 'bytetrack',
        frames_sent: prev.frames_sent + 1,
        alerts_triggered: prev.alerts_triggered + (data.alert_created ? 1 : 0),
        vehicles_captured: prev.vehicles_captured + (data.captured_vehicles?.length || 0),
      }));
    } catch (err) {
      if (err?.name !== 'CanceledError' && err?.code !== 'ERR_CANCELED') {
        const msg = extractApiError(err, 'Live frame processing error.');
        setError(msg);
        if (err?.response?.status === 503) {
          modelConfiguredRef.current = false;
          setCameraStatus('Model unavailable');
          modelState.refresh();
        } else if (!err?.response) {
          setCameraStatus('Backend unavailable');
        }
      }
    } finally {
      inFlightRef.current = false;
      abortRef.current = null;
      if (activeRef.current) {
        scheduleNextFrame(intervalMs);
      }
    }
  }, [clearOverlay, drawBoxes, intervalMs, loadVehicleCaptures, loadViolations, modelState, scheduleNextFrame]);

  const attachAndStartStream = useCallback(
    async (stream, mode) => {
      streamRef.current = stream;
      sessionIdRef.current = generateSessionId();
      setSourceMode(mode);

      // Stop gracefully if user hits browser's "Stop sharing" button
      stream.getVideoTracks().forEach((track) => {
        track.addEventListener('ended', () => {
          if (activeRef.current) stopCamera();
        });
      });

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }

      fpsTimestampsRef.current = [];
      setActiveTracks([]);
      setStats({
        total_workers: 0,
        helmet_count: 0,
        no_helmet_count: 0,
        uncertain_count: 0,
        vehicle_count: 0,
        compliance_percentage: 0,
        violation_status: 'No Workers Detected',
        warning_active: false,
        warning_message: '',
        cooldown_active: false,
        cooldown_remaining_seconds: 0,
        processing_ms: 0,
        fps: 0,
        tracker_type: modelState.status?.tracker_type || 'bytetrack',
        frames_sent: 0,
        alerts_triggered: 0,
        vehicles_captured: 0,
      });

      activeRef.current = true;
      setCameraActive(true);
      setCameraStatus(modelConfiguredRef.current ? 'Camera connected' : 'Model unavailable');
      if (mode === 'webcam') {
        refreshDevices();
      }
      scheduleNextFrame(300);
    },
    [modelState.status?.tracker_type, refreshDevices, scheduleNextFrame, stopCamera]
  );

  const startCamera = async () => {
    setError('');
    unlockAlertAudio();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setCameraStatus('Camera unavailable');
      setError(
        'Webcam API is unavailable in this browser or context. Use http://localhost:5173 or HTTPS in a modern browser.'
      );
      return;
    }

    setStarting(true);
    setCameraStatus('Waiting for camera permission');
    try {
      const candidates = [];
      if (selectedDeviceId) {
        candidates.push({
          video: { deviceId: { exact: selectedDeviceId }, width: { ideal: 1280 }, height: { ideal: 720 } },
          audio: false,
        });
      }
      candidates.push({
        video: { width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      candidates.push({ video: true, audio: false });

      let stream = null;
      let lastErr = null;
      for (const constraints of candidates) {
        try {
          stream = await navigator.mediaDevices.getUserMedia(constraints);
          break;
        } catch (err) {
          lastErr = err;
          if (err?.name !== 'OverconstrainedError' && err?.name !== 'NotFoundError') {
            throw err;
          }
        }
      }
      if (!stream) {
        throw lastErr || new Error('No accessible camera found.');
      }

      await attachAndStartStream(stream, 'webcam');
    } catch (err) {
      setCameraStatus('Camera unavailable');
      if (err?.name === 'NotAllowedError' || err?.name === 'PermissionDeniedError') {
        setError(
          'Camera permission was denied. Click the camera icon in your browser address bar and allow access, then click Start Camera again.'
        );
      } else if (err?.name === 'NotFoundError' || err?.name === 'DevicesNotFoundError') {
        setError(
          'No active webcam was found. In Windows, open Device Manager -> Cameras and right-click your camera (e.g., HP TrueVision HD Camera) -> Enable device, or check your laptop camera switch/shutter. You can also plug in a USB webcam or click "Start Screen Feed" to test live detection on any video/image on screen.'
        );
      } else if (err?.name === 'NotReadableError') {
        setError('Camera is currently in use by another application.');
      } else {
        setError(`Could not access webcam: ${err?.message || 'Unknown error'}`);
      }
    } finally {
      setStarting(false);
    }
  };

  const startScreenFeed = async () => {
    setError('');
    unlockAlertAudio();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getDisplayMedia) {
      setError('Screen capture is not supported in this browser.');
      return;
    }

    setStarting(true);
    try {
      const stream = await navigator.mediaDevices.getDisplayMedia({
        video: true,
        audio: false,
      });
      await attachAndStartStream(stream, 'screen');
    } catch (err) {
      if (err?.name !== 'NotAllowedError' && err?.name !== 'AbortError') {
        setError(`Could not start screen feed: ${err?.message || 'Unknown error'}`);
      }
    } finally {
      setStarting(false);
    }
  };

  const handleAlertStatusChange = async (alertId, newStatus) => {
    setUpdatingId(alertId);
    try {
      await alertService.updateStatus(alertId, newStatus);
      window.dispatchEvent(new Event('shdms:alerts-updated'));
      await loadViolations();
      if (previewAlert?.id === alertId) {
        setPreviewAlert((prev) => (prev ? { ...prev, alert_status: newStatus } : null));
      }
      setToast({ type: 'success', message: `Alert #${alertId} marked as ${newStatus}.` });
    } catch (err) {
      setToast({ type: 'error', message: extractApiError(err, 'Failed to update status.') });
    } finally {
      setUpdatingId(null);
    }
  };

  const handleExportLiveViolations = async (format = 'csv') => {
    setExporting(true);
    try {
      await alertService.exportAlerts({ detection_type: 'Live Camera' }, format);
      setToast({
        type: 'success',
        message: `Live violations exported as ${format.toUpperCase()}.`,
      });
    } catch (err) {
      setToast({ type: 'error', message: extractApiError(err, 'Failed to export live violations.') });
    } finally {
      setExporting(false);
    }
  };

  const confirmDeleteViolation = async () => {
    setDeleting(true);
    try {
      if (clearModalOpen) {
        const res = await alertService.clearAlerts({ detection_type: 'Live Camera' });
        setToast({ type: 'success', message: res.message || 'Live camera violations cleared.' });
        setClearModalOpen(false);
        setPreviewAlert(null);
      } else if (deleteTarget) {
        await alertService.deleteAlert(deleteTarget.id);
        setToast({ type: 'success', message: `Violation #${deleteTarget.id} deleted.` });
        if (previewAlert?.id === deleteTarget.id) setPreviewAlert(null);
        setDeleteTarget(null);
      }
      window.dispatchEvent(new Event('shdms:alerts-updated'));
      await loadViolations();
    } catch (err) {
      setToast({ type: 'error', message: extractApiError(err, 'Failed to delete violation(s).') });
    } finally {
      setDeleting(false);
    }
  };

  const isModelReady = Boolean(modelState.status?.model_configured);

  return (
    <div className="space-y-6">
      <ModelStatusBanner
        status={modelState.status}
        loading={modelState.loading}
        onRefresh={modelState.refresh}
      />

      {stats.warning_active && cameraActive && (
        <div className="rounded-xl border-2 border-red-500 bg-red-600 text-white px-5 py-4 shadow-lg flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <ShieldAlert className="h-7 w-7 shrink-0" />
            <div>
              <p className="text-sm sm:text-base font-extrabold tracking-tight">
                {stats.warning_message || 'WARNING: Worker detected without a safety helmet.'}
              </p>
              <p className="text-xs text-red-100 mt-0.5">
                {stats.cooldown_active
                  ? `Stored in violations list • Alert cooldown active (${stats.cooldown_remaining_seconds}s remaining to prevent duplicate rows).`
                  : 'Violation alert captured and stored in the No-Helmet Violations List below.'}
              </p>
            </div>
          </div>
          <span className="px-3 py-1 rounded-full bg-white/20 text-xs font-bold">
            {stats.no_helmet_count} No Helmet
          </span>
        </div>
      )}

      {stats.uncertain_count > 0 && !stats.warning_active && cameraActive && (
        <div className="rounded-xl border-2 border-amber-400 bg-amber-50 text-amber-950 px-5 py-3.5 shadow-sm flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <AlertTriangle className="h-6 w-6 text-amber-600 shrink-0" />
            <div>
              <p className="text-sm font-bold">
                Uncertain Detection — Insufficient Evidence
              </p>
              <p className="text-xs text-amber-900/90 mt-0.5">
                {stats.uncertain_count} tracked worker(s) could not be confirmed as Helmet or No Helmet.
                No green compliance indicator or violation alert is generated until evidence is clear.
              </p>
            </div>
          </div>
          <span className="px-3 py-1 rounded-full bg-amber-200 text-amber-950 text-xs font-bold">
            {stats.uncertain_count} Uncertain
          </span>
        </div>
      )}

      {/* Controls */}
      <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={startCamera}
            disabled={cameraActive || starting}
            className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-emerald-600 hover:bg-emerald-700 disabled:bg-slate-300 disabled:text-slate-500 text-white text-sm font-bold shadow-sm transition-colors cursor-pointer disabled:cursor-not-allowed"
          >
            <Play className="h-4 w-4" />
            {starting ? 'Starting...' : 'Start Camera'}
          </button>

          <button
            type="button"
            onClick={startScreenFeed}
            disabled={cameraActive || starting}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-slate-900 hover:bg-slate-800 disabled:bg-slate-300 disabled:text-slate-500 text-white text-sm font-semibold shadow-sm transition-colors cursor-pointer disabled:cursor-not-allowed"
            title="Capture a browser tab or window for live YOLOv8 detection without a webcam"
          >
            <Monitor className="h-4 w-4" />
            Start Screen Feed
          </button>

          <button
            type="button"
            onClick={stopCamera}
            disabled={!cameraActive}
            className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-red-600 hover:bg-red-700 disabled:bg-slate-200 disabled:text-slate-400 text-white text-sm font-bold shadow-sm transition-colors cursor-pointer disabled:cursor-not-allowed"
          >
            <Square className="h-4 w-4" />
            {sourceMode === 'screen' ? 'Stop Feed' : 'Stop Camera'}
          </button>

          <span
            className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold border ${
              cameraStatus === 'Detection running' || cameraStatus === 'Camera connected'
                ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                : cameraStatus === 'Waiting for camera permission' || cameraStatus === 'Model unavailable'
                  ? 'bg-amber-50 text-amber-800 border-amber-200'
                  : cameraStatus === 'Camera unavailable' || cameraStatus === 'Backend unavailable'
                    ? 'bg-red-50 text-red-700 border-red-200'
                    : 'bg-slate-100 text-slate-600 border-slate-200'
            }`}
          >
            <span
              className={`h-2 w-2 rounded-full ${
                cameraStatus === 'Detection running'
                  ? 'bg-emerald-500 animate-ping'
                  : cameraStatus === 'Camera connected'
                    ? 'bg-emerald-500'
                    : cameraStatus === 'Waiting for camera permission' || cameraStatus === 'Model unavailable'
                      ? 'bg-amber-500'
                      : cameraStatus === 'Camera unavailable' || cameraStatus === 'Backend unavailable'
                        ? 'bg-red-500'
                        : 'bg-slate-400'
              }`}
            />
            {cameraStatus}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-1.5">
            <select
              aria-label="Select camera device"
              value={selectedDeviceId}
              onChange={(e) => setSelectedDeviceId(e.target.value)}
              disabled={cameraActive}
              className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-800 focus:outline-none focus:ring-2 focus:ring-orange-500 max-w-[200px]"
            >
              {devices.length === 0 ? (
                <option value="">No camera detected</option>
              ) : (
                devices.map((dev, idx) => (
                  <option key={dev.deviceId || idx} value={dev.deviceId}>
                    {dev.label || `Camera ${idx + 1}`}
                  </option>
                ))
              )}
            </select>
            <button
              type="button"
              onClick={refreshDevices}
              disabled={cameraActive}
              className="p-1.5 rounded-lg border border-slate-300 hover:bg-slate-100 text-slate-600 cursor-pointer disabled:opacity-40"
              title="Rescan cameras"
            >
              <RefreshCw className="h-3.5 w-3.5" />
            </button>
          </div>

          <div className="flex items-center gap-1.5">
            <label htmlFor="live-camera-id" className="text-xs font-semibold text-slate-600">
              Cam ID:
            </label>
            <input
              id="live-camera-id"
              type="text"
              value={cameraId}
              onChange={(e) => setCameraId(e.target.value)}
              disabled={cameraActive}
              maxLength={32}
              className="w-24 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-mono text-slate-800 focus:outline-none focus:ring-2 focus:ring-orange-500 disabled:opacity-60"
              placeholder="cam-1"
            />
          </div>

          <div className="flex items-center gap-2">
            <label htmlFor="live-interval" className="text-xs font-semibold text-slate-600">
              Interval:
            </label>
            <select
              id="live-interval"
              value={intervalMs}
              onChange={(e) => setIntervalMs(Number(e.target.value))}
              className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-800 focus:outline-none focus:ring-2 focus:ring-orange-500"
            >
              <option value={250}>250 ms (Real-time)</option>
              <option value={400}>400 ms (Fast)</option>
              <option value={700}>700 ms (Balanced)</option>
              <option value={1000}>1000 ms (Low CPU)</option>
            </select>
          </div>

          <button
            type="button"
            onClick={() => {
              const next = !soundEnabled;
              setSoundEnabled(next);
              if (next) {
                unlockAlertAudio();
                playViolationBeep({ force: true });
              }
            }}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-xs font-semibold transition-colors cursor-pointer ${
              soundEnabled
                ? 'bg-orange-50 border-orange-300 text-orange-800 hover:bg-orange-100'
                : 'bg-slate-100 border-slate-300 text-slate-600 hover:bg-slate-200'
            }`}
            title={soundEnabled ? 'Mute violation beep' : 'Enable violation beep & test'}
          >
            {soundEnabled ? <Volume2 className="h-3.5 w-3.5" /> : <VolumeX className="h-3.5 w-3.5" />}
            {soundEnabled ? 'Beep On' : 'Muted'}
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-red-200 bg-red-50 px-4 py-3 flex items-start gap-2.5 text-sm text-red-800">
          <AlertTriangle className="h-5 w-5 text-red-600 shrink-0 mt-0.5" />
          <span>{error}</span>
        </div>
      )}

      {/* Live Video + Stats */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        <div className="xl:col-span-2 bg-white rounded-xl border border-slate-200 p-4 shadow-sm">
          <div className="flex items-center justify-between mb-3">
            <h2 className="text-sm font-bold text-slate-900 flex items-center gap-2">
              <Camera className="h-4 w-4 text-orange-500" />
              Live Camera Stream
            </h2>
            <StatusBadge value={stats.violation_status} />
          </div>

          <div className="relative bg-slate-950 rounded-xl overflow-hidden aspect-video flex items-center justify-center">
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              className={`w-full h-full object-contain ${cameraActive ? 'block' : 'hidden'}`}
            />
            <canvas
              ref={overlayCanvasRef}
              className="pointer-events-none absolute inset-0 w-full h-full"
            />
            {!cameraActive && (
              <div className="flex flex-col items-center justify-center text-slate-400 px-6 text-center gap-3">
                <CameraOff className="h-12 w-12 text-slate-600" />
                <div>
                  <p className="text-sm font-semibold text-slate-200">Webcam Inactive</p>
                  <p className="text-xs text-slate-400 mt-1 max-w-sm">
                    Click <strong className="text-white">&ldquo;Start Camera&rdquo;</strong> above
                    and allow browser camera permission to activate live detection.
                  </p>
                </div>
              </div>
            )}
          </div>
          <canvas ref={captureCanvasRef} className="hidden" />
          <div className="mt-3 flex flex-wrap items-center justify-between text-xs text-slate-500 gap-2">
            <div className="flex flex-wrap items-center gap-4">
              <span className="inline-flex items-center gap-1.5 font-medium text-emerald-700">
                <span className="h-3 w-3 rounded-sm bg-emerald-500" /> Helmet (Green)
              </span>
              <span className="inline-flex items-center gap-1.5 font-medium text-red-700">
                <span className="h-3 w-3 rounded-sm bg-red-500" /> No Helmet (Red)
              </span>
              <span className="inline-flex items-center gap-1.5 font-medium text-amber-700">
                <span className="h-3 w-3 rounded-sm bg-yellow-500" /> Uncertain (Yellow)
              </span>
            </div>
            <span>
              FPS: <strong className="text-slate-700">{Number(stats.fps || 0).toFixed(1)}</strong> • Latency:{' '}
              <strong className="text-slate-700">{stats.processing_ms} ms</strong> • Tracker:{' '}
              <strong className="text-slate-700 uppercase">{stats.tracker_type}</strong> • Frames: {stats.frames_sent}
            </span>
          </div>

          {activeTracks.length > 0 && (
            <div className="mt-4 pt-3 border-t border-slate-100 overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead className="text-[11px] uppercase tracking-wider text-slate-400">
                  <tr>
                    <th className="py-1.5 pr-3">Track ID</th>
                    <th className="py-1.5 pr-3">Status</th>
                    <th className="py-1.5 pr-3">Confidence</th>
                    <th className="py-1.5 pr-3">Votes</th>
                    <th className="py-1.5">Track State</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {activeTracks.map((det, idx) => (
                    <tr key={`${det.track_id ?? idx}`}>
                      <td className="py-1.5 pr-3 font-mono font-bold text-slate-800">
                        {det.track_id != null ? `#${det.track_id}` : '—'}
                      </td>
                      <td className="py-1.5 pr-3">
                        <StatusBadge value={det.label} />
                      </td>
                      <td className="py-1.5 pr-3 font-semibold text-slate-700">
                        {(det.confidence * 100).toFixed(1)}%
                      </td>
                      <td className="py-1.5 pr-3 text-slate-500">{det.vote_count ?? 1}</td>
                      <td className="py-1.5 text-slate-500 capitalize">
                        {det.conflict
                          ? 'conflict'
                          : det.track_state === 'tentative'
                            ? 'confirming'
                            : det.track_state || 'active'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-3 xl:grid-cols-2 gap-3 content-start">
          <StatCard
            title="Workers In Frame"
            value={stats.total_workers}
            subtitle={`FPS: ${Number(stats.fps || 0).toFixed(1)} • ${stats.processing_ms} ms`}
            icon={Users}
            accent="navy"
          />
          <StatCard
            title="Helmet Count"
            value={stats.helmet_count}
            subtitle="Confirmed green boxes"
            icon={HardHat}
            accent="green"
          />
          <StatCard
            title="No-Helmet Count"
            value={stats.no_helmet_count}
            subtitle={`${stats.alerts_triggered} violation(s) saved`}
            icon={ShieldAlert}
            accent="red"
          />
          <StatCard
            title="Uncertain Count"
            value={stats.uncertain_count}
            subtitle="Yellow — insufficient evidence"
            icon={AlertTriangle}
            accent="amber"
          />
          <StatCard
            title="Frame Compliance"
            value={`${Number(stats.compliance_percentage).toFixed(1)}%`}
            subtitle={
              stats.cooldown_active
                ? `Cooldown: ${stats.cooldown_remaining_seconds}s remaining`
                : stats.uncertain_count > 0
                  ? 'Uncertain excluded from safe'
                  : 'Auto-logging ready'
            }
            icon={ShieldCheck}
            accent={
              stats.no_helmet_count > 0
                ? 'red'
                : stats.uncertain_count > 0
                  ? 'amber'
                  : stats.helmet_count > 0
                    ? 'green'
                    : 'navy'
            }
          />
          <StatCard
            title="Plates Captured"
            value={stats.vehicles_captured}
            subtitle="Saved for fine filing"
            icon={CreditCard}
            accent="navy"
          />
        </div>
      </div>

      {/* Stored No-Helmet Violations List (Live Camera DB Records) */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-100 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-bold text-slate-900 flex items-center gap-2">
              <BellRing className="h-4 w-4 text-red-600" />
              Stored No-Helmet Violations List (Live Camera)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Whenever a worker is detected without a helmet, a snapshot and record are saved
              automatically to the database (with cooldown to avoid frame duplicates).
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={exporting}
              onClick={() => handleExportLiveViolations('csv')}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-orange-500 hover:bg-orange-600 disabled:opacity-60 text-white text-xs font-bold cursor-pointer"
            >
              <Download className="h-3.5 w-3.5" />
              Export CSV
            </button>
            <button
              type="button"
              disabled={violations.length === 0}
              onClick={() => setClearModalOpen(true)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-red-200 text-red-700 hover:bg-red-50 disabled:opacity-40 text-xs font-semibold cursor-pointer disabled:cursor-not-allowed"
            >
              <Trash2 className="h-3.5 w-3.5" />
              Clear List
            </button>
            <button
              type="button"
              onClick={loadViolations}
              disabled={violationsLoading}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-200 text-xs font-semibold text-slate-700 hover:bg-slate-50 cursor-pointer"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${violationsLoading ? 'animate-spin' : ''}`} />
              Refresh
            </button>
            <Link
              to="/alerts"
              className="inline-flex items-center gap-1 text-xs font-semibold text-orange-600 hover:text-orange-700 px-2"
            >
              All Alerts <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </div>
        </div>

        {violations.length === 0 ? (
          <EmptyState
            icon={ShieldCheck}
            title="No live camera violations stored yet"
            description="Start the camera. Any worker detected without a safety helmet (red box) will be logged here with a captured snapshot and timestamp."
          />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm text-left">
              <thead className="bg-slate-50 text-xs uppercase tracking-wider text-slate-500 border-b border-slate-200">
                <tr>
                  <th className="px-4 py-3 font-semibold">Alert ID</th>
                  <th className="px-4 py-3 font-semibold">Snapshot</th>
                  <th className="px-4 py-3 font-semibold">Date & Time</th>
                  <th className="px-4 py-3 font-semibold">Message</th>
                  <th className="px-4 py-3 font-semibold">No-Helmet</th>
                  <th className="px-4 py-3 font-semibold">Status</th>
                  <th className="px-4 py-3 font-semibold">Update</th>
                  <th className="px-4 py-3 font-semibold text-right">Delete</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {violations.map((alert) => {
                  const dt = formatDateTime(alert.created_at);
                  return (
                    <tr key={alert.id} className="hover:bg-slate-50 transition-colors">
                      <td className="px-4 py-3 font-bold text-slate-900 whitespace-nowrap">
                        #{alert.id}
                      </td>
                      <td className="px-4 py-3">
                        <button
                          type="button"
                          onClick={() => setPreviewAlert(alert)}
                          className="h-12 w-20 rounded-lg overflow-hidden border border-slate-200 hover:ring-2 hover:ring-orange-500 cursor-pointer block"
                          title="Click to enlarge snapshot"
                        >
                          <AuthImage
                            src={alert.captured_image_url}
                            alt={`Live violation #${alert.id}`}
                            className="h-full w-full object-cover"
                            fallbackText="N/A"
                          />
                        </button>
                      </td>
                      <td className="px-4 py-3 text-xs text-slate-600 whitespace-nowrap">
                        <div className="font-medium text-slate-800">{dt.date}</div>
                        <div className="text-slate-400">{dt.time}</div>
                      </td>
                      <td className="px-4 py-3 text-xs font-medium text-red-700 max-w-xs truncate">
                        {alert.alert_message}
                      </td>
                      <td className="px-4 py-3 font-bold text-red-700">{alert.no_helmet_count}</td>
                      <td className="px-4 py-3">
                        <StatusBadge value={alert.alert_status} />
                      </td>
                      <td className="px-4 py-3">
                        <select
                          aria-label={`Update status for live alert ${alert.id}`}
                          value={alert.alert_status}
                          disabled={updatingId === alert.id}
                          onChange={(e) => handleAlertStatusChange(alert.id, e.target.value)}
                          className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-800 focus:outline-none focus:ring-2 focus:ring-orange-500"
                        >
                          <option value="Pending">Pending</option>
                          <option value="Reviewed">Reviewed</option>
                          <option value="Resolved">Resolved</option>
                        </select>
                      </td>
                      <td className="px-4 py-3 text-right">
                        <button
                          type="button"
                          onClick={() => setDeleteTarget(alert)}
                          className="p-1.5 rounded-lg border border-red-200 text-red-600 hover:bg-red-50 cursor-pointer"
                          title={`Delete violation #${alert.id}`}
                        >
                          <Trash2 className="h-4 w-4" />
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Captured Bike Number Plates (Live Camera) */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-100 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-bold text-slate-900 flex items-center gap-2">
              <CreditCard className="h-4 w-4 text-orange-500" />
              Captured Bike Number Plates (Fine Filing)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Bikes are not boxed on the feed. When a bike or no-helmet violation is detected, the
              number plate is isolated, enhanced, read via OCR, and stored here for fine filing.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={loadVehicleCaptures}
              disabled={vehiclesLoading}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-200 text-xs font-semibold text-slate-700 hover:bg-slate-50 cursor-pointer"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${vehiclesLoading ? 'animate-spin' : ''}`} />
              Refresh
            </button>
            <Link
              to="/vehicles"
              className="inline-flex items-center gap-1 text-xs font-semibold text-orange-600 hover:text-orange-700 px-2"
            >
              File Fines <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </div>
        </div>
        {vehicleCaptures.length === 0 ? (
          <EmptyState
            icon={CreditCard}
            title="No bike number plates captured yet"
            description="Start the camera. Any bike plate detected during monitoring or a no-helmet violation is cropped cleanly, enhanced, and stored here."
          />
        ) : (
          <div className="p-4 grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
            {vehicleCaptures.map((vc) => {
              const dt = formatDateTime(vc.created_at);
              return (
                <Link
                  key={vc.id}
                  to="/vehicles"
                  className="rounded-lg border border-slate-200 overflow-hidden bg-slate-50 hover:border-orange-400 transition-colors flex flex-col"
                >
                  <div className="aspect-video bg-slate-950 overflow-hidden p-1 flex items-center justify-center">
                    <AuthImage
                      src={vc.cropped_image_url || vc.captured_image_url}
                      alt={`Plate #${vc.id}`}
                      className="max-h-full max-w-full object-contain"
                      fallbackText="N/A"
                    />
                  </div>
                  <div className="p-2 text-[11px] flex flex-col gap-1">
                    <span className="font-mono font-bold text-slate-900 bg-amber-50 border border-amber-200 rounded px-1.5 py-0.5 truncate text-center">
                      {vc.plate_number || 'VERIFY PLATE'}
                    </span>
                    <div className="flex items-center justify-between gap-1 text-slate-400">
                      <span className="truncate">{vc.fine_status || 'Pending Review'}</span>
                      <span>{dt.time}</span>
                    </div>
                  </div>
                </Link>
              );
            })}
          </div>
        )}
      </div>

      {/* Snapshot Modal */}
      {previewAlert && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-950/70 backdrop-blur-xs">
          <div className="bg-white rounded-2xl border border-slate-200 shadow-2xl w-full max-w-2xl overflow-hidden">
            <div className="px-6 py-4 border-b border-slate-100 flex items-center justify-between">
              <div>
                <h3 className="text-base font-bold text-slate-900">
                  Live Violation Alert #{previewAlert.id}
                </h3>
                <p className="text-xs text-red-700 font-medium">{previewAlert.alert_message}</p>
              </div>
              <button
                type="button"
                onClick={() => setPreviewAlert(null)}
                className="text-slate-400 hover:text-slate-700 p-1 rounded-lg cursor-pointer"
              >
                <X className="h-5 w-5" />
              </button>
            </div>
            <div className="p-6">
              <div className="rounded-xl overflow-hidden border border-slate-200 bg-slate-950 aspect-video flex items-center justify-center">
                <AuthImage
                  src={previewAlert.captured_image_url}
                  alt={`Snapshot for alert ${previewAlert.id}`}
                  className="max-h-full max-w-full object-contain"
                  fallbackText="No snapshot available"
                />
              </div>
            </div>
          </div>
        </div>
      )}

      <ConfirmModal
        open={Boolean(deleteTarget || clearModalOpen)}
        title={
          clearModalOpen
            ? 'Clear All Live Camera Violations?'
            : `Delete Violation Alert #${deleteTarget?.id}?`
        }
        message={
          clearModalOpen
            ? 'This will permanently delete all stored Live Camera safety alerts from the database.'
            : 'This will permanently delete this violation alert from the database.'
        }
        loading={deleting}
        onConfirm={confirmDeleteViolation}
        onCancel={() => {
          setDeleteTarget(null);
          setClearModalOpen(false);
        }}
      />

      <Toast message={toast?.message} type={toast?.type} onClose={() => setToast(null)} />
    </div>
  );
}
