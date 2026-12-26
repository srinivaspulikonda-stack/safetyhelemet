import {
  AlertTriangle,
  CreditCard,
  Download,
  HardHat,
  ImagePlus,
  Loader2,
  ScanEye,
  ShieldAlert,
  ShieldCheck,
  Trash2,
  UploadCloud,
  Users,
} from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { AuthImage } from '../components/common/AuthImage';
import { ModelStatusBanner } from '../components/common/ModelStatusBanner';
import { StatCard } from '../components/common/StatCard';
import { StatusBadge } from '../components/common/StatusBadge';
import { Toast } from '../components/common/Toast';
import { useModelStatus } from '../hooks/useModelStatus';
import { downloadProtectedFile, extractApiError } from '../services/api';
import { detectionService } from '../services/detectionService';
import { playViolationBeep, unlockAlertAudio } from '../utils/sound';

const ALLOWED_TYPES = ['image/jpeg', 'image/jpg', 'image/png'];

export function ImageDetectionPage() {
  const modelState = useModelStatus();
  const fileInputRef = useRef(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState('');
  const [dragActive, setDragActive] = useState(false);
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
    if (!file) return;

    const ext = file.name.split('.').pop()?.toLowerCase() || '';
    if (!ALLOWED_TYPES.includes(file.type) && !['jpg', 'jpeg', 'png'].includes(ext)) {
      setError('Please upload a JPG, JPEG, or PNG image file.');
      return;
    }
    if (file.size > 10 * 1024 * 1024) {
      setError('Image exceeds the 10 MB size limit.');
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
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  const handleDetect = async () => {
    if (!selectedFile) return;
    unlockAlertAudio();
    setProcessing(true);
    setError('');
    setResult(null);
    try {
      const data = await detectionService.detectImage(selectedFile);
      setResult(data);
      window.dispatchEvent(new Event('shdms:alerts-updated'));
      if (data.no_helmet_count > 0) {
        playViolationBeep({ cooldownMs: 500 });
      }
      setToast({
        type: data.no_helmet_count > 0 ? 'error' : 'success',
        message:
          data.no_helmet_count > 0
            ? 'WARNING: Worker detected without a safety helmet. Alert created.'
            : 'Image detection completed and saved to database.',
      });
    } catch (err) {
      setError(extractApiError(err, 'Image detection failed.'));
    } finally {
      setProcessing(false);
    }
  };

  const handleDownload = async () => {
    if (!result?.processed_image_url) return;
    try {
      await downloadProtectedFile(
        result.processed_image_url,
        result.processed_filename || `helmet_detection_${result.id}.jpg`
      );
    } catch (err) {
      setError(extractApiError(err, 'Failed to download processed image.'));
    }
  };

  return (
    <div className="space-y-6">
      <ModelStatusBanner
        status={modelState.status}
        loading={modelState.loading}
        onRefresh={modelState.refresh}
      />

      {/* Upload Panel */}
      <div className="bg-white rounded-xl border border-slate-200 p-6 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div>
            <h2 className="text-base font-bold text-slate-900">Upload Image for Inspection</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Accepted formats: JPG, JPEG, PNG (max 10 MB). Processed with YOLOv8 on the backend.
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
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragActive(false);
            handleFileChosen(e.dataTransfer.files?.[0]);
          }}
          onClick={() => fileInputRef.current?.click()}
          className={`border-2 border-dashed rounded-xl p-8 text-center transition-colors cursor-pointer ${
            dragActive
              ? 'border-orange-500 bg-orange-50'
              : 'border-slate-300 bg-slate-50 hover:border-orange-400 hover:bg-orange-50/40'
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".jpg,.jpeg,.png,image/jpeg,image/png"
            onChange={(e) => handleFileChosen(e.target.files?.[0])}
            className="hidden"
          />
          <UploadCloud className="h-10 w-10 text-orange-500 mx-auto mb-3" />
          <p className="text-sm font-semibold text-slate-800">
            {selectedFile ? selectedFile.name : 'Drag & drop a workplace image, or click to browse'}
          </p>
          <p className="text-xs text-slate-500 mt-1">
            {selectedFile
              ? `${(selectedFile.size / 1024).toFixed(1)} KB • Ready for YOLOv8 detection`
              : 'Bounding boxes: Green = Helmet | Red = No Helmet'}
          </p>
        </div>

        {error && (
          <div className="mt-4 rounded-xl border border-red-200 bg-red-50 px-4 py-3 flex items-start gap-2.5 text-sm text-red-800">
            <AlertTriangle className="h-5 w-5 text-red-600 shrink-0 mt-0.5" />
            <span>{error}</span>
          </div>
        )}

        <div className="mt-5 flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={handleDetect}
            disabled={!selectedFile || processing || !modelState.status?.model_configured}
            className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-orange-500 hover:bg-orange-600 disabled:bg-slate-300 disabled:text-slate-500 text-white text-sm font-bold shadow-sm transition-colors cursor-pointer disabled:cursor-not-allowed"
          >
            {processing ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Running YOLOv8 Detection...
              </>
            ) : (
              <>
                <ScanEye className="h-4 w-4" />
                Detect Safety Helmets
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
              Download Processed Image
            </button>
          )}
        </div>
      </div>

      {/* Side-by-side Preview & Output */}
      {(previewUrl || result) && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="bg-white rounded-xl border border-slate-200 p-4 shadow-sm">
            <div className="flex items-center justify-between mb-3">
              <h3 className="text-sm font-bold text-slate-900 flex items-center gap-2">
                <ImagePlus className="h-4 w-4 text-slate-500" />
                Original Uploaded Image
              </h3>
            </div>
            <div className="aspect-video bg-slate-950/5 rounded-lg overflow-hidden flex items-center justify-center border border-slate-200">
              {previewUrl && (
                <img
                  src={previewUrl}
                  alt="Uploaded preview"
                  className="max-h-full max-w-full object-contain"
                />
              )}
            </div>
          </div>

          <div className="bg-white rounded-xl border border-slate-200 p-4 shadow-sm">
            <div className="flex items-center justify-between mb-3">
              <h3 className="text-sm font-bold text-slate-900 flex items-center gap-2">
                <ScanEye className="h-4 w-4 text-orange-500" />
                Processed YOLOv8 Output
              </h3>
              {result && <StatusBadge value={result.violation_status} />}
            </div>
            <div className="aspect-video bg-slate-950/5 rounded-lg overflow-hidden flex items-center justify-center border border-slate-200">
              {result ? (
                <AuthImage
                  src={result.processed_image_url}
                  alt="Processed helmet detection output"
                  className="max-h-full max-w-full object-contain"
                />
              ) : (
                <div className="text-xs text-slate-400 text-center px-4">
                  {processing
                    ? 'Processing image with YOLOv8 model...'
                    : 'Click "Detect Safety Helmets" to run inference.'}
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* Results Metrics & Detections List */}
      {result && (
        <div className="space-y-6">
          {result.no_helmet_count > 0 && (
            <div className="rounded-xl border border-red-300 bg-red-50 px-5 py-4 flex items-center gap-3 text-red-900">
              <ShieldAlert className="h-6 w-6 text-red-600 shrink-0" />
              <div>
                <p className="text-sm font-bold">
                  WARNING: Worker detected without a safety helmet.
                </p>
                <p className="text-xs text-red-700 mt-0.5">
                  Safety Alert #{result.alert?.id} has been recorded with status Pending and saved to
                  the database.
                </p>
              </div>
            </div>
          )}

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-7 gap-4">
            <StatCard title="Total Workers" value={result.total_workers} icon={Users} accent="navy" />
            <StatCard title="Helmet Count" value={result.helmet_count} icon={HardHat} accent="green" />
            <StatCard
              title="No-Helmet Count"
              value={result.no_helmet_count}
              icon={ShieldAlert}
              accent="red"
            />
            <StatCard
              title="Uncertain"
              value={result.uncertain_count || 0}
              subtitle="Needs review"
              icon={AlertTriangle}
              accent="amber"
            />
            <StatCard
              title="Plates Captured"
              value={result.vehicle_count || 0}
              subtitle="Enhanced for fine filing"
              icon={CreditCard}
              accent="navy"
            />
            <StatCard
              title="Avg Confidence"
              value={`${Number(result.average_confidence).toFixed(1)}%`}
              icon={ScanEye}
              accent="orange"
            />
            <StatCard
              title="Compliance"
              value={`${Number(result.compliance_percentage).toFixed(1)}%`}
              icon={ShieldCheck}
              accent={result.no_helmet_count > 0 || (result.uncertain_count || 0) > 0 ? 'amber' : 'green'}
            />
          </div>

          {result.captured_vehicles?.length > 0 && (
            <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5">
              <h3 className="text-sm font-bold text-slate-900 flex items-center gap-2 mb-3">
                <CreditCard className="h-4 w-4 text-orange-500" />
                Captured Bike Number Plates for Fine Filing ({result.captured_vehicles.length})
              </h3>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
                {result.captured_vehicles.map((vc) => (
                  <div
                    key={vc.id}
                    className="rounded-xl border border-slate-200 overflow-hidden bg-slate-50 flex flex-col"
                  >
                    <div className="aspect-video bg-slate-950 overflow-hidden p-2 flex items-center justify-center">
                      <AuthImage
                        src={vc.cropped_image_url || vc.captured_image_url}
                        alt={`Bike number plate #${vc.id}`}
                        className="max-h-full max-w-full object-contain rounded"
                        fallbackText="N/A"
                      />
                    </div>
                    <div className="p-3 space-y-2">
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-mono text-xs font-extrabold tracking-wider bg-amber-50 border border-amber-300 rounded px-2 py-0.5 truncate">
                          {vc.plate_number || 'VERIFY PLATE'}
                        </span>
                        <StatusBadge value={vc.fine_status || 'Pending Review'} />
                      </div>
                      <p className="text-[11px] text-slate-500">
                        {vc.plate_crop_source === 'plate_detector'
                          ? 'Dedicated Plate Detector + Enhanced'
                          : 'Rear Motorcycle Region Crop'}
                      </p>
                      <button
                        type="button"
                        onClick={() =>
                          downloadProtectedFile(
                            vc.cropped_image_url || vc.captured_image_url,
                            vc.cropped_filename || `plate_${vc.id}.jpg`
                          )
                        }
                        className="w-full inline-flex items-center justify-center gap-1 px-2.5 py-1.5 rounded-md bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold cursor-pointer"
                      >
                        <Download className="h-3.5 w-3.5" />
                        Download Plate Image
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {result.detections?.length > 0 && (
            <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
              <div className="px-5 py-4 border-b border-slate-100">
                <h3 className="text-sm font-bold text-slate-900">
                  Detected Objects ({result.detections.length})
                </h3>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-sm text-left">
                  <thead className="bg-slate-50 text-xs uppercase tracking-wider text-slate-500 border-b border-slate-200">
                    <tr>
                      <th className="px-5 py-3 font-semibold">#</th>
                      <th className="px-5 py-3 font-semibold">Track ID</th>
                      <th className="px-5 py-3 font-semibold">Label</th>
                      <th className="px-5 py-3 font-semibold">Model Class</th>
                      <th className="px-5 py-3 font-semibold">Confidence</th>
                      <th className="px-5 py-3 font-semibold">Bounding Box (x1, y1, x2, y2)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {result.detections.map((det, idx) => (
                      <tr key={idx} className="hover:bg-slate-50">
                        <td className="px-5 py-2.5 text-slate-500 font-medium">{idx + 1}</td>
                        <td className="px-5 py-2.5 text-xs font-mono text-slate-600">
                          {det.track_id != null ? `#${det.track_id}` : '—'}
                        </td>
                        <td className="px-5 py-2.5">
                          <StatusBadge value={det.label} />
                        </td>
                        <td className="px-5 py-2.5 text-slate-700 font-mono text-xs">
                          {det.raw_class}
                        </td>
                        <td className="px-5 py-2.5 font-semibold text-slate-800">
                          {(det.confidence * 100).toFixed(1)}%
                        </td>
                        <td className="px-5 py-2.5 text-xs font-mono text-slate-500">
                          ({det.x1}, {det.y1}) → ({det.x2}, {det.y2})
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}

      <Toast
        message={toast?.message}
        type={toast?.type}
        onClose={() => setToast(null)}
      />
    </div>
  );
}
