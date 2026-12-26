import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  CreditCard,
  Download,
  FileText,
  Filter,
  RefreshCw,
  ScanText,
  Trash2,
  X,
  XCircle,
} from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import { AuthImage } from '../components/common/AuthImage';
import { ConfirmModal } from '../components/common/ConfirmModal';
import { EmptyState } from '../components/common/EmptyState';
import { LoadingSpinner } from '../components/common/LoadingSpinner';
import { StatCard } from '../components/common/StatCard';
import { StatusBadge } from '../components/common/StatusBadge';
import { Toast } from '../components/common/Toast';
import { downloadProtectedFile, extractApiError, formatDateTime } from '../services/api';
import { vehicleService } from '../services/vehicleService';

export function VehiclesPage() {
  const [data, setData] = useState({
    items: [],
    total: 0,
    type_counts: {},
    fine_status_counts: {},
    page: 1,
    total_pages: 1,
  });
  const [fineFilter, setFineFilter] = useState('All');
  const [sourceFilter, setSourceFilter] = useState('All');
  const [page, setPage] = useState(1);
  const [loading, setLoading] = useState(true);
  const [exporting, setExporting] = useState(false);
  const [preview, setPreview] = useState(null);
  const [viewMode, setViewMode] = useState('crop'); // 'crop' | 'full'
  const [editPlate, setEditPlate] = useState('');
  const [editNotes, setEditNotes] = useState('');
  const [savingFine, setSavingFine] = useState(false);
  const [deleteTarget, setDeleteTarget] = useState(null);
  const [clearModalOpen, setClearModalOpen] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [error, setError] = useState('');
  const [toast, setToast] = useState(null);

  const fetchPlates = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const res = await vehicleService.getVehicles({
        fine_status: fineFilter !== 'All' ? fineFilter : undefined,
        source_type: sourceFilter !== 'All' ? sourceFilter : undefined,
        page,
        page_size: 16,
      });
      setData(res);
    } catch (err) {
      setError(extractApiError(err, 'Failed to load captured bike number plates.'));
    } finally {
      setLoading(false);
    }
  }, [fineFilter, sourceFilter, page]);

  useEffect(() => {
    fetchPlates();
  }, [fetchPlates]);

  const openReviewModal = (item) => {
    setPreview(item);
    setViewMode('crop');
    setEditPlate(item.plate_number || '');
    setEditNotes(item.fine_notes || '');
  };

  const handleSaveFine = async (newStatus) => {
    if (!preview) return;
    setSavingFine(true);
    try {
      const updated = await vehicleService.updatePlateFine(preview.id, {
        plate_number: editPlate.trim() || undefined,
        fine_status: newStatus || preview.fine_status,
        fine_notes: editNotes.trim(),
      });
      setPreview(updated);
      setToast({
        type: 'success',
        message: `Evidence #${updated.id} updated (${updated.fine_status}).`,
      });
      await fetchPlates();
    } catch (err) {
      setToast({ type: 'error', message: extractApiError(err, 'Failed to update fine record.') });
    } finally {
      setSavingFine(false);
    }
  };

  const handleExport = async (format) => {
    setExporting(true);
    try {
      await vehicleService.exportVehicles(
        {
          fine_status: fineFilter !== 'All' ? fineFilter : undefined,
          source_type: sourceFilter !== 'All' ? sourceFilter : undefined,
        },
        format
      );
      setToast({
        type: 'success',
        message: `Bike number plate fine records exported as ${format.toUpperCase()}.`,
      });
    } catch (err) {
      setToast({
        type: 'error',
        message: extractApiError(err, `Failed to export ${format.toUpperCase()}.`),
      });
    } finally {
      setExporting(false);
    }
  };

  const confirmDelete = async () => {
    setDeleting(true);
    try {
      if (clearModalOpen) {
        const res = await vehicleService.clearVehicles({
          fine_status: fineFilter !== 'All' ? fineFilter : undefined,
          source_type: sourceFilter !== 'All' ? sourceFilter : undefined,
        });
        setToast({ type: 'success', message: res.message || 'Plate evidence cleared.' });
        setClearModalOpen(false);
        setPreview(null);
        setPage(1);
      } else if (deleteTarget) {
        await vehicleService.deleteVehicle(deleteTarget.id);
        setToast({ type: 'success', message: `Plate evidence #${deleteTarget.id} deleted.` });
        if (preview?.id === deleteTarget.id) setPreview(null);
        setDeleteTarget(null);
      }
      await fetchPlates();
    } catch (err) {
      setToast({ type: 'error', message: extractApiError(err, 'Failed to delete record.') });
    } finally {
      setDeleting(false);
    }
  };

  const handleDownload = async (url, fallbackName) => {
    if (!url) return;
    try {
      await downloadProtectedFile(url, fallbackName);
    } catch (err) {
      setToast({ type: 'error', message: extractApiError(err, 'Failed to download image.') });
    }
  };

  const fCounts = data.fine_status_counts || {};
  const totalAll = Object.values(fCounts).reduce((sum, n) => sum + Number(n || 0), 0);
  const ocrDetectedOnPage = data.items.filter((i) => Boolean(i.plate_number)).length;

  return (
    <div className="space-y-6">
      {/* KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
        <StatCard
          title="Total Plates"
          value={totalAll}
          subtitle="Captured evidence"
          icon={CreditCard}
          accent="navy"
        />
        <StatCard
          title="Pending Review"
          value={fCounts['Pending Review'] || 0}
          subtitle="Awaiting fine filing"
          icon={Clock}
          accent="amber"
        />
        <StatCard
          title="Fines Filed"
          value={fCounts['Fine Filed'] || 0}
          subtitle="Issued challans"
          icon={CheckCircle2}
          accent="red"
        />
        <StatCard
          title="Dismissed"
          value={fCounts.Dismissed || 0}
          subtitle="Not actionable"
          icon={XCircle}
          accent="green"
        />
        <StatCard
          title="OCR Readable"
          value={ocrDetectedOnPage}
          subtitle="On current page"
          icon={ScanText}
          accent="orange"
        />
      </div>

      {/* Filters & Export/Delete Toolbar */}
      <div className="bg-white rounded-xl border border-slate-200 p-4 shadow-sm flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-600">
            <Filter className="h-4 w-4 text-slate-400" />
            Filters:
          </div>
          <select
            value={fineFilter}
            onChange={(e) => {
              setFineFilter(e.target.value);
              setPage(1);
            }}
            className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-800 focus:outline-none focus:ring-2 focus:ring-orange-500"
          >
            <option value="All">All Fine Statuses</option>
            <option value="Pending Review">Pending Review</option>
            <option value="Fine Filed">Fine Filed</option>
            <option value="Dismissed">Dismissed</option>
          </select>
          <select
            value={sourceFilter}
            onChange={(e) => {
              setSourceFilter(e.target.value);
              setPage(1);
            }}
            className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-800 focus:outline-none focus:ring-2 focus:ring-orange-500"
          >
            <option value="All">All Sources</option>
            <option value="Image">Image</option>
            <option value="Video">Video</option>
            <option value="Live Camera">Live Camera</option>
          </select>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={exporting}
            onClick={() => handleExport('csv')}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-orange-500 hover:bg-orange-600 disabled:opacity-60 text-white text-xs font-bold cursor-pointer"
          >
            <Download className="h-3.5 w-3.5" />
            Export CSV
          </button>
          <button
            type="button"
            disabled={exporting}
            onClick={() => handleExport('json')}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 disabled:opacity-60 text-white text-xs font-semibold cursor-pointer"
          >
            <Download className="h-3.5 w-3.5" />
            Export JSON
          </button>
          <button
            type="button"
            disabled={data.total === 0}
            onClick={() => setClearModalOpen(true)}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-red-200 text-red-700 hover:bg-red-50 disabled:opacity-40 text-xs font-semibold cursor-pointer disabled:cursor-not-allowed"
          >
            <Trash2 className="h-3.5 w-3.5" />
            {fineFilter !== 'All' || sourceFilter !== 'All' ? 'Delete Filtered' : 'Clear All'}
          </button>
          <button
            type="button"
            onClick={fetchPlates}
            disabled={loading}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-200 text-xs font-semibold text-slate-700 hover:bg-slate-50 cursor-pointer"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800 flex items-center gap-2">
          <AlertTriangle className="h-4 w-4 text-red-600 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Plate Evidence Grid */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5">
        {loading ? (
          <LoadingSpinner label="Loading captured bike number plates..." />
        ) : data.items.length === 0 ? (
          <EmptyState
            icon={CreditCard}
            title="No bike number plates captured yet"
            description="When a motorcycle/bike or no-helmet violation is detected, the bike's license plate is isolated, upscaled, sharpened, read via OCR, and stored here for fine filing."
          />
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            {data.items.map((item) => {
              const dt = formatDateTime(item.created_at);
              return (
                <div
                  key={item.id}
                  className="rounded-xl border border-slate-200 bg-white overflow-hidden shadow-xs hover:shadow-md transition-shadow flex flex-col"
                >
                  <button
                    type="button"
                    onClick={() => openReviewModal(item)}
                    className="aspect-[16/9] bg-slate-950 overflow-hidden block cursor-pointer p-2 flex items-center justify-center"
                    title="Click to inspect enhanced plate image and file fine"
                  >
                    <AuthImage
                      src={item.cropped_image_url || item.captured_image_url}
                      alt={`Bike number plate #${item.id}`}
                      className="max-h-full max-w-full object-contain rounded"
                      fallbackText="No plate image"
                    />
                  </button>
                  <div className="p-3.5 flex-1 flex flex-col justify-between gap-3">
                    <div className="space-y-1.5">
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-mono text-sm font-extrabold tracking-wider text-slate-900 bg-amber-50 border border-amber-300 rounded px-2 py-0.5 truncate">
                          {item.plate_number || 'VERIFY PLATE'}
                        </span>
                        <span className="text-[11px] font-bold text-slate-500">
                          {Number(item.confidence).toFixed(0)}%
                        </span>
                      </div>
                      <div className="flex items-center justify-between gap-2">
                        <StatusBadge value={item.fine_status || 'Pending Review'} />
                        <span className="text-[11px] text-slate-400">{item.source_type}</span>
                      </div>
                      <p className="text-[11px] text-slate-500">
                        #{item.id}
                        {item.alert_id && (
                          <span className="ml-1.5 text-red-600 font-semibold">
                            • Alert #{item.alert_id}
                          </span>
                        )}
                        {' '}• {item.plate_crop_source === 'plate_detector' ? 'Tight Plate' : 'Rear Crop'}
                      </p>
                      <p className="text-[11px] text-slate-400">
                        {dt.date} • {dt.time}
                      </p>
                    </div>
                    <div className="flex items-center gap-2 pt-2 border-t border-slate-100">
                      <button
                        type="button"
                        onClick={() => openReviewModal(item)}
                        className="flex-1 inline-flex items-center justify-center gap-1 px-2.5 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold cursor-pointer"
                      >
                        <FileText className="h-3.5 w-3.5" />
                        Review / Fine
                      </button>
                      <button
                        type="button"
                        onClick={() => setDeleteTarget(item)}
                        className="p-1.5 rounded-lg border border-red-200 text-red-600 hover:bg-red-50 cursor-pointer"
                        title={`Delete plate #${item.id}`}
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        )}

        {data.total_pages > 1 && (
          <div className="mt-5 pt-4 border-t border-slate-100 flex items-center justify-between text-xs text-slate-600">
            <span>
              Page {data.page} of {data.total_pages} ({data.total} total)
            </span>
            <div className="flex gap-2">
              <button
                type="button"
                disabled={page <= 1}
                onClick={() => setPage((p) => p - 1)}
                className="px-3 py-1.5 rounded-lg bg-white border border-slate-300 disabled:opacity-40 font-semibold cursor-pointer"
              >
                Previous
              </button>
              <button
                type="button"
                disabled={page >= data.total_pages}
                onClick={() => setPage((p) => p + 1)}
                className="px-3 py-1.5 rounded-lg bg-white border border-slate-300 disabled:opacity-40 font-semibold cursor-pointer"
              >
                Next
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Review & Fine Filing Modal */}
      {preview && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-950/75 backdrop-blur-xs">
          <div className="bg-white rounded-2xl border border-slate-200 shadow-2xl w-full max-w-3xl max-h-[92vh] overflow-y-auto">
            <div className="px-6 py-4 border-b border-slate-100 flex items-center justify-between sticky top-0 bg-white z-10">
              <div className="flex items-center gap-3">
                <h3 className="text-base font-bold text-slate-900">
                  Bike Plate Evidence #{preview.id}
                </h3>
                <StatusBadge value={preview.fine_status || 'Pending Review'} />
              </div>
              <button
                type="button"
                onClick={() => setPreview(null)}
                className="text-slate-400 hover:text-slate-700 p-1 rounded-lg cursor-pointer"
              >
                <X className="h-5 w-5" />
              </button>
            </div>

            <div className="p-6 space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="inline-flex rounded-lg border border-slate-200 bg-slate-100 p-1 gap-1">
                  <button
                    type="button"
                    onClick={() => setViewMode('crop')}
                    className={`px-3 py-1 rounded-md text-xs font-semibold cursor-pointer ${
                      viewMode === 'crop' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'
                    }`}
                  >
                    Enhanced Number Plate
                  </button>
                  <button
                    type="button"
                    onClick={() => setViewMode('full')}
                    className={`px-3 py-1 rounded-md text-xs font-semibold cursor-pointer ${
                      viewMode === 'full' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'
                    }`}
                  >
                    Evidence Frame (Helmet Boxes)
                  </button>
                </div>
                <span className="text-xs text-slate-500">
                  {preview.plate_crop_source === 'plate_detector'
                    ? 'Source: Dedicated YOLOv8 Plate Detector + Enhanced'
                    : 'Source: Rear Motorcycle Region Fallback'}
                </span>
              </div>

              <div className="rounded-xl overflow-hidden border border-slate-200 bg-slate-950 aspect-video flex items-center justify-center p-2">
                <AuthImage
                  src={
                    viewMode === 'crop'
                      ? preview.cropped_image_url || preview.captured_image_url
                      : preview.captured_image_url || preview.cropped_image_url
                  }
                  alt={`Bike plate evidence #${preview.id}`}
                  className="max-h-full max-w-full object-contain"
                  fallbackText="No image available"
                />
              </div>

              {/* Officer Fine Filing Form */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 bg-slate-50 border border-slate-200 rounded-xl p-4">
                <div>
                  <label
                    htmlFor="plate-number-input"
                    className="block text-[11px] font-bold uppercase tracking-wider text-slate-600 mb-1"
                  >
                    Bike Number Plate (OCR / Verify)
                  </label>
                  <input
                    id="plate-number-input"
                    type="text"
                    value={editPlate}
                    onChange={(e) => setEditPlate(e.target.value.toUpperCase())}
                    placeholder="e.g., KA01AB1234"
                    className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 font-mono text-sm font-bold tracking-widest text-slate-900 focus:outline-none focus:ring-2 focus:ring-orange-500"
                  />
                </div>
                <div>
                  <label
                    htmlFor="plate-notes-input"
                    className="block text-[11px] font-bold uppercase tracking-wider text-slate-600 mb-1"
                  >
                    Challan / Fine Notes
                  </label>
                  <input
                    id="plate-notes-input"
                    type="text"
                    value={editNotes}
                    onChange={(e) => setEditNotes(e.target.value)}
                    placeholder="Location, rider count, challan ref..."
                    className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-800 focus:outline-none focus:ring-2 focus:ring-orange-500"
                  />
                </div>
              </div>
            </div>

            <div className="px-6 py-4 bg-slate-50 border-t border-slate-100 flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap gap-2">
                {preview.cropped_image_url && (
                  <button
                    type="button"
                    onClick={() =>
                      handleDownload(
                        preview.cropped_image_url,
                        preview.cropped_filename || `plate_${preview.id}.jpg`
                      )
                    }
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-300 bg-white hover:bg-slate-100 text-slate-800 text-xs font-semibold cursor-pointer"
                  >
                    <Download className="h-3.5 w-3.5" />
                    Plate Image
                  </button>
                )}
                {preview.captured_image_url && (
                  <button
                    type="button"
                    onClick={() =>
                      handleDownload(
                        preview.captured_image_url,
                        preview.captured_filename || `evidence_${preview.id}.jpg`
                      )
                    }
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-300 bg-white hover:bg-slate-100 text-slate-800 text-xs font-semibold cursor-pointer"
                  >
                    <Download className="h-3.5 w-3.5" />
                    Full Frame
                  </button>
                )}
              </div>

              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  disabled={savingFine}
                  onClick={() => handleSaveFine('Dismissed')}
                  className="px-3 py-1.5 rounded-lg border border-slate-300 bg-white hover:bg-slate-100 text-slate-700 text-xs font-semibold cursor-pointer"
                >
                  Dismiss
                </button>
                <button
                  type="button"
                  disabled={savingFine}
                  onClick={() => handleSaveFine('Pending Review')}
                  className="px-3 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold cursor-pointer"
                >
                  Save Info
                </button>
                <button
                  type="button"
                  disabled={savingFine}
                  onClick={() => handleSaveFine('Fine Filed')}
                  className="px-4 py-1.5 rounded-lg bg-red-600 hover:bg-red-700 text-white text-xs font-bold cursor-pointer"
                >
                  {savingFine ? 'Saving...' : 'Mark Fine Filed'}
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      <ConfirmModal
        open={Boolean(deleteTarget || clearModalOpen)}
        title={
          clearModalOpen
            ? 'Delete Matching Plate Evidence?'
            : `Delete Plate Evidence #${deleteTarget?.id}?`
        }
        message={
          clearModalOpen
            ? 'This will permanently delete all captured bike number plate records matching your current filters and remove unreferenced images from disk.'
            : 'This will permanently delete this plate evidence record and unreferenced image files from disk.'
        }
        loading={deleting}
        onConfirm={confirmDelete}
        onCancel={() => {
          setDeleteTarget(null);
          setClearModalOpen(false);
        }}
      />

      <Toast message={toast?.message} type={toast?.type} onClose={() => setToast(null)} />
    </div>
  );
}
