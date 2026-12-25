import {
  AlertTriangle,
  Bike,
  Bus,
  Car,
  Download,
  Filter,
  RefreshCw,
  Trash2,
  Truck,
  X,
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
    page: 1,
    total_pages: 1,
  });
  const [typeFilter, setTypeFilter] = useState('All');
  const [sourceFilter, setSourceFilter] = useState('All');
  const [page, setPage] = useState(1);
  const [loading, setLoading] = useState(true);
  const [exporting, setExporting] = useState(false);
  const [preview, setPreview] = useState(null);
  const [viewMode, setViewMode] = useState('crop'); // 'crop' | 'full'
  const [deleteTarget, setDeleteTarget] = useState(null);
  const [clearModalOpen, setClearModalOpen] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [error, setError] = useState('');
  const [toast, setToast] = useState(null);

  const fetchVehicles = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const res = await vehicleService.getVehicles({
        vehicle_type: typeFilter !== 'All' ? typeFilter : undefined,
        source_type: sourceFilter !== 'All' ? sourceFilter : undefined,
        page,
        page_size: 16,
      });
      setData(res);
    } catch (err) {
      setError(extractApiError(err, 'Failed to load captured vehicles.'));
    } finally {
      setLoading(false);
    }
  }, [typeFilter, sourceFilter, page]);

  useEffect(() => {
    fetchVehicles();
  }, [fetchVehicles]);

  const handleExport = async (format) => {
    setExporting(true);
    try {
      await vehicleService.exportVehicles(
        {
          vehicle_type: typeFilter !== 'All' ? typeFilter : undefined,
          source_type: sourceFilter !== 'All' ? sourceFilter : undefined,
        },
        format
      );
      setToast({ type: 'success', message: `Vehicle captures exported as ${format.toUpperCase()}.` });
    } catch (err) {
      setToast({ type: 'error', message: extractApiError(err, `Failed to export ${format.toUpperCase()}.`) });
    } finally {
      setExporting(false);
    }
  };

  const confirmDelete = async () => {
    setDeleting(true);
    try {
      if (clearModalOpen) {
        const res = await vehicleService.clearVehicles({
          vehicle_type: typeFilter !== 'All' ? typeFilter : undefined,
          source_type: sourceFilter !== 'All' ? sourceFilter : undefined,
        });
        setToast({ type: 'success', message: res.message || 'Captured vehicles cleared.' });
        setClearModalOpen(false);
        setPreview(null);
        setPage(1);
      } else if (deleteTarget) {
        await vehicleService.deleteVehicle(deleteTarget.id);
        setToast({ type: 'success', message: `Vehicle capture #${deleteTarget.id} deleted.` });
        if (preview?.id === deleteTarget.id) setPreview(null);
        setDeleteTarget(null);
      }
      await fetchVehicles();
    } catch (err) {
      setToast({ type: 'error', message: extractApiError(err, 'Failed to delete vehicle capture.') });
    } finally {
      setDeleting(false);
    }
  };

  const handleDownload = async (url, fallbackName) => {
    if (!url) return;
    try {
      await downloadProtectedFile(url, fallbackName);
    } catch (err) {
      setToast({ type: 'error', message: extractApiError(err, 'Failed to download vehicle image.') });
    }
  };

  const counts = data.type_counts || {};
  const totalAll = Object.values(counts).reduce((sum, n) => sum + Number(n || 0), 0);

  return (
    <div className="space-y-6">
      {/* KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
        <StatCard title="Total Captured" value={totalAll} subtitle="All vehicle snapshots" icon={Car} accent="navy" />
        <StatCard title="Motorcycles" value={counts.Motorcycle || 0} subtitle="Two-wheelers" icon={Bike} accent="orange" />
        <StatCard title="Cars" value={counts.Car || 0} subtitle="Passenger vehicles" icon={Car} accent="navy" />
        <StatCard title="Trucks" value={counts.Truck || 0} subtitle="Site/heavy trucks" icon={Truck} accent="amber" />
        <StatCard title="Buses & Bikes" value={(counts.Bus || 0) + (counts.Bicycle || 0)} subtitle="Bus & bicycle captures" icon={Bus} accent="green" />
      </div>

      {/* Filters & Export/Delete Toolbar */}
      <div className="bg-white rounded-xl border border-slate-200 p-4 shadow-sm flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-600">
            <Filter className="h-4 w-4 text-slate-400" />
            Filters:
          </div>
          <select
            value={typeFilter}
            onChange={(e) => {
              setTypeFilter(e.target.value);
              setPage(1);
            }}
            className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-800 focus:outline-none focus:ring-2 focus:ring-orange-500"
          >
            <option value="All">All Vehicle Types</option>
            <option value="Motorcycle">Motorcycle</option>
            <option value="Car">Car</option>
            <option value="Truck">Truck</option>
            <option value="Bus">Bus</option>
            <option value="Bicycle">Bicycle</option>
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
            {typeFilter !== 'All' || sourceFilter !== 'All' ? 'Delete Filtered' : 'Clear All'}
          </button>
          <button
            type="button"
            onClick={fetchVehicles}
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

      {/* Gallery Grid */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5">
        {loading ? (
          <LoadingSpinner label="Loading captured vehicle images..." />
        ) : data.items.length === 0 ? (
          <EmptyState
            icon={Car}
            title="No vehicle images captured yet"
            description="Vehicles (Motorcycle, Car, Truck, Bus, Bicycle) detected in Image, Video, or Live Camera feeds are cropped and saved here automatically."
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
                    onClick={() => {
                      setPreview(item);
                      setViewMode('crop');
                    }}
                    className="aspect-video bg-slate-950 overflow-hidden block cursor-pointer"
                    title="Click to inspect close-up and full frame"
                  >
                    <AuthImage
                      src={item.cropped_image_url || item.captured_image_url}
                      alt={`${item.vehicle_type} capture #${item.id}`}
                      className="w-full h-full object-cover hover:scale-105 transition-transform"
                      fallbackText="No preview"
                    />
                  </button>
                  <div className="p-3.5 flex-1 flex flex-col justify-between gap-3">
                    <div>
                      <div className="flex items-center justify-between gap-2">
                        <StatusBadge value={item.vehicle_type} />
                        <span className="text-xs font-bold text-slate-800">
                          {Number(item.confidence).toFixed(1)}%
                        </span>
                      </div>
                      <p className="mt-2 text-xs text-slate-500">
                        #{item.id} • {item.source_type}
                        {item.alert_id && (
                          <span className="ml-1.5 text-red-600 font-semibold">
                            Alert #{item.alert_id}
                          </span>
                        )}
                      </p>
                      <p className="text-[11px] text-slate-400 mt-0.5">
                        {dt.date} • {dt.time}
                      </p>
                    </div>
                    <div className="flex items-center gap-2 pt-2 border-t border-slate-100">
                      <button
                        type="button"
                        onClick={() =>
                          handleDownload(
                            item.cropped_image_url || item.captured_image_url,
                            item.cropped_filename || item.captured_filename || `vehicle_${item.id}.jpg`
                          )
                        }
                        className="flex-1 inline-flex items-center justify-center gap-1 px-2.5 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold cursor-pointer"
                      >
                        <Download className="h-3.5 w-3.5" />
                        Save
                      </button>
                      <button
                        type="button"
                        onClick={() => setDeleteTarget(item)}
                        className="p-1.5 rounded-lg border border-red-200 text-red-600 hover:bg-red-50 cursor-pointer"
                        title={`Delete vehicle #${item.id}`}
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

      {/* Preview Modal */}
      {preview && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-950/70 backdrop-blur-xs">
          <div className="bg-white rounded-2xl border border-slate-200 shadow-2xl w-full max-w-3xl overflow-hidden">
            <div className="px-6 py-4 border-b border-slate-100 flex items-center justify-between">
              <div className="flex items-center gap-3">
                <h3 className="text-base font-bold text-slate-900">Vehicle Capture #{preview.id}</h3>
                <StatusBadge value={preview.vehicle_type} />
              </div>
              <button
                type="button"
                onClick={() => setPreview(null)}
                className="text-slate-400 hover:text-slate-700 p-1 rounded-lg cursor-pointer"
              >
                <X className="h-5 w-5" />
              </button>
            </div>
            <div className="p-6 space-y-4">
              <div className="inline-flex rounded-lg border border-slate-200 bg-slate-100 p-1 gap-1">
                <button
                  type="button"
                  onClick={() => setViewMode('crop')}
                  className={`px-3 py-1 rounded-md text-xs font-semibold cursor-pointer ${
                    viewMode === 'crop' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'
                  }`}
                >
                  Cropped Vehicle
                </button>
                <button
                  type="button"
                  onClick={() => setViewMode('full')}
                  className={`px-3 py-1 rounded-md text-xs font-semibold cursor-pointer ${
                    viewMode === 'full' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'
                  }`}
                >
                  Full Frame (All Boxes)
                </button>
              </div>
              <div className="rounded-xl overflow-hidden border border-slate-200 bg-slate-950 aspect-video flex items-center justify-center">
                <AuthImage
                  src={
                    viewMode === 'crop'
                      ? preview.cropped_image_url || preview.captured_image_url
                      : preview.captured_image_url || preview.cropped_image_url
                  }
                  alt={`Vehicle ${preview.id}`}
                  className="max-h-full max-w-full object-contain"
                  fallbackText="No image available"
                />
              </div>
            </div>
            <div className="px-6 py-4 bg-slate-50 border-t border-slate-100 flex flex-wrap justify-between gap-3">
              <span className="text-xs text-slate-500">
                Confidence: <strong>{Number(preview.confidence).toFixed(1)}%</strong> • Source:{' '}
                <strong>{preview.source_type}</strong>
              </span>
              <div className="flex gap-2">
                {preview.cropped_image_url && (
                  <button
                    type="button"
                    onClick={() =>
                      handleDownload(
                        preview.cropped_image_url,
                        preview.cropped_filename || `vehicle_crop_${preview.id}.jpg`
                      )
                    }
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-900 text-white text-xs font-semibold cursor-pointer"
                  >
                    <Download className="h-3.5 w-3.5" />
                    Download Crop
                  </button>
                )}
                {preview.captured_image_url && (
                  <button
                    type="button"
                    onClick={() =>
                      handleDownload(
                        preview.captured_image_url,
                        preview.captured_filename || `vehicle_frame_${preview.id}.jpg`
                      )
                    }
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-orange-500 text-white text-xs font-semibold cursor-pointer"
                  >
                    <Download className="h-3.5 w-3.5" />
                    Download Full Frame
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => setDeleteTarget(preview)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-red-600 text-white text-xs font-semibold cursor-pointer"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  Delete
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      <ConfirmModal
        open={Boolean(deleteTarget || clearModalOpen)}
        title={clearModalOpen ? 'Delete Matching Vehicle Captures?' : `Delete Vehicle Capture #${deleteTarget?.id}?`}
        message={
          clearModalOpen
            ? 'This will permanently delete all captured vehicle records matching your current filters and remove unreferenced images from disk.'
            : 'This will permanently delete this captured vehicle record and unreferenced image files from disk.'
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
