import {
  AlertTriangle,
  BellRing,
  CheckCircle2,
  Clock,
  Download,
  Eye,
  Filter,
  RefreshCw,
  Trash2,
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
import { extractApiError, formatDateTime } from '../services/api';
import { alertService } from '../services/alertService';

export function SafetyAlertsPage() {
  const [data, setData] = useState({
    items: [],
    total: 0,
    pending_count: 0,
    reviewed_count: 0,
    resolved_count: 0,
    page: 1,
    total_pages: 1,
  });
  const [statusFilter, setStatusFilter] = useState('All');
  const [sourceFilter, setSourceFilter] = useState('All');
  const [page, setPage] = useState(1);
  const [loading, setLoading] = useState(true);
  const [updatingId, setUpdatingId] = useState(null);
  const [previewAlert, setPreviewAlert] = useState(null);
  const [deleteTarget, setDeleteTarget] = useState(null);
  const [clearModalOpen, setClearModalOpen] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [error, setError] = useState('');
  const [toast, setToast] = useState(null);

  const fetchAlerts = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const res = await alertService.getAlerts({
        status: statusFilter !== 'All' ? statusFilter : undefined,
        detection_type: sourceFilter !== 'All' ? sourceFilter : undefined,
        page,
        page_size: 15,
      });
      setData(res);
    } catch (err) {
      setError(extractApiError(err, 'Failed to load safety alerts.'));
    } finally {
      setLoading(false);
    }
  }, [statusFilter, sourceFilter, page]);

  useEffect(() => {
    fetchAlerts();
  }, [fetchAlerts]);

  const handleStatusChange = async (alertId, newStatus) => {
    setUpdatingId(alertId);
    try {
      await alertService.updateStatus(alertId, newStatus);
      setToast({ type: 'success', message: `Alert #${alertId} marked as ${newStatus}.` });
      window.dispatchEvent(new Event('shdms:alerts-updated'));
      await fetchAlerts();
      if (previewAlert?.id === alertId) {
        setPreviewAlert((prev) => (prev ? { ...prev, alert_status: newStatus } : null));
      }
    } catch (err) {
      setToast({ type: 'error', message: extractApiError(err, 'Failed to update alert status.') });
    } finally {
      setUpdatingId(null);
    }
  };

  const handleExport = async (format) => {
    setExporting(true);
    try {
      await alertService.exportAlerts(
        {
          status: statusFilter !== 'All' ? statusFilter : undefined,
          detection_type: sourceFilter !== 'All' ? sourceFilter : undefined,
        },
        format
      );
      setToast({ type: 'success', message: `Safety alerts exported as ${format.toUpperCase()}.` });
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
        const res = await alertService.clearAlerts({
          status: statusFilter !== 'All' ? statusFilter : undefined,
          detection_type: sourceFilter !== 'All' ? sourceFilter : undefined,
        });
        setToast({ type: 'success', message: res.message || 'Safety alerts cleared.' });
        setClearModalOpen(false);
        setPreviewAlert(null);
        setPage(1);
      } else if (deleteTarget) {
        await alertService.deleteAlert(deleteTarget.id);
        setToast({ type: 'success', message: `Alert #${deleteTarget.id} deleted.` });
        if (previewAlert?.id === deleteTarget.id) setPreviewAlert(null);
        setDeleteTarget(null);
      }
      window.dispatchEvent(new Event('shdms:alerts-updated'));
      await fetchAlerts();
    } catch (err) {
      setToast({ type: 'error', message: extractApiError(err, 'Failed to delete alert(s).') });
    } finally {
      setDeleting(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          title="Total Alerts"
          value={data.pending_count + data.reviewed_count + data.resolved_count}
          subtitle="All violation records"
          icon={BellRing}
          accent="navy"
        />
        <StatCard
          title="Pending"
          value={data.pending_count}
          subtitle="Awaiting review"
          icon={Clock}
          accent="red"
        />
        <StatCard
          title="Reviewed"
          value={data.reviewed_count}
          subtitle="Under investigation"
          icon={Eye}
          accent="amber"
        />
        <StatCard
          title="Resolved"
          value={data.resolved_count}
          subtitle="Closed incidents"
          icon={CheckCircle2}
          accent="green"
        />
      </div>

      {/* Filters */}
      <div className="bg-white rounded-xl border border-slate-200 p-4 shadow-sm flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-600">
            <Filter className="h-4 w-4 text-slate-400" />
            Filters:
          </div>
          <select
            value={statusFilter}
            onChange={(e) => {
              setStatusFilter(e.target.value);
              setPage(1);
            }}
            className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-800 focus:outline-none focus:ring-2 focus:ring-orange-500"
          >
            <option value="All">All Statuses</option>
            <option value="Pending">Pending</option>
            <option value="Reviewed">Reviewed</option>
            <option value="Resolved">Resolved</option>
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
            {statusFilter !== 'All' || sourceFilter !== 'All' ? 'Delete Filtered' : 'Clear All'}
          </button>
          <button
            type="button"
            onClick={fetchAlerts}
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

      {/* Alerts Table */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
        {loading ? (
          <LoadingSpinner label="Loading safety alerts..." />
        ) : data.items.length === 0 ? (
          <EmptyState
            icon={BellRing}
            title="No safety alerts found"
            description="Alerts appear here automatically whenever a no-helmet violation is detected."
          />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm text-left">
              <thead className="bg-slate-50 text-xs uppercase tracking-wider text-slate-500 border-b border-slate-200">
                <tr>
                  <th className="px-4 py-3 font-semibold">Alert ID</th>
                  <th className="px-4 py-3 font-semibold">Snapshot</th>
                  <th className="px-4 py-3 font-semibold">Date & Time</th>
                  <th className="px-4 py-3 font-semibold">Violation Type</th>
                  <th className="px-4 py-3 font-semibold">Source</th>
                  <th className="px-4 py-3 font-semibold">Status</th>
                  <th className="px-4 py-3 font-semibold">Update Status</th>
                  <th className="px-4 py-3 font-semibold text-right">Delete</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {data.items.map((alert) => {
                  const dt = formatDateTime(alert.created_at);
                  return (
                    <tr key={alert.id} className="hover:bg-slate-50 transition-colors">
                      <td className="px-4 py-3 font-bold text-slate-900 whitespace-nowrap">
                        #{alert.id}
                        <div className="text-[11px] font-normal text-slate-400">
                          Det #{alert.detection_id}
                        </div>
                      </td>
                      <td className="px-4 py-3">
                        <button
                          type="button"
                          onClick={() => setPreviewAlert(alert)}
                          className="h-12 w-20 rounded-lg overflow-hidden border border-slate-200 hover:ring-2 hover:ring-orange-500 transition-all cursor-pointer block"
                          title="Click to enlarge snapshot"
                        >
                          <AuthImage
                            src={alert.captured_image_url}
                            alt={`Alert ${alert.id}`}
                            className="h-full w-full object-cover"
                            fallbackText="N/A"
                          />
                        </button>
                      </td>
                      <td className="px-4 py-3 text-xs text-slate-600 whitespace-nowrap">
                        <div className="font-medium text-slate-800">{dt.date}</div>
                        <div className="text-slate-400">{dt.time}</div>
                      </td>
                      <td className="px-4 py-3">
                        <p className="font-semibold text-red-700 text-xs">{alert.violation_type}</p>
                        <p className="text-[11px] text-slate-500 mt-0.5 max-w-xs truncate">
                          {alert.alert_message}
                        </p>
                      </td>
                      <td className="px-4 py-3">
                        <StatusBadge value={alert.detection_type} />
                      </td>
                      <td className="px-4 py-3">
                        <StatusBadge value={alert.alert_status} />
                      </td>
                      <td className="px-4 py-3">
                        <select
                          aria-label={`Change status for alert ${alert.id}`}
                          value={alert.alert_status}
                          disabled={updatingId === alert.id}
                          onChange={(e) => handleStatusChange(alert.id, e.target.value)}
                          className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-800 focus:outline-none focus:ring-2 focus:ring-orange-500 disabled:opacity-60"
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
                          title={`Delete alert #${alert.id}`}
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

        {data.total_pages > 1 && (
          <div className="px-5 py-3 border-t border-slate-100 bg-slate-50 flex items-center justify-between text-xs text-slate-600">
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

      {/* Alert Snapshot Modal */}
      {previewAlert && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-950/70 backdrop-blur-xs">
          <div className="bg-white rounded-2xl border border-slate-200 shadow-2xl w-full max-w-2xl overflow-hidden">
            <div className="px-6 py-4 border-b border-slate-100 flex items-center justify-between">
              <div>
                <h3 className="text-base font-bold text-slate-900">
                  Safety Alert #{previewAlert.id}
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
            <div className="p-6 space-y-4">
              <div className="rounded-xl overflow-hidden border border-slate-200 bg-slate-950 aspect-video flex items-center justify-center">
                <AuthImage
                  src={previewAlert.captured_image_url}
                  alt={`Captured frame for alert ${previewAlert.id}`}
                  className="max-h-full max-w-full object-contain"
                  fallbackText="No captured snapshot available"
                />
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
                <div className="bg-slate-50 rounded-lg p-3 border border-slate-200">
                  <p className="text-slate-500">Source</p>
                  <p className="font-bold text-slate-900 mt-0.5">{previewAlert.detection_type}</p>
                </div>
                <div className="bg-slate-50 rounded-lg p-3 border border-slate-200">
                  <p className="text-slate-500">Workers</p>
                  <p className="font-bold text-slate-900 mt-0.5">{previewAlert.total_workers}</p>
                </div>
                <div className="bg-red-50 rounded-lg p-3 border border-red-200">
                  <p className="text-red-600">No Helmet</p>
                  <p className="font-bold text-red-800 mt-0.5">{previewAlert.no_helmet_count}</p>
                </div>
                <div className="bg-slate-50 rounded-lg p-3 border border-slate-200">
                  <p className="text-slate-500">Compliance</p>
                  <p className="font-bold text-slate-900 mt-0.5">
                    {Number(previewAlert.compliance_percentage).toFixed(1)}%
                  </p>
                </div>
              </div>
            </div>
            <div className="px-6 py-4 bg-slate-50 border-t border-slate-100 flex flex-wrap items-center justify-between gap-3">
              <StatusBadge value={previewAlert.alert_status} />
              <div className="flex flex-wrap gap-2">
                {['Pending', 'Reviewed', 'Resolved'].map((st) => (
                  <button
                    key={st}
                    type="button"
                    disabled={updatingId === previewAlert.id || previewAlert.alert_status === st}
                    onClick={() => handleStatusChange(previewAlert.id, st)}
                    className={`px-3 py-1.5 rounded-lg text-xs font-semibold border transition-colors cursor-pointer disabled:opacity-40 ${
                      previewAlert.alert_status === st
                        ? 'bg-slate-900 text-white border-slate-900'
                        : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-100'
                    }`}
                  >
                    Mark {st}
                  </button>
                ))}
                <button
                  type="button"
                  onClick={() => setDeleteTarget(previewAlert)}
                  className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg text-xs font-semibold bg-red-600 hover:bg-red-700 text-white cursor-pointer"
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
        title={clearModalOpen ? 'Delete Matching Safety Alerts?' : `Delete Alert #${deleteTarget?.id}?`}
        message={
          clearModalOpen
            ? 'This will permanently delete all safety alerts matching your current filters (and remove any unreferenced alert snapshots from disk).'
            : 'This will permanently delete this safety alert from the database. This action cannot be undone.'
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
