import {
  AlertTriangle,
  Download,
  Eye,
  History,
  RefreshCw,
  Search,
  Trash2,
  X,
} from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import { AuthImage } from '../components/common/AuthImage';
import { AuthVideo } from '../components/common/AuthVideo';
import { ConfirmModal } from '../components/common/ConfirmModal';
import { EmptyState } from '../components/common/EmptyState';
import { LoadingSpinner } from '../components/common/LoadingSpinner';
import { StatusBadge } from '../components/common/StatusBadge';
import { Toast } from '../components/common/Toast';
import { downloadProtectedFile, extractApiError, formatDateTime } from '../services/api';
import { detectionService } from '../services/detectionService';
import { reportService } from '../services/reportService';

export function DetectionHistoryPage() {
  const [data, setData] = useState({ items: [], total: 0, page: 1, total_pages: 1 });
  const [search, setSearch] = useState('');
  const [sourceFilter, setSourceFilter] = useState('All');
  const [statusFilter, setStatusFilter] = useState('All');
  const [startDate, setStartDate] = useState('');
  const [endDate, setEndDate] = useState('');
  const [page, setPage] = useState(1);
  const [loading, setLoading] = useState(true);
  const [detail, setDetail] = useState(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [deleteTarget, setDeleteTarget] = useState(null);
  const [selectedIds, setSelectedIds] = useState([]);
  const [bulkModal, setBulkModal] = useState(null); // null | 'selected' | 'all'
  const [exporting, setExporting] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [error, setError] = useState('');
  const [toast, setToast] = useState(null);

  const fetchHistory = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const res = await detectionService.getHistory({
        search: search.trim() || undefined,
        detection_type: sourceFilter !== 'All' ? sourceFilter : undefined,
        violation_status: statusFilter !== 'All' ? statusFilter : undefined,
        start_date: startDate || undefined,
        end_date: endDate || undefined,
        page,
        page_size: 15,
      });
      setData(res);
      setSelectedIds([]);
    } catch (err) {
      setError(extractApiError(err, 'Failed to fetch detection history.'));
    } finally {
      setLoading(false);
    }
  }, [search, sourceFilter, statusFilter, startDate, endDate, page]);

  useEffect(() => {
    const timer = setTimeout(() => {
      fetchHistory();
    }, 200);
    return () => clearTimeout(timer);
  }, [fetchHistory]);

  const openDetail = async (recordId) => {
    setDetailLoading(true);
    try {
      const res = await detectionService.getHistoryDetail(recordId);
      setDetail(res);
    } catch (err) {
      setToast({ type: 'error', message: extractApiError(err, 'Failed to load record details.') });
    } finally {
      setDetailLoading(false);
    }
  };

  const confirmDelete = async () => {
    setDeleting(true);
    try {
      if (bulkModal === 'selected') {
        const res = await detectionService.bulkDeleteHistory(selectedIds);
        setToast({ type: 'success', message: res.message || 'Selected records deleted.' });
        setBulkModal(null);
        setSelectedIds([]);
        if (detail && selectedIds.includes(detail.id)) setDetail(null);
      } else if (bulkModal === 'all') {
        const res = await detectionService.clearHistory({
          detection_type: sourceFilter !== 'All' ? sourceFilter : undefined,
          violation_status: statusFilter !== 'All' ? statusFilter : undefined,
          start_date: startDate || undefined,
          end_date: endDate || undefined,
        });
        setToast({ type: 'success', message: res.message || 'Matching records deleted.' });
        setBulkModal(null);
        setSelectedIds([]);
        setDetail(null);
        setPage(1);
      } else if (deleteTarget) {
        await detectionService.deleteHistoryRecord(deleteTarget.id);
        setToast({ type: 'success', message: `Detection record #${deleteTarget.id} deleted.` });
        if (detail?.id === deleteTarget.id) setDetail(null);
        setDeleteTarget(null);
      }
      window.dispatchEvent(new Event('shdms:alerts-updated'));
      fetchHistory();
    } catch (err) {
      setToast({ type: 'error', message: extractApiError(err, 'Failed to delete record(s).') });
    } finally {
      setDeleting(false);
    }
  };

  const handleExport = async (format) => {
    setExporting(true);
    try {
      await reportService.exportReport(
        {
          start_date: startDate || undefined,
          end_date: endDate || undefined,
          detection_type: sourceFilter !== 'All' ? sourceFilter : undefined,
        },
        format
      );
      setToast({ type: 'success', message: `Detection history exported as ${format.toUpperCase()}.` });
    } catch (err) {
      setToast({ type: 'error', message: extractApiError(err, `Failed to export ${format.toUpperCase()}.`) });
    } finally {
      setExporting(false);
    }
  };

  const pageIds = data.items.map((item) => item.id);
  const allPageSelected = pageIds.length > 0 && pageIds.every((id) => selectedIds.includes(id));

  const toggleSelectAll = () => {
    if (allPageSelected) {
      setSelectedIds([]);
    } else {
      setSelectedIds(pageIds);
    }
  };

  const toggleSelectOne = (id) => {
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id]
    );
  };

  const handleDownload = async (url, fallbackName) => {
    try {
      const filename = url.split('/').pop() || fallbackName;
      await downloadProtectedFile(url, filename);
    } catch (err) {
      setToast({ type: 'error', message: extractApiError(err, 'Failed to download media.') });
    }
  };

  return (
    <div className="space-y-6">
      {/* Filter Toolbar */}
      <div className="bg-white rounded-xl border border-slate-200 p-4 shadow-sm grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-6 gap-3">
        <div className="relative lg:col-span-2">
          <Search className="h-4 w-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setPage(1);
            }}
            placeholder="Search by ID, source, or status..."
            className="w-full pl-9 pr-3 py-2 rounded-lg border border-slate-300 text-xs focus:outline-none focus:ring-2 focus:ring-orange-500"
          />
        </div>

        <select
          value={sourceFilter}
          onChange={(e) => {
            setSourceFilter(e.target.value);
            setPage(1);
          }}
          className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-semibold text-slate-700 focus:outline-none focus:ring-2 focus:ring-orange-500"
        >
          <option value="All">All Sources</option>
          <option value="Image">Image</option>
          <option value="Video">Video</option>
          <option value="Live Camera">Live Camera</option>
        </select>

        <select
          value={statusFilter}
          onChange={(e) => {
            setStatusFilter(e.target.value);
            setPage(1);
          }}
          className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-semibold text-slate-700 focus:outline-none focus:ring-2 focus:ring-orange-500"
        >
          <option value="All">All Statuses</option>
          <option value="Compliant">Compliant</option>
          <option value="Violation">Violation</option>
          <option value="Uncertain">Uncertain</option>
          <option value="No Workers Detected">No Workers Detected</option>
        </select>

        <input
          type="date"
          value={startDate}
          onChange={(e) => {
            setStartDate(e.target.value);
            setPage(1);
          }}
          aria-label="Start date"
          className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-700 focus:outline-none focus:ring-2 focus:ring-orange-500"
        />

        <div className="flex gap-2">
          <input
            type="date"
            value={endDate}
            onChange={(e) => {
              setEndDate(e.target.value);
              setPage(1);
            }}
            aria-label="End date"
            className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-700 focus:outline-none focus:ring-2 focus:ring-orange-500"
          />
          <button
            type="button"
            onClick={fetchHistory}
            className="px-2.5 rounded-lg border border-slate-300 hover:bg-slate-100 text-slate-600 cursor-pointer shrink-0"
            title="Refresh history"
          >
            <RefreshCw className={`h-4 w-4 ${loading ? 'animate-spin' : ''}`} />
          </button>
        </div>
      </div>

      {/* Bulk Delete & Export Action Bar */}
      <div className="bg-white rounded-xl border border-slate-200 px-4 py-3 shadow-sm flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-semibold text-slate-600">
            {data.total} record(s)
            {selectedIds.length > 0 && (
              <span className="ml-2 text-orange-600">• {selectedIds.length} selected</span>
            )}
          </span>
          {selectedIds.length > 0 && (
            <button
              type="button"
              onClick={() => setBulkModal('selected')}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-red-600 hover:bg-red-700 text-white text-xs font-semibold cursor-pointer"
            >
              <Trash2 className="h-3.5 w-3.5" />
              Delete Selected ({selectedIds.length})
            </button>
          )}
          <button
            type="button"
            disabled={data.total === 0}
            onClick={() => setBulkModal('all')}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-red-200 text-red-700 hover:bg-red-50 disabled:opacity-40 text-xs font-semibold cursor-pointer disabled:cursor-not-allowed"
          >
            <Trash2 className="h-3.5 w-3.5" />
            {sourceFilter !== 'All' || statusFilter !== 'All' || startDate || endDate
              ? 'Delete Filtered'
              : 'Clear All Data'}
          </button>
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
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800 flex items-center gap-2">
          <AlertTriangle className="h-4 w-4 text-red-600 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* History Table */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
        {loading ? (
          <LoadingSpinner label="Loading detection history..." />
        ) : data.items.length === 0 ? (
          <EmptyState
            icon={History}
            title="No detection records found"
            description="No records match your current filters. Run detections or clear filter dates."
          />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm text-left">
              <thead className="bg-slate-50 text-xs uppercase tracking-wider text-slate-500 border-b border-slate-200">
                <tr>
                  <th className="px-4 py-3 w-10">
                    <input
                      type="checkbox"
                      aria-label="Select all records on page"
                      checked={allPageSelected}
                      onChange={toggleSelectAll}
                      className="rounded border-slate-300 text-orange-500 focus:ring-orange-500 cursor-pointer"
                    />
                  </th>
                  <th className="px-4 py-3 font-semibold">ID</th>
                  <th className="px-4 py-3 font-semibold">Date & Time</th>
                  <th className="px-4 py-3 font-semibold">Source</th>
                  <th className="px-4 py-3 font-semibold">Workers</th>
                  <th className="px-4 py-3 font-semibold">Helmet</th>
                  <th className="px-4 py-3 font-semibold">No Helmet</th>
                  <th className="px-4 py-3 font-semibold">Compliance</th>
                  <th className="px-4 py-3 font-semibold">Status</th>
                  <th className="px-4 py-3 font-semibold text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {data.items.map((rec) => {
                  const dt = formatDateTime(rec.created_at);
                  return (
                    <tr key={rec.id} className="hover:bg-slate-50 transition-colors">
                      <td className="px-4 py-3">
                        <input
                          type="checkbox"
                          aria-label={`Select record ${rec.id}`}
                          checked={selectedIds.includes(rec.id)}
                          onChange={() => toggleSelectOne(rec.id)}
                          className="rounded border-slate-300 text-orange-500 focus:ring-orange-500 cursor-pointer"
                        />
                      </td>
                      <td className="px-4 py-3 font-bold text-slate-900">#{rec.id}</td>
                      <td className="px-4 py-3 text-xs text-slate-600 whitespace-nowrap">
                        <div className="font-medium text-slate-800">{dt.date}</div>
                        <div className="text-slate-400">{dt.time}</div>
                      </td>
                      <td className="px-4 py-3">
                        <StatusBadge value={rec.detection_type} />
                      </td>
                      <td className="px-4 py-3 font-semibold text-slate-800">{rec.total_workers}</td>
                      <td className="px-4 py-3 font-semibold text-emerald-700">{rec.helmet_count}</td>
                      <td className="px-4 py-3 font-semibold text-red-700">{rec.no_helmet_count}</td>
                      <td className="px-4 py-3 font-semibold text-slate-800">
                        {Number(rec.compliance_percentage).toFixed(1)}%
                      </td>
                      <td className="px-4 py-3">
                        <StatusBadge value={rec.violation_status} />
                      </td>
                      <td className="px-4 py-3 text-right whitespace-nowrap">
                        <div className="inline-flex items-center gap-1.5">
                          <button
                            type="button"
                            onClick={() => openDetail(rec.id)}
                            className="p-1.5 rounded-lg border border-slate-200 text-slate-600 hover:bg-slate-100 hover:text-slate-900 cursor-pointer"
                            title="View detection details"
                          >
                            <Eye className="h-4 w-4" />
                          </button>
                          <button
                            type="button"
                            onClick={() => setDeleteTarget(rec)}
                            className="p-1.5 rounded-lg border border-red-200 text-red-600 hover:bg-red-50 cursor-pointer"
                            title="Delete record"
                          >
                            <Trash2 className="h-4 w-4" />
                          </button>
                        </div>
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

      {/* Record Detail Modal */}
      {(detail || detailLoading) && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-950/70 backdrop-blur-xs">
          <div className="bg-white rounded-2xl border border-slate-200 shadow-2xl w-full max-w-3xl max-h-[90vh] overflow-y-auto">
            {detailLoading && !detail ? (
              <LoadingSpinner label="Loading detection details..." />
            ) : (
              detail && (
                <>
                  <div className="px-6 py-4 border-b border-slate-100 flex items-center justify-between sticky top-0 bg-white z-10">
                    <div>
                      <h3 className="text-base font-bold text-slate-900">
                        Detection Record #{detail.id}
                      </h3>
                      <p className="text-xs text-slate-500">
                        {detail.detection_type} • {formatDateTime(detail.created_at).full}
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={() => setDetail(null)}
                      className="text-slate-400 hover:text-slate-700 p-1 rounded-lg cursor-pointer"
                    >
                      <X className="h-5 w-5" />
                    </button>
                  </div>

                  <div className="p-6 space-y-5">
                    <div className="rounded-xl overflow-hidden border border-slate-200 bg-slate-950 aspect-video flex items-center justify-center">
                      {detail.detection_type === 'Video' ? (
                        <AuthVideo src={detail.processed_file_url} className="w-full h-full" />
                      ) : (
                        <AuthImage
                          src={detail.processed_file_url}
                          alt={`Processed output #${detail.id}`}
                          className="max-h-full max-w-full object-contain"
                          fallbackText="No processed image available"
                        />
                      )}
                    </div>

                    <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 text-xs">
                      <div className="rounded-lg bg-slate-50 p-3 border border-slate-200">
                        <p className="text-slate-500">Total Workers</p>
                        <p className="text-lg font-bold text-slate-900">{detail.total_workers}</p>
                      </div>
                      <div className="rounded-lg bg-emerald-50 p-3 border border-emerald-200">
                        <p className="text-emerald-700">Helmet</p>
                        <p className="text-lg font-bold text-emerald-800">{detail.helmet_count}</p>
                      </div>
                      <div className="rounded-lg bg-red-50 p-3 border border-red-200">
                        <p className="text-red-700">No Helmet</p>
                        <p className="text-lg font-bold text-red-800">{detail.no_helmet_count}</p>
                      </div>
                      <div className="rounded-lg bg-amber-50 p-3 border border-amber-200">
                        <p className="text-amber-700">Uncertain</p>
                        <p className="text-lg font-bold text-amber-800">{detail.uncertain_count || 0}</p>
                      </div>
                      <div className="rounded-lg bg-slate-50 p-3 border border-slate-200">
                        <p className="text-slate-500">Compliance</p>
                        <p className="text-lg font-bold text-slate-900">
                          {Number(detail.compliance_percentage).toFixed(1)}%
                        </p>
                      </div>
                    </div>

                    {detail.alerts?.length > 0 && (
                      <div>
                        <h4 className="text-xs font-bold uppercase tracking-wider text-slate-500 mb-2">
                          Linked Safety Alerts ({detail.alerts.length})
                        </h4>
                        <div className="space-y-2">
                          {detail.alerts.map((al) => (
                            <div
                              key={al.id}
                              className="flex items-center justify-between gap-3 rounded-lg border border-red-100 bg-red-50/50 px-3 py-2 text-xs"
                            >
                              <span className="font-medium text-red-900">
                                Alert #{al.id}: {al.alert_message}
                              </span>
                              <StatusBadge value={al.alert_status} />
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>

                  <div className="px-6 py-4 bg-slate-50 border-t border-slate-100 flex flex-wrap justify-between gap-3">
                    <StatusBadge value={detail.violation_status} />
                    <div className="flex gap-2">
                      {detail.processed_file_url && (
                        <button
                          type="button"
                          onClick={() =>
                            handleDownload(
                              detail.processed_file_url,
                              `detection_${detail.id}.${detail.detection_type === 'Video' ? 'mp4' : 'jpg'}`
                            )
                          }
                          className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold cursor-pointer"
                        >
                          <Download className="h-3.5 w-3.5" />
                          Download Media
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => setDeleteTarget(detail)}
                        className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-red-600 hover:bg-red-700 text-white text-xs font-semibold cursor-pointer"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                        Delete Record
                      </button>
                    </div>
                  </div>
                </>
              )
            )}
          </div>
        </div>
      )}

      <ConfirmModal
        open={Boolean(deleteTarget || bulkModal)}
        title={
          bulkModal === 'selected'
            ? `Delete ${selectedIds.length} Selected Record(s)?`
            : bulkModal === 'all'
              ? 'Delete Matching Detection Data?'
              : `Delete Record #${deleteTarget?.id}?`
        }
        message={
          bulkModal === 'selected'
            ? 'This will permanently delete the selected detection records, their linked safety alerts, and stored media files from disk.'
            : bulkModal === 'all'
              ? 'This will permanently delete all detection records matching your current filters (or all records if no filters are active), linked safety alerts, and stored media files from disk.'
              : 'This will permanently delete this detection record, any linked safety alerts, and stored media files from disk. This action cannot be undone.'
        }
        loading={deleting}
        onConfirm={confirmDelete}
        onCancel={() => {
          setDeleteTarget(null);
          setBulkModal(null);
        }}
      />

      <Toast message={toast?.message} type={toast?.type} onClose={() => setToast(null)} />
    </div>
  );
}
