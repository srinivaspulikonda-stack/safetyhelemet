import {
  AlertTriangle,
  BarChart3,
  Download,
  FileSpreadsheet,
  HardHat,
  ShieldAlert,
  ShieldCheck,
  Trash2,
  Users,
} from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import { DailyViolationBarChart } from '../components/charts/DailyViolationBarChart';
import { HelmetPieChart } from '../components/charts/HelmetPieChart';
import { MonthlyTrendChart } from '../components/charts/MonthlyTrendChart';
import { WeeklyStatsChart } from '../components/charts/WeeklyStatsChart';
import { ConfirmModal } from '../components/common/ConfirmModal';
import { EmptyState } from '../components/common/EmptyState';
import { LoadingSpinner } from '../components/common/LoadingSpinner';
import { StatCard } from '../components/common/StatCard';
import { Toast } from '../components/common/Toast';
import { extractApiError } from '../services/api';
import { detectionService } from '../services/detectionService';
import { reportService } from '../services/reportService';

export function ReportsPage() {
  const [startDate, setStartDate] = useState('');
  const [endDate, setEndDate] = useState('');
  const [sourceFilter, setSourceFilter] = useState('All');
  const [activeTab, setActiveTab] = useState('daily');
  const [summary, setSummary] = useState(null);
  const [daily, setDaily] = useState([]);
  const [weekly, setWeekly] = useState([]);
  const [monthly, setMonthly] = useState([]);
  const [loading, setLoading] = useState(true);
  const [exporting, setExporting] = useState(false);
  const [deleteModalOpen, setDeleteModalOpen] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [error, setError] = useState('');
  const [toast, setToast] = useState(null);

  const loadReports = useCallback(async () => {
    setLoading(true);
    setError('');
    const params = {
      start_date: startDate || undefined,
      end_date: endDate || undefined,
      detection_type: sourceFilter !== 'All' ? sourceFilter : undefined,
    };
    try {
      const [sumRes, dayRes, weekRes, monthRes] = await Promise.all([
        reportService.getSummary(params),
        reportService.getDaily(params),
        reportService.getWeekly(params),
        reportService.getMonthly(params),
      ]);
      setSummary(sumRes);
      setDaily(dayRes.items || []);
      setWeekly(weekRes.items || []);
      setMonthly(monthRes.items || []);
    } catch (err) {
      setError(extractApiError(err, 'Failed to generate reports.'));
    } finally {
      setLoading(false);
    }
  }, [startDate, endDate, sourceFilter]);

  useEffect(() => {
    loadReports();
  }, [loadReports]);

  const handleExport = async (format = 'csv') => {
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
      setToast({ type: 'success', message: `${format.toUpperCase()} safety report downloaded.` });
    } catch (err) {
      setToast({ type: 'error', message: extractApiError(err, `Failed to export ${format.toUpperCase()} report.`) });
    } finally {
      setExporting(false);
    }
  };

  const confirmDeleteFiltered = async () => {
    setDeleting(true);
    try {
      const res = await detectionService.clearHistory({
        start_date: startDate || undefined,
        end_date: endDate || undefined,
        detection_type: sourceFilter !== 'All' ? sourceFilter : undefined,
      });
      setToast({ type: 'success', message: res.message || 'Filtered detection data deleted.' });
      setDeleteModalOpen(false);
      window.dispatchEvent(new Event('shdms:alerts-updated'));
      await loadReports();
    } catch (err) {
      setToast({ type: 'error', message: extractApiError(err, 'Failed to delete detection data.') });
    } finally {
      setDeleting(false);
    }
  };

  const activeRows = activeTab === 'daily' ? daily : activeTab === 'weekly' ? weekly : monthly;

  return (
    <div className="space-y-6">
      {/* Report Filter Controls */}
      <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm flex flex-wrap items-end justify-between gap-4">
        <div className="flex flex-wrap items-end gap-3">
          <div>
            <label htmlFor="report-start" className="block text-[11px] font-bold uppercase tracking-wider text-slate-500 mb-1">
              Start Date
            </label>
            <input
              id="report-start"
              type="date"
              value={startDate}
              onChange={(e) => setStartDate(e.target.value)}
              className="rounded-lg border border-slate-300 px-3 py-2 text-xs text-slate-800 focus:outline-none focus:ring-2 focus:ring-orange-500"
            />
          </div>
          <div>
            <label htmlFor="report-end" className="block text-[11px] font-bold uppercase tracking-wider text-slate-500 mb-1">
              End Date
            </label>
            <input
              id="report-end"
              type="date"
              value={endDate}
              onChange={(e) => setEndDate(e.target.value)}
              className="rounded-lg border border-slate-300 px-3 py-2 text-xs text-slate-800 focus:outline-none focus:ring-2 focus:ring-orange-500"
            />
          </div>
          <div>
            <label htmlFor="report-source" className="block text-[11px] font-bold uppercase tracking-wider text-slate-500 mb-1">
              Detection Source
            </label>
            <select
              id="report-source"
              value={sourceFilter}
              onChange={(e) => setSourceFilter(e.target.value)}
              className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-semibold text-slate-800 focus:outline-none focus:ring-2 focus:ring-orange-500"
            >
              <option value="All">All Sources</option>
              <option value="Image">Image</option>
              <option value="Video">Video</option>
              <option value="Live Camera">Live Camera</option>
            </select>
          </div>
          <button
            type="button"
            onClick={loadReports}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold transition-colors cursor-pointer"
          >
            <BarChart3 className="h-3.5 w-3.5" />
            Generate Report
          </button>
          {(startDate || endDate || sourceFilter !== 'All') && (
            <button
              type="button"
              onClick={() => {
                setStartDate('');
                setEndDate('');
                setSourceFilter('All');
              }}
              className="px-3 py-2 rounded-lg border border-slate-300 text-xs font-semibold text-slate-600 hover:bg-slate-50 cursor-pointer"
            >
              Reset
            </button>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => handleExport('csv')}
            disabled={exporting}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-orange-500 hover:bg-orange-600 disabled:opacity-60 text-white text-xs font-bold shadow-sm transition-colors cursor-pointer"
          >
            <Download className="h-4 w-4" />
            {exporting ? 'Exporting...' : 'Export CSV'}
          </button>
          <button
            type="button"
            onClick={() => handleExport('json')}
            disabled={exporting}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-slate-900 hover:bg-slate-800 disabled:opacity-60 text-white text-xs font-semibold shadow-sm transition-colors cursor-pointer"
          >
            <Download className="h-4 w-4" />
            Export JSON
          </button>
          <button
            type="button"
            disabled={(summary?.total_detections ?? 0) === 0}
            onClick={() => setDeleteModalOpen(true)}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg border border-red-200 text-red-700 hover:bg-red-50 disabled:opacity-40 text-xs font-semibold cursor-pointer disabled:cursor-not-allowed"
          >
            <Trash2 className="h-4 w-4" />
            {startDate || endDate || sourceFilter !== 'All' ? 'Delete Filtered Data' : 'Delete All Data'}
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800 flex items-center gap-2">
          <AlertTriangle className="h-4 w-4 text-red-600 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {loading && !summary ? (
        <LoadingSpinner label="Generating compliance analytics..." />
      ) : (
        <>
          {/* Summary KPI Cards */}
          <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-5 gap-4">
            <StatCard
              title="Total Detections"
              value={summary?.total_detections ?? 0}
              subtitle={`Img ${summary?.image_detections ?? 0} • Vid ${summary?.video_detections ?? 0} • Live ${summary?.live_detections ?? 0}`}
              icon={FileSpreadsheet}
              accent="navy"
            />
            <StatCard
              title="Total Workers"
              value={summary?.total_workers ?? 0}
              subtitle="Across filtered period"
              icon={Users}
              accent="orange"
            />
            <StatCard
              title="Helmet Detections"
              value={summary?.total_helmet_detections ?? 0}
              subtitle="Compliant workers"
              icon={HardHat}
              accent="green"
            />
            <StatCard
              title="Total Violations"
              value={summary?.total_violations ?? 0}
              subtitle={`${summary?.total_no_helmet_detections ?? 0} no-helmet workers`}
              icon={ShieldAlert}
              accent="red"
            />
            <StatCard
              title="Safety Compliance"
              value={`${Number(summary?.safety_compliance_percentage ?? 0).toFixed(1)}%`}
              subtitle={`Alerts: ${summary?.pending_alerts ?? 0} Pending`}
              icon={ShieldCheck}
              accent="green"
            />
          </div>

          {/* Charts */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
              <h2 className="text-sm font-bold text-slate-900">Helmet Distribution</h2>
              <p className="text-xs text-slate-500 mt-0.5 mb-4">Filtered report range</p>
              <HelmetPieChart
                helmetCount={summary?.total_helmet_detections ?? 0}
                noHelmetCount={summary?.total_no_helmet_detections ?? 0}
                uncertainCount={summary?.total_uncertain_detections ?? 0}
              />
            </div>

            <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm lg:col-span-2">
              <h2 className="text-sm font-bold text-slate-900">Daily Violation Statistics</h2>
              <p className="text-xs text-slate-500 mt-0.5 mb-4">
                Helmet vs No-Helmet counts per day
              </p>
              <DailyViolationBarChart
                points={daily.map((d) => ({
                  date: d.period,
                  helmet_count: d.helmet_count,
                  no_helmet_count: d.no_helmet_count,
                  violations: d.violations,
                }))}
              />
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
              <h2 className="text-sm font-bold text-slate-900">Weekly Violation Summary</h2>
              <p className="text-xs text-slate-500 mt-0.5 mb-4">Grouped by ISO calendar week</p>
              <WeeklyStatsChart weeks={weekly} />
            </div>

            <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
              <h2 className="text-sm font-bold text-slate-900">Monthly Compliance Trend (%)</h2>
              <p className="text-xs text-slate-500 mt-0.5 mb-4">
                Safety compliance trajectory across months
              </p>
              <MonthlyTrendChart items={monthly} />
            </div>
          </div>

          {/* Breakdown Table */}
          <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
            <div className="px-5 py-4 border-b border-slate-100 flex flex-wrap items-center justify-between gap-3">
              <h2 className="text-sm font-bold text-slate-900">Tabular Period Breakdown</h2>
              <div className="inline-flex rounded-lg border border-slate-200 bg-slate-100 p-1 gap-1">
                {['daily', 'weekly', 'monthly'].map((tab) => (
                  <button
                    key={tab}
                    type="button"
                    onClick={() => setActiveTab(tab)}
                    className={`px-3 py-1 rounded-md text-xs font-semibold capitalize transition-colors cursor-pointer ${
                      activeTab === tab
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {tab}
                  </button>
                ))}
              </div>
            </div>

            {activeRows.length === 0 ? (
              <EmptyState
                icon={FileSpreadsheet}
                title={`No ${activeTab} report data available`}
                description="Run detections or broaden your selected date filter to populate this report."
              />
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-sm text-left">
                  <thead className="bg-slate-50 text-xs uppercase tracking-wider text-slate-500 border-b border-slate-200">
                    <tr>
                      <th className="px-5 py-3 font-semibold">Period</th>
                      <th className="px-5 py-3 font-semibold">Detections</th>
                      <th className="px-5 py-3 font-semibold">Total Workers</th>
                      <th className="px-5 py-3 font-semibold">Helmet</th>
                      <th className="px-5 py-3 font-semibold">No Helmet</th>
                      <th className="px-5 py-3 font-semibold">Violation Records</th>
                      <th className="px-5 py-3 font-semibold">Compliance (%)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {activeRows.map((row) => (
                      <tr key={row.period} className="hover:bg-slate-50">
                        <td className="px-5 py-3 font-semibold text-slate-800">{row.label}</td>
                        <td className="px-5 py-3 text-slate-700">{row.detections}</td>
                        <td className="px-5 py-3 font-medium text-slate-800">{row.total_workers}</td>
                        <td className="px-5 py-3 font-semibold text-emerald-700">
                          {row.helmet_count}
                        </td>
                        <td className="px-5 py-3 font-semibold text-red-700">
                          {row.no_helmet_count}
                        </td>
                        <td className="px-5 py-3 font-semibold text-orange-700">
                          {row.violations}
                        </td>
                        <td className="px-5 py-3 font-bold text-slate-900">
                          {Number(row.compliance_percentage).toFixed(2)}%
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </>
      )}

      <ConfirmModal
        open={deleteModalOpen}
        title="Delete Detection Data?"
        message="This will permanently delete all detection records, linked safety alerts, and stored media files matching your current date and source filters. This action cannot be undone."
        loading={deleting}
        onConfirm={confirmDeleteFiltered}
        onCancel={() => setDeleteModalOpen(false)}
      />

      <Toast message={toast?.message} type={toast?.type} onClose={() => setToast(null)} />
    </div>
  );
}
