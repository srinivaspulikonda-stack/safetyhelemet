import {
  AlertTriangle,
  ArrowRight,
  BellRing,
  HardHat,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Users,
} from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { DailyViolationBarChart } from '../components/charts/DailyViolationBarChart';
import { HelmetPieChart } from '../components/charts/HelmetPieChart';
import { WeeklyStatsChart } from '../components/charts/WeeklyStatsChart';
import { EmptyState } from '../components/common/EmptyState';
import { LoadingSpinner } from '../components/common/LoadingSpinner';
import { ModelStatusBanner } from '../components/common/ModelStatusBanner';
import { StatCard } from '../components/common/StatCard';
import { StatusBadge } from '../components/common/StatusBadge';
import { useModelStatus } from '../hooks/useModelStatus';
import { extractApiError, formatDateTime } from '../services/api';
import { dashboardService } from '../services/dashboardService';

export function DashboardPage() {
  const [stats, setStats] = useState(null);
  const [activity, setActivity] = useState({ recent_detections: [], recent_alerts: [] });
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const modelState = useModelStatus();

  const loadDashboard = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const [statsData, activityData] = await Promise.all([
        dashboardService.getStatistics(),
        dashboardService.getRecentActivity(8),
      ]);
      setStats(statsData);
      setActivity(activityData);
    } catch (err) {
      setError(extractApiError(err, 'Failed to load dashboard statistics.'));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadDashboard();
  }, [loadDashboard]);

  if (loading && !stats) {
    return <LoadingSpinner label="Loading safety dashboard statistics..." />;
  }

  const complianceValue = stats ? `${Number(stats.safety_compliance_percentage).toFixed(1)}%` : '0.0%';

  return (
    <div className="space-y-6">
      <ModelStatusBanner
        status={modelState.status}
        loading={modelState.loading}
        onRefresh={modelState.refresh}
        compact
      />

      {error && (
        <div className="rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800 flex items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 text-red-600 shrink-0" />
            <span>{error}</span>
          </div>
          <button
            type="button"
            onClick={loadDashboard}
            className="text-xs font-semibold text-red-700 hover:text-red-900 underline cursor-pointer"
          >
            Retry
          </button>
        </div>
      )}

      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <p className="text-sm text-slate-600">
            All metrics are computed strictly from stored database detection records.
          </p>
        </div>
        <button
          type="button"
          onClick={() => {
            loadDashboard();
            modelState.refresh();
          }}
          disabled={loading}
          className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg bg-white border border-slate-200 text-xs font-semibold text-slate-700 hover:bg-slate-50 shadow-xs transition-colors cursor-pointer"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
          Refresh Data
        </button>
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-5 gap-4">
        <StatCard
          title="Total Workers Detected"
          value={stats?.total_workers_detected ?? 0}
          subtitle={`${stats?.total_detections ?? 0} detection scans`}
          icon={Users}
          accent="navy"
        />
        <StatCard
          title="Helmet Detections"
          value={stats?.total_helmet_detections ?? 0}
          subtitle="Compliant workers"
          icon={HardHat}
          accent="green"
        />
        <StatCard
          title="No-Helmet Detections"
          value={stats?.total_no_helmet_detections ?? 0}
          subtitle={`${stats?.total_uncertain_detections ?? 0} uncertain`}
          icon={ShieldAlert}
          accent="red"
        />
        <StatCard
          title="Safety Violations"
          value={stats?.total_safety_violations ?? 0}
          subtitle={`${stats?.pending_alerts_count ?? 0} pending alerts`}
          icon={AlertTriangle}
          accent="orange"
        />
        <StatCard
          title="Safety Compliance"
          value={complianceValue}
          subtitle="(Helmets / Total Workers) × 100"
          icon={ShieldCheck}
          accent={
            (stats?.total_workers_detected ?? 0) === 0
              ? 'navy'
              : (stats?.safety_compliance_percentage ?? 0) >= 80
                ? 'green'
                : 'amber'
          }
        />
      </div>

      {/* Charts Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
          <h2 className="text-sm font-bold text-slate-900">Helmet vs No-Helmet</h2>
          <p className="text-xs text-slate-500 mt-0.5 mb-4">Cumulative worker PPE breakdown</p>
          <HelmetPieChart
            helmetCount={stats?.total_helmet_detections ?? 0}
            noHelmetCount={stats?.total_no_helmet_detections ?? 0}
            uncertainCount={stats?.total_uncertain_detections ?? 0}
          />
        </div>

        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm lg:col-span-2">
          <h2 className="text-sm font-bold text-slate-900">Daily Violations (Last 7 Days)</h2>
          <p className="text-xs text-slate-500 mt-0.5 mb-4">
            Daily helmet-compliant vs no-helmet violation counts
          </p>
          <DailyViolationBarChart points={stats?.daily_violations || []} />
        </div>
      </div>

      {/* Weekly statistics + Recent Alerts */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm xl:col-span-2">
          <div className="flex items-center justify-between gap-2 mb-4">
            <div>
              <h2 className="text-sm font-bold text-slate-900">Weekly Detection Statistics</h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Last 4 rolling weekly windows from database history
              </p>
            </div>
            <Link
              to="/reports"
              className="inline-flex items-center gap-1 text-xs font-semibold text-orange-600 hover:text-orange-700"
            >
              Full Reports <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </div>
          <WeeklyStatsChart weeks={stats?.weekly_statistics || []} />
        </div>

        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm flex flex-col">
          <div className="flex items-center justify-between gap-2 mb-4">
            <div>
              <h2 className="text-sm font-bold text-slate-900">Recent Safety Alerts</h2>
              <p className="text-xs text-slate-500 mt-0.5">Latest no-helmet warnings</p>
            </div>
            <Link
              to="/alerts"
              className="inline-flex items-center gap-1 text-xs font-semibold text-orange-600 hover:text-orange-700"
            >
              View All <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </div>

          {activity.recent_alerts.length === 0 ? (
            <EmptyState
              icon={BellRing}
              title="No safety alerts"
              description="Alerts are automatically recorded whenever a worker is detected without a helmet."
            />
          ) : (
            <div className="space-y-3 overflow-y-auto max-h-72 pr-1">
              {activity.recent_alerts.map((alert) => {
                const dt = formatDateTime(alert.created_at);
                return (
                  <div
                    key={alert.id}
                    className="rounded-lg border border-red-100 bg-red-50/40 p-3 hover:border-red-200 transition-colors"
                  >
                    <div className="flex items-start justify-between gap-2">
                      <span className="text-xs font-bold text-red-900">Alert #{alert.id}</span>
                      <StatusBadge value={alert.alert_status} />
                    </div>
                    <p className="mt-1 text-xs text-red-800 font-medium leading-snug">
                      {alert.alert_message}
                    </p>
                    <div className="mt-2 flex items-center justify-between text-[11px] text-slate-500">
                      <span>{alert.detection_type}</span>
                      <span>
                        {dt.date} • {dt.time}
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>

      {/* Recent Detection Activity Table */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-100 flex items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-bold text-slate-900">Recent Detection Activity</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Latest scans from Image, Video, and Live Camera modules
            </p>
          </div>
          <Link
            to="/history"
            className="inline-flex items-center gap-1 text-xs font-semibold text-orange-600 hover:text-orange-700"
          >
            Full History <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        </div>

        {activity.recent_detections.length === 0 ? (
          <EmptyState
            icon={HardHat}
            title="No detections recorded yet"
            description="Run an image, video, or live camera detection once backend/models/best.pt is configured."
            action={
              <Link
                to="/image-detection"
                className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-orange-500 hover:bg-orange-600 text-white text-xs font-semibold transition-colors"
              >
                Go to Image Detection
                <ArrowRight className="h-3.5 w-3.5" />
              </Link>
            }
          />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm text-left">
              <thead className="bg-slate-50 text-xs uppercase tracking-wider text-slate-500 border-b border-slate-200">
                <tr>
                  <th className="px-5 py-3 font-semibold">ID</th>
                  <th className="px-5 py-3 font-semibold">Date & Time</th>
                  <th className="px-5 py-3 font-semibold">Source</th>
                  <th className="px-5 py-3 font-semibold">Workers</th>
                  <th className="px-5 py-3 font-semibold">Helmet</th>
                  <th className="px-5 py-3 font-semibold">No Helmet</th>
                  <th className="px-5 py-3 font-semibold">Compliance</th>
                  <th className="px-5 py-3 font-semibold">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {activity.recent_detections.map((rec) => {
                  const dt = formatDateTime(rec.created_at);
                  return (
                    <tr key={rec.id} className="hover:bg-slate-50 transition-colors">
                      <td className="px-5 py-3 font-semibold text-slate-800">#{rec.id}</td>
                      <td className="px-5 py-3 text-xs text-slate-600 whitespace-nowrap">
                        <div>{dt.date}</div>
                        <div className="text-slate-400">{dt.time}</div>
                      </td>
                      <td className="px-5 py-3">
                        <StatusBadge value={rec.detection_type} />
                      </td>
                      <td className="px-5 py-3 font-medium text-slate-800">{rec.total_workers}</td>
                      <td className="px-5 py-3 font-semibold text-emerald-700">{rec.helmet_count}</td>
                      <td className="px-5 py-3 font-semibold text-red-700">{rec.no_helmet_count}</td>
                      <td className="px-5 py-3 font-semibold text-slate-800">
                        {Number(rec.compliance_percentage).toFixed(1)}%
                      </td>
                      <td className="px-5 py-3">
                        <StatusBadge value={rec.violation_status} />
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
