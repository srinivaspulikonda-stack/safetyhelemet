import {
  BarElement,
  CategoryScale,
  Chart as ChartJS,
  Legend,
  LinearScale,
  Tooltip,
} from 'chart.js';
import { Bar } from 'react-chartjs-2';
import { BarChart3 } from 'lucide-react';

ChartJS.register(CategoryScale, LinearScale, BarElement, Tooltip, Legend);

export function DailyViolationBarChart({ points = [] }) {
  const hasAny = points.some(
    (p) => (p.violations || 0) > 0 || (p.no_helmet_count || 0) > 0 || (p.helmet_count || 0) > 0
  );

  if (!points.length || !hasAny) {
    return (
      <div className="h-64 flex flex-col items-center justify-center text-slate-400 gap-2">
        <BarChart3 className="h-9 w-9 text-slate-300" />
        <p className="text-sm font-medium text-slate-500">No daily violations recorded</p>
        <p className="text-xs text-slate-400 text-center max-w-xs">
          Daily helmet compliance and violation bars populate automatically from database logs.
        </p>
      </div>
    );
  }

  const data = {
    labels: points.map((p) => {
      const dt = new Date(`${p.date}T00:00:00`);
      return Number.isNaN(dt.getTime())
        ? p.date
        : dt.toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
    }),
    datasets: [
      {
        label: 'No-Helmet Violations',
        data: points.map((p) => p.no_helmet_count),
        backgroundColor: '#dc2626',
        borderRadius: 6,
        maxBarThickness: 32,
      },
      {
        label: 'Helmet Compliant',
        data: points.map((p) => p.helmet_count),
        backgroundColor: '#16a34a',
        borderRadius: 6,
        maxBarThickness: 32,
      },
    ],
  };

  const options = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
      legend: {
        position: 'bottom',
        labels: {
          usePointStyle: true,
          padding: 16,
          font: { size: 12, weight: '600' },
          color: '#334155',
        },
      },
    },
    scales: {
      x: {
        grid: { display: false },
        ticks: { color: '#64748b', font: { size: 11 } },
      },
      y: {
        beginAtZero: true,
        ticks: { precision: 0, color: '#64748b', font: { size: 11 } },
        grid: { color: '#e2e8f0' },
      },
    },
  };

  return (
    <div className="h-64">
      <Bar data={data} options={options} />
    </div>
  );
}
