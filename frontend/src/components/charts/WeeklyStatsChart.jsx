import {
  BarElement,
  CategoryScale,
  Chart as ChartJS,
  Legend,
  LinearScale,
  Tooltip,
} from 'chart.js';
import { Bar } from 'react-chartjs-2';
import { CalendarDays } from 'lucide-react';

ChartJS.register(CategoryScale, LinearScale, BarElement, Tooltip, Legend);

export function WeeklyStatsChart({ weeks = [] }) {
  const hasAny = weeks.some((w) => (w.detections || 0) > 0 || (w.total_workers || 0) > 0);

  if (!weeks.length || !hasAny) {
    return (
      <div className="h-64 flex flex-col items-center justify-center text-slate-400 gap-2">
        <CalendarDays className="h-9 w-9 text-slate-300" />
        <p className="text-sm font-medium text-slate-500">No weekly statistics yet</p>
        <p className="text-xs text-slate-400 text-center max-w-xs">
          Rolling 4-week detection counts and compliance percentages appear as records accumulate.
        </p>
      </div>
    );
  }

  const data = {
    labels: weeks.map((w) => w.week_label || w.label),
    datasets: [
      {
        label: 'Helmets Detected',
        data: weeks.map((w) => w.helmet_count),
        backgroundColor: '#0f172a',
        borderRadius: 6,
        maxBarThickness: 36,
      },
      {
        label: 'No-Helmet Detections',
        data: weeks.map((w) => w.no_helmet_count),
        backgroundColor: '#f97316',
        borderRadius: 6,
        maxBarThickness: 36,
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
