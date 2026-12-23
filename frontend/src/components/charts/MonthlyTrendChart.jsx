import {
  CategoryScale,
  Chart as ChartJS,
  Filler,
  Legend,
  LinearScale,
  LineElement,
  PointElement,
  Tooltip,
} from 'chart.js';
import { Line } from 'react-chartjs-2';
import { TrendingUp } from 'lucide-react';

ChartJS.register(CategoryScale, LinearScale, PointElement, LineElement, Filler, Tooltip, Legend);

export function MonthlyTrendChart({ items = [], title = 'No trend data in selected range' }) {
  if (!items.length) {
    return (
      <div className="h-64 flex flex-col items-center justify-center text-slate-400 gap-2">
        <TrendingUp className="h-9 w-9 text-slate-300" />
        <p className="text-sm font-medium text-slate-500">{title}</p>
        <p className="text-xs text-slate-400">Adjust date filters or run detections to generate trends.</p>
      </div>
    );
  }

  const data = {
    labels: items.map((item) => item.label),
    datasets: [
      {
        label: 'Safety Compliance (%)',
        data: items.map((item) => item.compliance_percentage),
        borderColor: '#16a34a',
        backgroundColor: 'rgba(22, 163, 74, 0.12)',
        fill: true,
        tension: 0.3,
        pointRadius: 4,
        pointHoverRadius: 6,
      },
    ],
  };

  const options = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
      legend: {
        position: 'bottom',
        labels: { usePointStyle: true, padding: 16, font: { size: 12, weight: '600' } },
      },
    },
    scales: {
      x: { grid: { display: false }, ticks: { color: '#64748b', font: { size: 11 } } },
      y: {
        min: 0,
        max: 100,
        ticks: {
          color: '#64748b',
          font: { size: 11 },
          callback: (val) => `${val}%`,
        },
        grid: { color: '#e2e8f0' },
      },
    },
  };

  return (
    <div className="h-64">
      <Line data={data} options={options} />
    </div>
  );
}
