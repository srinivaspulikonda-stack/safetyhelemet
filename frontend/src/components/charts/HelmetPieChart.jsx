import { ArcElement, Chart as ChartJS, Legend, Tooltip } from 'chart.js';
import { Doughnut } from 'react-chartjs-2';
import { PieChart } from 'lucide-react';

ChartJS.register(ArcElement, Tooltip, Legend);

export function HelmetPieChart({ helmetCount = 0, noHelmetCount = 0, uncertainCount = 0 }) {
  const total = helmetCount + noHelmetCount + uncertainCount;

  if (total === 0) {
    return (
      <div className="h-64 flex flex-col items-center justify-center text-slate-400 gap-2">
        <PieChart className="h-9 w-9 text-slate-300" />
        <p className="text-sm font-medium text-slate-500">No detection data yet</p>
        <p className="text-xs text-slate-400 text-center max-w-xs">
          Helmet vs No-Helmet vs Uncertain distribution appears after real detections are stored.
        </p>
      </div>
    );
  }

  const labels = uncertainCount > 0 ? ['Helmet', 'No Helmet', 'Uncertain'] : ['Helmet', 'No Helmet'];
  const values = uncertainCount > 0 ? [helmetCount, noHelmetCount, uncertainCount] : [helmetCount, noHelmetCount];
  const bgColors = uncertainCount > 0 ? ['#16a34a', '#dc2626', '#eab308'] : ['#16a34a', '#dc2626'];
  const hoverColors = uncertainCount > 0 ? ['#15803d', '#b91c1c', '#ca8a04'] : ['#15803d', '#b91c1c'];

  const data = {
    labels,
    datasets: [
      {
        data: values,
        backgroundColor: bgColors,
        hoverBackgroundColor: hoverColors,
        borderColor: '#ffffff',
        borderWidth: 3,
      },
    ],
  };

  const options = {
    responsive: true,
    maintainAspectRatio: false,
    cutout: '58%',
    plugins: {
      legend: {
        position: 'bottom',
        labels: {
          usePointStyle: true,
          padding: 18,
          font: { size: 12, weight: '600' },
          color: '#334155',
        },
      },
      tooltip: {
        callbacks: {
          label: (ctx) => {
            const val = Number(ctx.raw || 0);
            const pct = total > 0 ? ((val / total) * 100).toFixed(1) : '0.0';
            return ` ${ctx.label}: ${val} (${pct}%)`;
          },
        },
      },
    },
  };

  return (
    <div className="h-64 relative">
      <Doughnut data={data} options={options} />
      <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center pb-8">
        <span className="text-2xl font-bold text-slate-900">{total}</span>
        <span className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
          Workers
        </span>
      </div>
    </div>
  );
}
