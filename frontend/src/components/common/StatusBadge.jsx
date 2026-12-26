const STATUS_MAP = {
  Compliant: 'bg-emerald-50 text-emerald-700 border-emerald-200',
  Helmet: 'bg-emerald-50 text-emerald-700 border-emerald-200',
  Violation: 'bg-red-50 text-red-700 border-red-200',
  'No Helmet': 'bg-red-50 text-red-700 border-red-200',
  Uncertain: 'bg-amber-50 text-amber-800 border-amber-300',
  'No Workers Detected': 'bg-slate-100 text-slate-600 border-slate-200',
  Pending: 'bg-amber-50 text-amber-800 border-amber-200',
  Reviewed: 'bg-blue-50 text-blue-700 border-blue-200',
  Resolved: 'bg-emerald-50 text-emerald-700 border-emerald-200',
  Image: 'bg-slate-100 text-slate-700 border-slate-200',
  Video: 'bg-indigo-50 text-indigo-700 border-indigo-200',
  'Live Camera': 'bg-orange-50 text-orange-700 border-orange-200',
  'Pending Review': 'bg-amber-50 text-amber-800 border-amber-200',
  'Fine Filed': 'bg-red-50 text-red-700 border-red-200',
  Dismissed: 'bg-slate-100 text-slate-600 border-slate-200',
  Motorcycle: 'bg-blue-50 text-blue-700 border-blue-200',
  Car: 'bg-sky-50 text-sky-700 border-sky-200',
  Truck: 'bg-cyan-50 text-cyan-700 border-cyan-200',
  Bus: 'bg-indigo-50 text-indigo-700 border-indigo-200',
  Bicycle: 'bg-teal-50 text-teal-700 border-teal-200',
};

export function StatusBadge({ value }) {
  const classes = STATUS_MAP[value] || 'bg-slate-100 text-slate-700 border-slate-200';
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-semibold whitespace-nowrap ${classes}`}
    >
      <span
        className={`h-1.5 w-1.5 rounded-full ${
          value === 'Violation' || value === 'No Helmet' || value === 'Fine Filed'
            ? 'bg-red-600'
            : value === 'Compliant' || value === 'Helmet' || value === 'Resolved'
              ? 'bg-emerald-600'
              : value === 'Uncertain'
                ? 'bg-amber-500'
                : value === 'Pending' || value === 'Pending Review' || value === 'Live Camera'
                  ? 'bg-orange-500'
                  : value === 'Reviewed' || value === 'Video' || ['Motorcycle', 'Car', 'Truck', 'Bus', 'Bicycle'].includes(value)
                    ? 'bg-blue-600'
                    : 'bg-slate-400'
        }`}
      />
      {value}
    </span>
  );
}
