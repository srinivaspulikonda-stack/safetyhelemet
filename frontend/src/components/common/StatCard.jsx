export function StatCard({ title, value, subtitle, icon: Icon, accent = 'navy', badge }) {
  const accents = {
    navy: {
      iconBg: 'bg-slate-900 text-white',
      border: 'border-slate-200',
      valueColor: 'text-slate-900',
    },
    orange: {
      iconBg: 'bg-orange-500 text-white',
      border: 'border-orange-200',
      valueColor: 'text-slate-900',
    },
    green: {
      iconBg: 'bg-emerald-600 text-white',
      border: 'border-emerald-200',
      valueColor: 'text-emerald-700',
    },
    red: {
      iconBg: 'bg-red-600 text-white',
      border: 'border-red-200',
      valueColor: 'text-red-700',
    },
    amber: {
      iconBg: 'bg-amber-500 text-white',
      border: 'border-amber-200',
      valueColor: 'text-amber-700',
    },
  };

  const style = accents[accent] || accents.navy;

  return (
    <div
      className={`bg-white rounded-xl border ${style.border} p-5 shadow-sm hover:shadow-md transition-shadow flex flex-col justify-between gap-4`}
    >
      <div className="flex items-start justify-between gap-2.5">
        <div className="min-w-0 flex-1">
          <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500 leading-snug">
            {title}
          </p>
          <p className={`mt-2 text-2xl sm:text-3xl font-bold tracking-tight ${style.valueColor}`}>{value}</p>
        </div>
        {Icon && (
          <div className={`shrink-0 h-10 w-10 rounded-lg flex items-center justify-center ${style.iconBg}`}>
            <Icon className="h-5 w-5" />
          </div>
        )}
      </div>
      {(subtitle || badge) && (
        <div className="flex items-center justify-between gap-2 pt-3 border-t border-slate-100">
          <span className="text-xs text-slate-500 truncate">{subtitle}</span>
          {badge}
        </div>
      )}
    </div>
  );
}
