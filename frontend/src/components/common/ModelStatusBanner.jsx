import { AlertTriangle, CheckCircle2, ChevronDown, ChevronUp, RefreshCw } from 'lucide-react';
import { useState } from 'react';

export function ModelStatusBanner({ status, loading, onRefresh, compact = false }) {
  const [expanded, setExpanded] = useState(false);

  if (loading && !status) {
    return null;
  }

  if (!status) {
    return null;
  }

  if (status.model_configured) {
    if (compact) return null;
    return (
      <div className="rounded-xl border border-emerald-200 bg-emerald-50/80 px-4 py-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5 text-emerald-900">
          <CheckCircle2 className="h-5 w-5 text-emerald-600 shrink-0" />
          <div className="text-sm">
            <span className="font-semibold">YOLO Model Active</span>
            <span className="text-emerald-700 ml-2">
              {status.model_path} • {status.device.toUpperCase()}
              {status.tracker_type && <> • Tracker: {status.tracker_type}</>}
              {status.mapped_helmet_classes?.length > 0 && (
                <>
                  {' '}
                  • Classes: {[...status.mapped_helmet_classes, ...status.mapped_no_helmet_classes].join(', ')}
                </>
              )}
              {status.enable_plate_features !== false && (
                <>
                  {' '}
                  • Plates:{' '}
                  {status.plate_model_configured ? 'Ready' : 'Not Configured'}
                  {' / OCR: '}
                  {status.ocr_available ? 'Ready' : 'Unavailable'}
                </>
              )}
            </span>
          </div>
        </div>
        <button
          type="button"
          onClick={onRefresh}
          className="inline-flex items-center gap-1.5 text-xs font-semibold text-emerald-800 hover:text-emerald-950 bg-white border border-emerald-200 rounded-lg px-2.5 py-1.5 transition-colors cursor-pointer"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Recheck
        </button>
      </div>
    );
  }

  return (
    <div className="rounded-xl border border-amber-300 bg-amber-50 p-4 shadow-sm">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex items-start gap-3 min-w-0">
          <div className="h-9 w-9 rounded-lg bg-amber-500/15 text-amber-700 flex items-center justify-center shrink-0 mt-0.5">
            <AlertTriangle className="h-5 w-5" />
          </div>
          <div className="min-w-0">
            <h3 className="text-sm font-bold text-amber-950">
              YOLOv8 Model Not Configured ({status.model_path})
            </h3>
            <p className="mt-1 text-xs text-amber-900/90 leading-relaxed">{status.message}</p>
          </div>
        </div>
        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() => setExpanded((prev) => !prev)}
            className="inline-flex items-center gap-1 text-xs font-semibold text-amber-900 bg-white hover:bg-amber-100 border border-amber-300 rounded-lg px-3 py-1.5 transition-colors cursor-pointer"
          >
            {expanded ? 'Hide Setup' : 'Setup Guide'}
            {expanded ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
          </button>
          <button
            type="button"
            onClick={onRefresh}
            disabled={loading}
            className="inline-flex items-center gap-1.5 text-xs font-semibold text-white bg-amber-600 hover:bg-amber-700 disabled:opacity-60 rounded-lg px-3 py-1.5 transition-colors cursor-pointer"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            Recheck Model
          </button>
        </div>
      </div>

      {expanded && status.instructions?.length > 0 && (
        <div className="mt-4 pt-3 border-t border-amber-200/80">
          <p className="text-xs font-semibold uppercase tracking-wider text-amber-900 mb-2">
            How to Configure Trained Weights (best.pt)
          </p>
          <ol className="list-decimal list-inside space-y-1.5 text-xs text-amber-950 leading-relaxed">
            {status.instructions.map((step, idx) => (
              <li key={idx}>{step}</li>
            ))}
          </ol>
        </div>
      )}
    </div>
  );
}
