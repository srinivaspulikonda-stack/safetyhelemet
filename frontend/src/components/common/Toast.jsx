import { AlertCircle, CheckCircle2, X } from 'lucide-react';

export function Toast({ message, type = 'success', onClose }) {
  if (!message) return null;
  const isError = type === 'error';
  return (
    <div className="fixed bottom-5 right-5 z-50 max-w-sm">
      <div
        className={`flex items-center gap-3 rounded-xl px-4 py-3 shadow-xl border text-sm font-medium ${
          isError
            ? 'bg-red-950 text-red-50 border-red-800'
            : 'bg-slate-900 text-white border-slate-700'
        }`}
      >
        {isError ? (
          <AlertCircle className="h-5 w-5 text-red-400 shrink-0" />
        ) : (
          <CheckCircle2 className="h-5 w-5 text-emerald-400 shrink-0" />
        )}
        <span className="leading-snug">{message}</span>
        {onClose && (
          <button
            type="button"
            onClick={onClose}
            className="text-slate-400 hover:text-white ml-1 cursor-pointer"
          >
            <X className="h-4 w-4" />
          </button>
        )}
      </div>
    </div>
  );
}
