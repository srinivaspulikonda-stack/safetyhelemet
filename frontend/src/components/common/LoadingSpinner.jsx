import { Loader2 } from 'lucide-react';

export function LoadingSpinner({ label = 'Loading...', fullScreen = false }) {
  if (fullScreen) {
    return (
      <div className="min-h-screen flex flex-col items-center justify-center bg-slate-100 text-slate-700 gap-3">
        <Loader2 className="h-9 w-9 animate-spin text-orange-500" />
        <p className="text-sm font-medium">{label}</p>
      </div>
    );
  }
  return (
    <div className="flex flex-col items-center justify-center py-12 text-slate-500 gap-2.5">
      <Loader2 className="h-7 w-7 animate-spin text-orange-500" />
      <p className="text-sm font-medium">{label}</p>
    </div>
  );
}
