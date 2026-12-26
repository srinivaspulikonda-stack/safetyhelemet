import { Menu, ShieldCheck, UserCircle2 } from 'lucide-react';
import { useLocation } from 'react-router-dom';
import { useAuth } from '../../hooks/useAuth';

const PAGE_TITLES = {
  '/dashboard': {
    title: 'Safety Operations Dashboard',
    subtitle: 'Live compliance metrics and detection activity from database records',
  },
  '/image-detection': {
    title: 'Image-Based Helmet Detection',
    subtitle: 'Upload JPG, JPEG, or PNG images for YOLOv8 worker helmet inspection',
  },
  '/video-detection': {
    title: 'Video-Based Helmet Detection',
    subtitle: 'Frame-by-frame OpenCV & YOLOv8 processing with tracked counts and alerts',
  },
  '/live-camera': {
    title: 'Real-Time Live Camera Detection',
    subtitle: 'Monitor webcam streams with helmet and vehicle capture alerts',
  },
  '/vehicles': {
    title: 'Bike Number Plates & Fine Filing',
    subtitle: 'Enhanced motorcycle license plates, OCR verification, and challan filing evidence',
  },
  '/alerts': {
    title: 'Safety Alerts Management',
    subtitle: 'Track, review, and resolve no-helmet safety violations',
  },
  '/history': {
    title: 'Detection History',
    subtitle: 'Search, filter, inspect, and manage historical detection records',
  },
  '/reports': {
    title: 'Reports & Analytics',
    subtitle: 'Generate daily, weekly, and monthly safety compliance reports and export CSV',
  },
};

export function TopBar({ onMenuClick, modelConfigured }) {
  const { admin } = useAuth();
  const location = useLocation();
  const meta = PAGE_TITLES[location.pathname] || {
    title: 'Safety Helmet Detection and Monitoring System',
    subtitle: 'Administrator Monitoring Console',
  };

  return (
    <header className="sticky top-0 z-20 h-16 bg-white/95 backdrop-blur-xs border-b border-slate-200 px-4 sm:px-6 flex items-center justify-between gap-4">
      <div className="flex items-center gap-3 min-w-0">
        <button
          type="button"
          onClick={onMenuClick}
          className="lg:hidden p-2 -ml-2 rounded-lg text-slate-600 hover:bg-slate-100 hover:text-slate-900 cursor-pointer"
          aria-label="Open navigation menu"
        >
          <Menu className="h-5 w-5" />
        </button>
        <div className="min-w-0">
          <h1 className="text-base sm:text-lg font-bold text-slate-900 truncate">{meta.title}</h1>
          <p className="hidden sm:block text-xs text-slate-500 truncate">{meta.subtitle}</p>
        </div>
      </div>

      <div className="flex items-center gap-3 shrink-0">
        {modelConfigured !== null && (
          <span
            className={`hidden md:inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold border ${
              modelConfigured
                ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                : 'bg-amber-50 text-amber-800 border-amber-200'
            }`}
          >
            <ShieldCheck className="h-3.5 w-3.5" />
            {modelConfigured ? 'YOLOv8 Ready' : 'Model Not Configured'}
          </span>
        )}
        <div className="flex items-center gap-2 pl-3 border-l border-slate-200">
          <UserCircle2 className="h-8 w-8 text-slate-400" />
          <div className="hidden sm:block leading-tight">
            <p className="text-xs font-bold text-slate-800">{admin?.username || 'Admin'}</p>
            <p className="text-[11px] text-slate-500">Administrator</p>
          </div>
        </div>
      </div>
    </header>
  );
}
