import {
  BarChart3,
  BellRing,
  Camera,
  CreditCard,
  HardHat,
  History,
  ImagePlus,
  LayoutDashboard,
  Video,
  X,
} from 'lucide-react';
import { NavLink } from 'react-router-dom';

const NAV_ITEMS = [
  { to: '/dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { to: '/image-detection', label: 'Image Detection', icon: ImagePlus },
  { to: '/video-detection', label: 'Video Detection', icon: Video },
  { to: '/live-camera', label: 'Live Camera', icon: Camera },
  { to: '/vehicles', label: 'Number Plates', icon: CreditCard },
  { to: '/alerts', label: 'Safety Alerts', icon: BellRing, showBadge: true },
  { to: '/history', label: 'Detection History', icon: History },
  { to: '/reports', label: 'Reports', icon: BarChart3 },
];

export function Sidebar({ open, onClose, pendingAlerts = 0 }) {
  const navContent = (
    <div className="flex flex-col h-full bg-slate-900 text-slate-200 select-none">
      {/* Brand */}
      <div className="h-16 px-5 flex items-center justify-between border-b border-slate-800 shrink-0">
        <div className="flex items-center gap-3 min-w-0">
          <div className="h-9 w-9 rounded-lg bg-orange-500 text-white flex items-center justify-center shadow-lg shadow-orange-500/20 shrink-0">
            <HardHat className="h-5 w-5" />
          </div>
          <div className="min-w-0">
            <p className="text-sm font-extrabold tracking-tight text-white truncate">
              HelmetGuard
            </p>
            <p className="text-[11px] font-medium text-slate-400 truncate">
              Safety Monitoring
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={onClose}
          className="lg:hidden text-slate-400 hover:text-white p-1.5 rounded-lg cursor-pointer"
          aria-label="Close navigation"
        >
          <X className="h-5 w-5" />
        </button>
      </div>

      {/* Navigation links */}
      <nav className="flex-1 px-3 py-5 space-y-1 overflow-y-auto">
        <p className="px-3 pb-2 text-[10px] font-bold uppercase tracking-widest text-slate-500">
          Monitoring Console
        </p>
        {NAV_ITEMS.map(({ to, label, icon: Icon, showBadge }) => (
          <NavLink
            key={to}
            to={to}
            onClick={onClose}
            className={({ isActive }) =>
              `group flex items-center justify-between gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-all ${
                isActive
                  ? 'bg-orange-500 text-white shadow-sm shadow-orange-500/25'
                  : 'text-slate-300 hover:bg-slate-800 hover:text-white'
              }`
            }
          >
            <span className="flex items-center gap-3 min-w-0">
              <Icon className="h-[18px] w-[18px] shrink-0" />
              <span className="truncate">{label}</span>
            </span>
            {showBadge && pendingAlerts > 0 && (
              <span className="px-2 py-0.5 text-[11px] font-bold rounded-full bg-red-600 text-white shrink-0">
                {pendingAlerts > 99 ? '99+' : pendingAlerts}
              </span>
            )}
          </NavLink>
        ))}
      </nav>
    </div>
  );

  return (
    <>
      {/* Desktop fixed sidebar */}
      <aside className="hidden lg:block fixed inset-y-0 left-0 w-64 z-30 border-r border-slate-800">
        {navContent}
      </aside>

      {/* Mobile drawer overlay */}
      {open && (
        <div className="fixed inset-0 z-40 lg:hidden">
          <div
            className="fixed inset-0 bg-slate-950/60 backdrop-blur-xs"
            onClick={onClose}
            aria-hidden="true"
          />
          <aside className="fixed inset-y-0 left-0 w-64 max-w-[85vw] z-50 shadow-2xl">
            {navContent}
          </aside>
        </div>
      )}
    </>
  );
}
