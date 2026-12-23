import { useCallback, useEffect, useState } from 'react';
import { Outlet, useLocation } from 'react-router-dom';
import { alertService } from '../../services/alertService';
import { detectionService } from '../../services/detectionService';
import { Sidebar } from './Sidebar';
import { TopBar } from './TopBar';

export function AppLayout() {
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [pendingAlerts, setPendingAlerts] = useState(0);
  const [modelConfigured, setModelConfigured] = useState(null);
  const location = useLocation();

  const refreshShellStatus = useCallback(async () => {
    try {
      const [alertsRes, modelRes] = await Promise.allSettled([
        alertService.getAlerts({ status: 'Pending', page: 1, page_size: 1 }),
        detectionService.getModelStatus(),
      ]);
      if (alertsRes.status === 'fulfilled') {
        setPendingAlerts(alertsRes.value.pending_count || 0);
      }
      if (modelRes.status === 'fulfilled') {
        setModelConfigured(Boolean(modelRes.value.model_configured));
      }
    } catch {
      // Ignore transient background badge errors
    }
  }, []);

  useEffect(() => {
    refreshShellStatus();
  }, [location.pathname, refreshShellStatus]);

  useEffect(() => {
    const onAlertsUpdated = () => refreshShellStatus();
    const onModelStatusUpdated = (event) => {
      if (typeof event?.detail?.model_configured === 'boolean') {
        setModelConfigured(event.detail.model_configured);
      }
    };
    window.addEventListener('shdms:alerts-updated', onAlertsUpdated);
    window.addEventListener('shdms:model-status-updated', onModelStatusUpdated);
    return () => {
      window.removeEventListener('shdms:alerts-updated', onAlertsUpdated);
      window.removeEventListener('shdms:model-status-updated', onModelStatusUpdated);
    };
  }, [refreshShellStatus]);

  return (
    <div className="min-h-screen bg-slate-100">
      <Sidebar
        open={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
        pendingAlerts={pendingAlerts}
      />
      <div className="lg:pl-64 flex flex-col min-h-screen">
        <TopBar onMenuClick={() => setSidebarOpen(true)} modelConfigured={modelConfigured} />
        <main className="flex-1 p-4 sm:p-6 max-w-[1600px] w-full mx-auto">
          <Outlet context={{ refreshShellStatus }} />
        </main>
      </div>
    </div>
  );
}
