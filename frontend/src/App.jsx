import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { AppLayout } from './components/layout/AppLayout';
import { AuthProvider } from './context/AuthContext';
import { DashboardPage } from './pages/DashboardPage';
import { DetectionHistoryPage } from './pages/DetectionHistoryPage';
import { ImageDetectionPage } from './pages/ImageDetectionPage';
import { LiveCameraPage } from './pages/LiveCameraPage';
import { ReportsPage } from './pages/ReportsPage';
import { SafetyAlertsPage } from './pages/SafetyAlertsPage';
import { VehiclesPage } from './pages/VehiclesPage';
import { VideoDetectionPage } from './pages/VideoDetectionPage';

export function App() {
  return (
    <AuthProvider>
      <BrowserRouter>
        <Routes>
          <Route path="/" element={<AppLayout />}>
            <Route index element={<Navigate to="/dashboard" replace />} />
            <Route path="dashboard" element={<DashboardPage />} />
            <Route path="image-detection" element={<ImageDetectionPage />} />
            <Route path="video-detection" element={<VideoDetectionPage />} />
            <Route path="live-camera" element={<LiveCameraPage />} />
            <Route path="vehicles" element={<VehiclesPage />} />
            <Route path="alerts" element={<SafetyAlertsPage />} />
            <Route path="history" element={<DetectionHistoryPage />} />
            <Route path="reports" element={<ReportsPage />} />
          </Route>
          <Route path="*" element={<Navigate to="/dashboard" replace />} />
        </Routes>
      </BrowserRouter>
    </AuthProvider>
  );
}

export default App;
