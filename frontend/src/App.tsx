import { Navigate, Route, Routes } from 'react-router-dom';
import { AppShell } from '@/components/layout/AppShell';
import Dashboard from '@/pages/Dashboard';
import ImageAnalysis from '@/pages/ImageAnalysis';
import LiveCamera from '@/pages/LiveCamera';
import VideoAnalysis from '@/pages/VideoAnalysis';

export default function App() {
  return (
    <Routes>
      <Route element={<AppShell />}>
        <Route index element={<Dashboard />} />
        <Route path="image" element={<ImageAnalysis />} />
        <Route path="live" element={<LiveCamera />} />
        <Route path="video" element={<VideoAnalysis />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Route>
    </Routes>
  );
}
