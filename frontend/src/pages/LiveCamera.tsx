import { Camera, Square } from 'lucide-react';
import { DetectionCanvas } from '@/components/detection/DetectionCanvas';
import { FrameResults } from '@/components/detection/FrameResults';
import { Button } from '@/components/ui/Button';
import { ErrorBanner } from '@/components/ui/ErrorBanner';
import { PageHeader } from '@/components/ui/PageHeader';
import { useLiveCamera, type LiveStatus } from '@/hooks/useLiveCamera';

const LABELS: Record<LiveStatus, string> = {
  idle: 'Camera off',
  starting: 'Waiting for camera permission…',
  connecting: 'Connecting to backend…',
  live: 'Connected',
  reconnecting: 'Connection lost. Reconnecting…',
};

export default function LiveCamera() {
  const { videoRef, overlayRef, status, result, error, start, stop } = useLiveCamera();
  return (
    <>
      <PageHeader icon={Camera} eyebrow="Input method 2" title="Live Camera"
        description="Check your webcam against the detection backend and see every face classified." />
      <ErrorBanner message={error} />
      <div className="space-y-5">
        <section className="surface p-4" aria-label="Camera">
          <div className="mb-3 flex items-center justify-between gap-3">
            <p role="status" className="text-sm text-fg-muted">{LABELS[status]}</p>
            {status === 'idle' ? (
              <Button onClick={start}><Camera className="h-4 w-4" aria-hidden="true" />Start camera</Button>
            ) : (
              <Button variant="secondary" onClick={stop}><Square className="h-4 w-4" aria-hidden="true" />Stop camera</Button>
            )}
          </div>
          <div className="relative h-[min(62vh,520px)] min-h-[240px] overflow-hidden rounded-lg bg-ink-900">
            <video ref={videoRef} muted playsInline aria-label="Live camera feed"
              className="absolute inset-0 h-full w-full object-contain" />
            <DetectionCanvas ref={overlayRef} />
          </div>
        </section>
        <FrameResults result={result} />
      </div>
    </>
  );
}
