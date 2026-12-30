import { Video } from 'lucide-react';
import { FrameResults } from '@/components/detection/FrameResults';
import { Button } from '@/components/ui/Button';
import { ErrorBanner } from '@/components/ui/ErrorBanner';
import { PageHeader } from '@/components/ui/PageHeader';
import { useVideoAnalysis } from '@/hooks/useVideoAnalysis';
import { formatFileSize } from '@/lib/format';
import { VIDEO_EXTENSIONS } from '@/lib/stream';

export default function VideoAnalysis() {
  const { file, previewUrl, status, uploaded, frame, error, select, run, cancel } = useVideoAnalysis();
  const busy = status === 'uploading' || status === 'processing';
  const progress = status === 'uploading' ? uploaded : status === 'done' ? 1 : frame?.progress ?? null;
  const label = {
    idle: '', ready: 'Ready', uploading: 'Uploading', processing: 'Processing',
    done: 'Finished', stopped: 'Stopped',
  }[status];

  return (
    <>
      <PageHeader icon={Video} eyebrow="Input method 3" title="Video Analysis"
        description="Upload a video and watch faces detected and classified. Statistics always describe the frame on screen." />
      <ErrorBanner message={error} />
      <div className="space-y-5">
        <section className="surface space-y-3 p-4" aria-label="Video">
          <label className="block text-sm">
            <span className="mb-2 block font-medium">Choose a video (up to 500 MB)</span>
            <input type="file" accept={VIDEO_EXTENSIONS.join(',')} disabled={busy}
              onChange={(e) => {
                const next = e.target.files?.[0];
                if (next) select(next);
                e.target.value = '';
              }}
              className="w-full text-sm text-fg-muted" />
          </label>
          {file && (
            <>
              <p className="truncate text-sm text-fg-muted">{file.name} ({formatFileSize(file.size)})</p>
              <div className="flex h-[min(62vh,520px)] min-h-[240px] items-center justify-center overflow-hidden rounded-lg bg-ink-900">
                {frame?.annotated_image ? (
                  <img src={frame.annotated_image} alt="Annotated video frame" className="h-full w-full object-contain" />
                ) : (
                  previewUrl && <video src={previewUrl} controls muted playsInline className="h-full w-full object-contain" />
                )}
              </div>
              <div className="flex flex-wrap items-center gap-3">
                {busy ? (
                  <Button variant="secondary" onClick={cancel}>Stop</Button>
                ) : (
                  <Button onClick={run}>{status === 'ready' ? 'Analyze video' : 'Analyze again'}</Button>
                )}
                <Button variant="ghost" onClick={() => select(null)}>Remove</Button>
                <p role="status" className="text-sm text-fg-muted">
                  {label}
                  {progress !== null && status !== 'ready' && ` ${Math.round(progress * 100)}%`}
                  {frame && ` at ${frame.timestamp_seconds.toFixed(1)} s`}
                </p>
              </div>
              {busy && <progress className="w-full" max={1} value={progress ?? undefined} />}
            </>
          )}
        </section>
        {file && <FrameResults result={frame} />}
      </div>
    </>
  );
}
