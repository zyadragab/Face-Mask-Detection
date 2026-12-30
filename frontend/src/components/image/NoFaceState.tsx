import { ScanFace } from 'lucide-react';

/** Shown when the backend finds zero faces. Statistics are deliberately not rendered in this state. */
export function NoFaceState() {
  return (
    <div role="status" className="flex flex-col items-center gap-3 py-2 text-center">
      <div className="flex h-11 w-11 items-center justify-center rounded-xl border border-line-strong bg-ink-800/80 text-fg-muted">
        <ScanFace className="h-5 w-5" aria-hidden="true" />
      </div>
      <p className="text-sm font-medium">No Face Detected — Please upload another image.</p>
    </div>
  );
}
