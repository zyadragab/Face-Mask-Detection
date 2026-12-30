import { StatCards } from '@/components/detection/StatCards';
import { FaceList } from '@/components/image/FaceList';
import type { FrameResultBase } from '@/types/api';

export function FrameResults({ result }: { result: FrameResultBase | null }) {
  return (
    <>
      <StatCards statistics={result?.statistics ?? null} caption="Current frame only." />
      <section className="surface p-4" aria-label="Detected faces">
        <h2 className="mb-3 text-sm font-semibold">Detected faces</h2>
        {result && result.faces.length > 0 ? (
          <FaceList faces={result.faces} />
        ) : (
          <p className="text-sm text-fg-muted">{result ? 'No face detected.' : 'No results yet.'}</p>
        )}
        {result && <p className="mt-3 text-xs text-fg-dim">Processed in {Math.round(result.processing_time_ms)} ms</p>}
      </section>
    </>
  );
}
