import { RefreshCw } from 'lucide-react';
import { Button } from '@/components/ui/Button';
import { KeyValueList, KeyValueRow } from '@/components/ui/KeyValueRow';
import { SectionHeading } from '@/components/ui/SectionHeading';
import { BACKEND_HOST_LABEL } from '@/config/env';
import { useBackendHealth } from '@/hooks/useBackendHealth';
import { cx } from '@/lib/cx';
import { formatInteger } from '@/lib/format';

/** Verified project facts supplied with the project (the backend does not report these). */
const MODEL_FACTS: ReadonlyArray<readonly [string, string]> = [
  ['Architecture', 'FaceMaskCNN (custom PyTorch CNN)'],
  ['Input', 'RGB image, 128 × 128'],
  ['Feature extractor', '4 convolutional blocks (32 → 64 → 128 → 256 channels)'],
  ['Pooling & regularization', 'Adaptive average pooling · dropout 0.4'],
  ['Output classes', '3'],
  ['Parameters', formatInteger(1_173_987)],
  ['Best checkpoint', 'Epoch 35'],
  ['Dataset', `${formatInteger(8_982)} images`],
  ['Train / validation / test', `${formatInteger(7_177)} / ${formatInteger(902)} / ${formatInteger(903)}`],
];

function ArchitectureCard() {
  return (
    <div className="surface p-5">
      <h3 className="mb-1 text-sm font-semibold">Architecture</h3>
      <KeyValueList>
        {MODEL_FACTS.map(([label, value]) => (
          <KeyValueRow key={label} label={label}>
            {value}
          </KeyValueRow>
        ))}
      </KeyValueList>
    </div>
  );
}

function AccuracyCard() {
  return (
    <div className="surface p-5">
      <p className="text-xs text-fg-muted">Test accuracy</p>
      <p className="mt-1 bg-gradient-to-r from-cyan-300 to-indigo-400 bg-clip-text text-5xl font-semibold tracking-tight text-transparent">
        99.67%
      </p>
      <p className="mt-3 text-xs leading-relaxed text-fg-muted">
        Result on the original dataset’s held-out test split (903 images, already 128 × 128).
        It is not a guarantee of accuracy on arbitrary photos, camera frames or video, where
        faces are first located by the YuNet detector and cropped.
      </p>
      <p className="mt-3 font-mono text-[11px] text-fg-dim">
        Test loss 0.0084 · Macro precision, recall and F1 99.67%
      </p>
    </div>
  );
}

function BackendCard() {
  const { status, health, error, refresh } = useBackendHealth();

  return (
    <div className="surface p-5">
      <div className="mb-1 flex items-center justify-between">
        <h3 className="text-sm font-semibold">Backend (live)</h3>
        <span
          className={cx(
            'rounded-full px-2 py-0.5 text-[11px] font-medium',
            status === 'online' && 'bg-emerald-400/10 text-emerald-300',
            status === 'offline' && 'bg-red-500/10 text-red-300',
            status === 'checking' && 'bg-amber-400/10 text-amber-300',
          )}
        >
          {status === 'online' ? 'Connected' : status === 'offline' ? 'Offline' : 'Checking'}
        </span>
      </div>

      {status === 'online' && health ? (
        <KeyValueList>
          <KeyValueRow label="Detector">{health.detector}</KeyValueRow>
          <KeyValueRow label="Device">{health.device.toUpperCase()}</KeyValueRow>
          <KeyValueRow label="Checkpoint epoch">{health.checkpoint_epoch}</KeyValueRow>
          <KeyValueRow label="Detection threshold">{health.detection_score_threshold}</KeyValueRow>
          <KeyValueRow label="Crop margin">{health.crop_margin}</KeyValueRow>
        </KeyValueList>
      ) : status === 'offline' ? (
        <div className="mt-2 space-y-3 text-sm">
          <p className="leading-relaxed text-fg-muted">
            {error ?? 'The backend is not reachable.'} Start it with{' '}
            <code className="rounded bg-ink-700 px-1.5 py-0.5 font-mono text-[12px] text-fg">start_backend.bat</code>{' '}
            and check that it listens on{' '}
            <span className="font-mono text-[12px] text-fg">{BACKEND_HOST_LABEL}</span>.
          </p>
          <Button variant="secondary" onClick={refresh} className="!px-3 !py-1.5">
            <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
            Retry
          </Button>
        </div>
      ) : (
        <p className="mt-2 text-sm text-fg-muted">Contacting the backend…</p>
      )}
    </div>
  );
}

export function ModelInfo() {
  return (
    <section aria-labelledby="model-heading">
      <SectionHeading
        id="model-heading"
        eyebrow="Model"
        title="FaceMaskCNN"
        description="Specifications of the trained classifier used by the backend."
      />
      <div className="grid gap-4 lg:grid-cols-[1.35fr_1fr]">
        <ArchitectureCard />
        <div className="grid gap-4">
          <AccuracyCard />
          <BackendCard />
        </div>
      </div>
    </section>
  );
}
