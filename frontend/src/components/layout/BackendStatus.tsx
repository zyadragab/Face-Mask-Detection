import { BACKEND_HOST_LABEL } from '@/config/env';
import { useBackendHealth } from '@/hooks/useBackendHealth';
import { cx } from '@/lib/cx';

/** Sidebar card: real backend connection state from GET /health. */
export function BackendStatus() {
  const { status, health } = useBackendHealth();

  const dot =
    status === 'online' ? 'bg-emerald-400' : status === 'offline' ? 'bg-red-500' : 'bg-amber-400';
  const title =
    status === 'online' ? 'Backend connected' : status === 'offline' ? 'Backend offline' : 'Checking backend…';
  const detail =
    status === 'online' && health
      ? `${health.detector} · ${health.device.toUpperCase()}`
      : status === 'offline'
        ? 'Start the backend to analyze'
        : 'Contacting /health';

  return (
    <div className="surface px-4 py-3.5" role="status" aria-live="polite">
      <div className="flex items-center gap-2 text-sm font-medium text-fg">
        <span className="relative flex h-2 w-2">
          {status === 'checking' && (
            <span className={cx('absolute inline-flex h-full w-full animate-ping rounded-full opacity-60', dot)} />
          )}
          <span className={cx('relative inline-flex h-2 w-2 rounded-full', dot)} />
        </span>
        {title}
      </div>
      <p className="mt-1.5 font-mono text-[11px] text-fg-dim">{BACKEND_HOST_LABEL}</p>
      <p className="mt-0.5 text-[11px] text-fg-dim">{detail}</p>
    </div>
  );
}
