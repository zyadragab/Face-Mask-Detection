import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from 'react';
import { getHealth } from '@/services/api';
import type { HealthResponse } from '@/types/api';

export type BackendStatus = 'checking' | 'online' | 'offline';

interface HealthState {
  status: BackendStatus;
  /** Last successful /health response; null while offline or before the first answer. */
  health: HealthResponse | null;
  error: string | null;
}

interface BackendHealthContextValue extends HealthState {
  refresh: () => void;
}

const POLL_INTERVAL_MS = 10_000;

const BackendHealthContext = createContext<BackendHealthContextValue | null>(null);

/** One shared poller for GET /health, used by the sidebar and the dashboard. */
export function BackendHealthProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState<HealthState>({ status: 'checking', health: null, error: null });
  const inFlight = useRef<AbortController | null>(null);

  const refresh = useCallback(() => {
    inFlight.current?.abort();
    const controller = new AbortController();
    inFlight.current = controller;

    getHealth(controller.signal)
      .then((health) => {
        if (controller.signal.aborted) return;
        if (health.status === 'ok') {
          setState({ status: 'online', health, error: null });
        } else {
          setState({
            status: 'offline',
            health: null,
            error: `The backend reported status "${health.status}".`,
          });
        }
      })
      .catch((error: unknown) => {
        if (controller.signal.aborted) return;
        setState({
          status: 'offline',
          health: null,
          error: error instanceof Error ? error.message : 'Unknown error while contacting the backend.',
        });
      });
  }, []);

  useEffect(() => {
    refresh();
    const timer = window.setInterval(() => {
      if (document.visibilityState === 'visible') refresh();
    }, POLL_INTERVAL_MS);
    const onVisibility = () => {
      if (document.visibilityState === 'visible') refresh();
    };
    document.addEventListener('visibilitychange', onVisibility);
    return () => {
      window.clearInterval(timer);
      document.removeEventListener('visibilitychange', onVisibility);
      inFlight.current?.abort();
    };
  }, [refresh]);

  const value = useMemo(() => ({ ...state, refresh }), [state, refresh]);
  return <BackendHealthContext.Provider value={value}>{children}</BackendHealthContext.Provider>;
}

export function useBackendHealth(): BackendHealthContextValue {
  const context = useContext(BackendHealthContext);
  if (!context) throw new Error('useBackendHealth must be used inside <BackendHealthProvider>.');
  return context;
}
