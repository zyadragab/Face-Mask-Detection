import type { ImagePredictionResponse } from '@/types/api';

export type AnalysisStatus = 'idle' | 'ready' | 'analyzing' | 'done';

export interface AnalysisState<F> {
  status: AnalysisStatus;
  file: F | null;
  result: ImagePredictionResponse | null;
  /** Validation or backend error. The selected file is kept so the user can retry. */
  error: string | null;
}

export type AnalysisAction<F> =
  | { type: 'select'; file: F }
  | { type: 'reject'; message: string }
  | { type: 'start' }
  | { type: 'success'; result: ImagePredictionResponse }
  | { type: 'failure'; message: string }
  | { type: 'clear' };

export function initialAnalysisState<F>(): AnalysisState<F> {
  return { status: 'idle', file: null, result: null, error: null };
}

/**
 * Pure state machine of the Image Analysis page:
 * idle -> ready -> analyzing -> done, with failures returning to ready.
 * While analyzing, the file cannot be replaced or removed and a second start is ignored.
 */
export function analysisReducer<F>(state: AnalysisState<F>, action: AnalysisAction<F>): AnalysisState<F> {
  const busy = state.status === 'analyzing';
  switch (action.type) {
    case 'select':
      return busy ? state : { status: 'ready', file: action.file, result: null, error: null };
    case 'reject':
      return busy ? state : { ...state, error: action.message };
    case 'start':
      return state.status === 'ready' && state.file ? { ...state, status: 'analyzing', error: null } : state;
    case 'success':
      return busy ? { ...state, status: 'done', result: action.result, error: null } : state;
    case 'failure':
      return busy ? { ...state, status: 'ready', error: action.message } : state;
    case 'clear':
      return busy ? state : initialAnalysisState<F>();
  }
}
