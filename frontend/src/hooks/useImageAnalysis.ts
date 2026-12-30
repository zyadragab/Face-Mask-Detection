import { useCallback, useEffect, useReducer, useRef, useState } from 'react';
import { analysisReducer, initialAnalysisState } from '@/lib/imageAnalysisState';
import { validateImageFile } from '@/lib/imageFile';
import { ApiError, predictImage } from '@/services/api';

/** Owns the Image Analysis flow: file selection, validation, the backend call and cleanup. */
export function useImageAnalysis() {
  const [state, dispatch] = useReducer(analysisReducer<File>, undefined, () => initialAnalysisState<File>());
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const controllerRef = useRef<AbortController | null>(null);
  const inFlightRef = useRef(false); // synchronous guard: a double click cannot send two requests

  const { file } = state;

  // One object URL per selected file, always revoked (replace, remove, unmount).
  useEffect(() => {
    if (!file) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  // Cancel a running request when the page is left.
  useEffect(() => () => controllerRef.current?.abort(), []);

  const selectFile = useCallback((candidate: File) => {
    if (inFlightRef.current) return;
    const problem = validateImageFile(candidate);
    if (problem) dispatch({ type: 'reject', message: problem });
    else dispatch({ type: 'select', file: candidate });
  }, []);

  const clear = useCallback(() => {
    if (!inFlightRef.current) dispatch({ type: 'clear' });
  }, []);

  const analyze = useCallback(async () => {
    if (!file || inFlightRef.current || state.status !== 'ready') return;
    inFlightRef.current = true;
    const controller = new AbortController();
    controllerRef.current = controller;
    dispatch({ type: 'start' });
    try {
      const result = await predictImage(file, controller.signal);
      if (!controller.signal.aborted) dispatch({ type: 'success', result });
    } catch (error) {
      if (controller.signal.aborted) return;
      const message =
        error instanceof ApiError ? error.message : 'Something went wrong while analyzing the image.';
      dispatch({ type: 'failure', message });
    } finally {
      inFlightRef.current = false;
      if (controllerRef.current === controller) controllerRef.current = null;
    }
  }, [file, state.status]);

  return { ...state, previewUrl, selectFile, clear, analyze };
}
