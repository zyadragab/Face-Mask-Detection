import { API_BASE_URL, apiUrl } from '@/config/env';
import type { HealthResponse, ImagePredictionResponse } from '@/types/api';

/** Error raised for any failed backend request. `status` is 0 when the backend was unreachable. */
export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

/** Extract a readable message from a FastAPI error body (`detail` is a string or a list). */
export function parseErrorDetail(body: unknown, fallback: string): string {
  if (body && typeof body === 'object' && 'detail' in body) {
    const detail = (body as { detail: unknown }).detail;
    if (typeof detail === 'string' && detail.trim()) return detail;
    if (Array.isArray(detail)) {
      const messages = detail
        .map((item) =>
          item && typeof item === 'object' && 'msg' in item && typeof item.msg === 'string'
            ? item.msg
            : null,
        )
        .filter((msg): msg is string => msg !== null);
      if (messages.length > 0) return messages.join('; ');
    }
  }
  return fallback;
}

interface RequestOptions {
  signal?: AbortSignal;
  timeoutMs?: number;
}

/**
 * fetch with a timeout and caller cancellation. Resolves only for a 2xx response; every other
 * outcome becomes an ApiError (status 0 = backend unreachable or timed out). A cancellation by
 * the caller is re-thrown unchanged so it is never reported as a backend failure.
 */
async function request(path: string, init: RequestInit, options: RequestOptions): Promise<Response> {
  const { signal, timeoutMs = 10_000 } = options;
  const controller = new AbortController();
  let timedOut = false;
  const timer = globalThis.setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);
  const forwardAbort = () => controller.abort();
  signal?.addEventListener('abort', forwardAbort);

  try {
    let response: Response;
    try {
      response = await fetch(apiUrl(path), { ...init, signal: controller.signal });
    } catch (error) {
      if (signal?.aborted) throw error; // cancelled by the caller: not a backend failure
      if (timedOut) {
        throw new ApiError(`The backend did not respond within ${Math.round(timeoutMs / 1000)} s.`, 0);
      }
      throw new ApiError(`Cannot reach the backend at ${API_BASE_URL}.`, 0);
    }

    if (!response.ok) {
      let body: unknown = null;
      try {
        body = await response.json();
      } catch {
        /* body is not JSON */
      }
      throw new ApiError(
        parseErrorDetail(body, `The backend returned HTTP ${response.status}.`),
        response.status,
      );
    }
    return response;
  } finally {
    globalThis.clearTimeout(timer);
    signal?.removeEventListener('abort', forwardAbort);
  }
}

export async function requestJson<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const response = await request(path, { headers: { Accept: 'application/json' } }, options);
  return (await response.json()) as T;
}

export function getHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/health', { signal, timeoutMs: 5_000 });
}

/** Image analysis can take a while on CPU for large photos with many faces. */
const IMAGE_TIMEOUT_MS = 60_000;

/**
 * POST /api/image/predict (multipart field `file`).
 * `return_image=false`: the annotated JPEG is not requested; boxes are drawn client-side by
 * DetectionCanvas from `faces[].bbox` (pixels of frame_width x frame_height).
 */
export async function predictImage(file: Blob, signal?: AbortSignal): Promise<ImagePredictionResponse> {
  const form = new FormData();
  form.append('file', file, file instanceof File ? file.name : 'image');
  const response = await request(
    '/api/image/predict?return_image=false',
    { method: 'POST', body: form, headers: { Accept: 'application/json' } },
    { signal, timeoutMs: IMAGE_TIMEOUT_MS },
  );
  try {
    return (await response.json()) as ImagePredictionResponse;
  } catch {
    throw new ApiError('The backend returned an unreadable response.', response.status);
  }
}
