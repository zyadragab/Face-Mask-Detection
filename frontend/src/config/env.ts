/**
 * Central place for every backend URL. Nothing else in the app builds URLs by hand.
 */
const DEFAULT_API_BASE_URL = 'http://127.0.0.1:8000';

/** Trim whitespace and trailing slashes; fall back to the default when empty. */
export function normalizeBaseUrl(raw: string | undefined): string {
  const value = (raw ?? '').trim();
  return (value || DEFAULT_API_BASE_URL).replace(/\/+$/, '');
}

/** http -> ws, https -> wss */
export function toWebSocketBase(httpBase: string): string {
  return httpBase.replace(/^http/i, 'ws');
}

export const API_BASE_URL = normalizeBaseUrl(import.meta.env.VITE_API_BASE_URL);
export const WS_BASE_URL = toWebSocketBase(API_BASE_URL);

/** "127.0.0.1:8000" — shown in the sidebar status card. */
export const BACKEND_HOST_LABEL = safeHost(API_BASE_URL);

export function apiUrl(path: string): string {
  return `${API_BASE_URL}${path.startsWith('/') ? path : `/${path}`}`;
}

export function wsUrl(path: string): string {
  return `${WS_BASE_URL}${path.startsWith('/') ? path : `/${path}`}`;
}

function safeHost(url: string): string {
  try {
    return new URL(url).host;
  } catch {
    return url;
  }
}
