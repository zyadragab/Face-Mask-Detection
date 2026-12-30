import { describe, expect, it } from 'vitest';
import { normalizeBaseUrl, toWebSocketBase } from '@/config/env';

describe('env helpers', () => {
  it('falls back to the default and strips trailing slashes', () => {
    expect(normalizeBaseUrl(undefined)).toBe('http://127.0.0.1:8000');
    expect(normalizeBaseUrl('  ')).toBe('http://127.0.0.1:8000');
    expect(normalizeBaseUrl('http://localhost:9000///')).toBe('http://localhost:9000');
  });

  it('derives the WebSocket base', () => {
    expect(toWebSocketBase('http://127.0.0.1:8000')).toBe('ws://127.0.0.1:8000');
    expect(toWebSocketBase('https://example.org')).toBe('wss://example.org');
  });
});
