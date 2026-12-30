import { describe, expect, it } from 'vitest';
import { parseErrorDetail } from '@/services/api';

describe('parseErrorDetail', () => {
  it('reads a string detail', () => {
    expect(parseErrorDetail({ detail: 'Image is larger than 20 MB.' }, 'x')).toBe('Image is larger than 20 MB.');
  });

  it('joins FastAPI validation messages', () => {
    expect(parseErrorDetail({ detail: [{ msg: 'Field required' }, { msg: 'Bad value' }] }, 'x')).toBe('Field required; Bad value');
  });

  it('falls back for unknown shapes', () => {
    expect(parseErrorDetail(null, 'fallback')).toBe('fallback');
    expect(parseErrorDetail({ detail: [] }, 'fallback')).toBe('fallback');
    expect(parseErrorDetail({ other: 1 }, 'fallback')).toBe('fallback');
  });
});
