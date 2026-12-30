import { describe, expect, it } from 'vitest';
import { formatInteger, formatPercent } from '@/lib/format';

describe('format', () => {
  it('formats integers with thousands separators', () => {
    expect(formatInteger(1173987)).toBe('1,173,987');
  });
  it('formats backend percentages', () => {
    expect(formatPercent(99.73)).toBe('99.7%');
    expect(formatPercent(100, 0)).toBe('100%');
  });
});

describe('formatFileSize', () => {
  it('formats bytes, KB and MB', async () => {
    const { formatFileSize } = await import('@/lib/format');
    expect(formatFileSize(512)).toBe('512 B');
    expect(formatFileSize(197_734)).toBe('193.1 KB');
    expect(formatFileSize(3 * 1024 * 1024)).toBe('3.0 MB');
  });
});
