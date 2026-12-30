import { describe, expect, it } from 'vitest';
import { CLASS_ORDER, CLASS_STYLES, resolveFaceStyle } from '@/lib/classStyle';

describe('class styles', () => {
  it('keeps the specified class ids and colors', () => {
    expect(CLASS_ORDER).toEqual(['with_mask', 'without_mask', 'mask_weared_incorrect']);
    expect(CLASS_STYLES.with_mask).toMatchObject({ classIndex: 0, color: '#00C800' });
    expect(CLASS_STYLES.without_mask).toMatchObject({ classIndex: 1, color: '#E60000' });
    expect(CLASS_STYLES.mask_weared_incorrect).toMatchObject({ classIndex: 2, color: '#FF8C00' });
  });

  it('uses the UI wording instead of the backend label', () => {
    const style = resolveFaceStyle({ class_name: 'mask_weared_incorrect', label: 'Mask Worn Incorrectly', color: '#FF8C00' });
    expect(style.label).toBe('Incorrect Mask');
    expect(CLASS_STYLES.mask_weared_incorrect.statLabel).toBe('Incorrect Mask');
  });

  it('falls back to the backend label for an unknown class name', () => {
    const style = resolveFaceStyle({ class_name: 'unexpected' as never, label: 'Whatever', color: '#123456' });
    expect(style).toMatchObject({ label: 'Whatever', color: '#123456' });
  });
});
