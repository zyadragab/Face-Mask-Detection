import { describe, expect, it } from 'vitest';
import { analysisReducer, initialAnalysisState, type AnalysisState } from '@/lib/imageAnalysisState';
import type { ImagePredictionResponse } from '@/types/api';

const result: ImagePredictionResponse = {
  success: true,
  message: null,
  frame_width: 100,
  frame_height: 50,
  faces: [],
  statistics: { total_faces: 0, with_mask: 0, without_mask: 0, incorrect_mask: 0 },
  processing_time_ms: 10,
  timings_ms: {},
  annotated_image: null,
};

type S = AnalysisState<string>;
const reduce = analysisReducer<string>;
const ready: S = reduce(initialAnalysisState<string>(), { type: 'select', file: 'a.jpg' });
const analyzing: S = reduce(ready, { type: 'start' });

describe('analysisReducer', () => {
  it('goes idle -> ready -> analyzing -> done', () => {
    expect(ready).toMatchObject({ status: 'ready', file: 'a.jpg', result: null, error: null });
    expect(analyzing.status).toBe('analyzing');
    expect(reduce(analyzing, { type: 'success', result })).toMatchObject({ status: 'done', result });
  });

  it('ignores a second start while analyzing (no duplicate submission)', () => {
    expect(reduce(analyzing, { type: 'start' })).toBe(analyzing);
  });

  it('cannot start without a selected file', () => {
    const idle = initialAnalysisState<string>();
    expect(reduce(idle, { type: 'start' })).toBe(idle);
  });

  it('cannot replace or remove the image while analyzing', () => {
    expect(reduce(analyzing, { type: 'select', file: 'b.jpg' })).toBe(analyzing);
    expect(reduce(analyzing, { type: 'clear' })).toBe(analyzing);
    expect(reduce(analyzing, { type: 'reject', message: 'x' })).toBe(analyzing);
  });

  it('keeps the file after a failure so the user can retry', () => {
    const failed = reduce(analyzing, { type: 'failure', message: 'Cannot reach the backend.' });
    expect(failed).toMatchObject({ status: 'ready', file: 'a.jpg', error: 'Cannot reach the backend.' });
    expect(reduce(failed, { type: 'start' }).status).toBe('analyzing');
  });

  it('keeps the current image when a replacement is rejected, then clears the error on a valid one', () => {
    const rejected = reduce(ready, { type: 'reject', message: 'Unsupported file format.' });
    expect(rejected).toMatchObject({ status: 'ready', file: 'a.jpg', error: 'Unsupported file format.' });
    expect(reduce(rejected, { type: 'select', file: 'b.png' })).toMatchObject({ file: 'b.png', error: null });
  });

  it('replacing after a result drops the old result; clear returns to idle', () => {
    const done = reduce(analyzing, { type: 'success', result });
    expect(reduce(done, { type: 'select', file: 'b.png' })).toMatchObject({ status: 'ready', result: null });
    expect(reduce(done, { type: 'clear' })).toEqual(initialAnalysisState());
  });

  it('ignores a late success or failure when nothing is running', () => {
    expect(reduce(ready, { type: 'success', result })).toBe(ready);
    expect(reduce(ready, { type: 'failure', message: 'x' })).toBe(ready);
  });
});
