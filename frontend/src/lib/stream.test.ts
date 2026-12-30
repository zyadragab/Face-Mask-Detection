import { describe, expect, it } from 'vitest';
import { captureSize, MAX_VIDEO_BYTES, parseMessage, validateVideoFile } from '@/lib/stream';

describe('stream helpers', () => {
  it('validates videos like the backend', () => {
    expect(validateVideoFile({ name: 'a.MP4', size: 1 })).toBeNull();
    expect(validateVideoFile({ name: 'a.gif', size: 1 })).toMatch(/Unsupported/);
    expect(validateVideoFile({ name: 'a.mp4', size: 0 })).toMatch(/empty/);
    expect(validateVideoFile({ name: 'a.mp4', size: MAX_VIDEO_BYTES + 1 })).toMatch(/maximum/);
  });
  it('limits the capture size', () => {
    expect(captureSize({ width: 1920, height: 1080 })).toEqual({ width: 960, height: 540 });
    expect(captureSize({ width: 640, height: 480 })).toEqual({ width: 640, height: 480 });
  });
  it('ignores unreadable messages', () => {
    expect(parseMessage('{"type":"end"}')).toEqual({ type: 'end' });
    expect(parseMessage('nope')).toBeNull();
    expect(parseMessage('{}')).toBeNull();
  });
});
