import { describe, expect, it } from 'vitest';
import { containFit, mapBoxToFit } from '@/lib/geometry';

describe('containFit', () => {
  it('pillarboxes square content in a wide container', () => {
    expect(containFit({ width: 1000, height: 500 }, { width: 500, height: 500 })).toEqual({
      x: 250, y: 0, width: 500, height: 500,
    });
  });

  it('letterboxes wide content in a square container', () => {
    const fit = containFit({ width: 1000, height: 1000 }, { width: 1600, height: 900 });
    expect(fit.x).toBe(0);
    expect(fit.width).toBe(1000);
    expect(fit.height).toBeCloseTo(562.5);
    expect(fit.y).toBeCloseTo(218.75);
  });

  it('returns an empty rect for zero sizes', () => {
    expect(containFit({ width: 0, height: 100 }, { width: 10, height: 10 }).width).toBe(0);
    expect(containFit({ width: 100, height: 100 }, { width: 0, height: 10 }).width).toBe(0);
  });
});

describe('mapBoxToFit', () => {
  it('scales a downscaled frame (960x540) onto a 1280x720 display', () => {
    const fit = containFit({ width: 1280, height: 720 }, { width: 960, height: 540 });
    const box = mapBoxToFit({ x: 96, y: 54, width: 192, height: 108 }, { width: 960, height: 540 }, fit);
    expect(box).toEqual({ x: 128, y: 72, width: 256, height: 144 });
  });

  it('adds the letterbox offset', () => {
    const frame = { width: 800, height: 450 };
    const fit = containFit({ width: 1000, height: 1000 }, frame);
    const box = mapBoxToFit({ x: 80, y: 45, width: 80, height: 45 }, frame, fit);
    expect(box.x).toBeCloseTo(100);
    expect(box.y).toBeCloseTo(218.75 + 56.25);
    expect(box.width).toBeCloseTo(100);
    expect(box.height).toBeCloseTo(56.25);
  });

  it('keeps boxes aligned when the container is resized (same relative position)', () => {
    const frame = { width: 640, height: 480 };
    const bbox = { x: 160, y: 120, width: 320, height: 240 };
    const small = mapBoxToFit(bbox, frame, containFit({ width: 320, height: 240 }, frame));
    const large = mapBoxToFit(bbox, frame, containFit({ width: 960, height: 720 }, frame));
    expect(large.x / 960).toBeCloseTo(small.x / 320);
    expect(large.y / 720).toBeCloseTo(small.y / 240);
    expect(large.width / 960).toBeCloseTo(small.width / 320);
  });

  it('returns an empty rect for an invalid frame size', () => {
    const fit = { x: 0, y: 0, width: 100, height: 100 };
    expect(mapBoxToFit({ x: 1, y: 1, width: 1, height: 1 }, { width: 0, height: 0 }, fit).width).toBe(0);
  });
});
