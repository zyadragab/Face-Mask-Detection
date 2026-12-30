import { describe, expect, it } from 'vitest';
import { containFit, mapBoxToFit } from '@/lib/geometry';

/**
 * ImageStage shows the image with object-fit: contain inside the same box as DetectionCanvas.
 * These cases check that backend pixel boxes (frame_width x frame_height) land on the right
 * pixels of the displayed image, for a wide and a tall image.
 */
describe('image overlay alignment', () => {
  it('wide image (1024x512) in a 600x400 box: letterboxed top and bottom', () => {
    const frame = { width: 1024, height: 512 };
    const fit = containFit({ width: 600, height: 400 }, frame);
    expect(fit.x).toBeCloseTo(0);
    expect(fit.width).toBeCloseTo(600);
    expect(fit.height).toBeCloseTo(300);
    expect(fit.y).toBeCloseTo(50);

    const box = mapBoxToFit({ x: 512, y: 256, width: 102.4, height: 51.2 }, frame, fit);
    expect(box.x).toBeCloseTo(300);
    expect(box.y).toBeCloseTo(50 + 150);
    expect(box.width).toBeCloseTo(60);
    expect(box.height).toBeCloseTo(30);
  });

  it('tall image (400x800) in a 600x400 box: pillarboxed left and right', () => {
    const frame = { width: 400, height: 800 };
    const fit = containFit({ width: 600, height: 400 }, frame);
    expect(fit.height).toBeCloseTo(400);
    expect(fit.width).toBeCloseTo(200);
    expect(fit.x).toBeCloseTo(200);

    const box = mapBoxToFit({ x: 0, y: 0, width: 400, height: 800 }, frame, fit);
    expect(box).toMatchObject({ x: 200, y: 0 });
    expect(box.width).toBeCloseTo(200);
    expect(box.height).toBeCloseTo(400);
  });

  it('keeps boxes aligned when the container is resized (only ratios matter)', () => {
    const frame = { width: 1024, height: 512 };
    const bbox = { x: 100, y: 50, width: 80, height: 90 };
    const small = mapBoxToFit(bbox, frame, containFit({ width: 300, height: 300 }, frame));
    const large = mapBoxToFit(bbox, frame, containFit({ width: 600, height: 600 }, frame));
    expect(large.x).toBeCloseTo(small.x * 2);
    expect(large.width).toBeCloseTo(small.width * 2);
  });
});
