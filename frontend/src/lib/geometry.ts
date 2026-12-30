import type { BBox } from '@/types/api';

export interface Size {
  width: number;
  height: number;
}

export interface Rect {
  x: number;
  y: number;
  width: number;
  height: number;
}

const EMPTY: Rect = { x: 0, y: 0, width: 0, height: 0 };

/**
 * Where content of size `content` ends up when it is shown inside `container` with
 * `object-fit: contain` (aspect ratio kept, centered, letter/pillar-boxed).
 */
export function containFit(container: Size, content: Size): Rect {
  if (!(container.width > 0 && container.height > 0 && content.width > 0 && content.height > 0)) {
    return EMPTY;
  }
  const scale = Math.min(container.width / content.width, container.height / content.height);
  const width = content.width * scale;
  const height = content.height * scale;
  return { x: (container.width - width) / 2, y: (container.height - height) / 2, width, height };
}

/**
 * Map a backend bbox (pixels of the returned frame, `frame` = frame_width x frame_height)
 * to canvas CSS pixels, given where that frame is displayed (`fit`, from containFit).
 * Works for downscaled frames: only the ratio between `frame` and `fit` matters.
 */
export function mapBoxToFit(bbox: BBox, frame: Size, fit: Rect): Rect {
  if (!(frame.width > 0 && frame.height > 0)) return EMPTY;
  const sx = fit.width / frame.width;
  const sy = fit.height / frame.height;
  return {
    x: fit.x + bbox.x * sx,
    y: fit.y + bbox.y * sy,
    width: bbox.width * sx,
    height: bbox.height * sy,
  };
}
