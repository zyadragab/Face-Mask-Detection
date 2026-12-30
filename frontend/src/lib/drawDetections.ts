import { resolveFaceStyle } from '@/lib/classStyle';
import { mapBoxToFit, type Rect, type Size } from '@/lib/geometry';
import type { Face } from '@/types/api';

const FONT_FAMILY = '"Segoe UI", Inter, system-ui, sans-serif';

/**
 * Draw one colored box and one "Label 99.7%" tag per face.
 * `ctx` must already be scaled so that 1 unit = 1 CSS pixel.
 * `frame` is the backend frame size (bbox space); `fit` is where that frame is displayed.
 */
export function drawDetections(
  ctx: CanvasRenderingContext2D,
  faces: readonly Face[],
  frame: Size,
  fit: Rect,
): void {
  if (fit.width <= 0 || fit.height <= 0) return;
  const fontSize = Math.max(11, Math.min(15, fit.width / 55));
  ctx.font = `600 ${fontSize}px ${FONT_FAMILY}`;
  ctx.textBaseline = 'middle';
  ctx.lineJoin = 'miter';

  for (const face of faces) {
    const style = resolveFaceStyle(face);
    const box = mapBoxToFit(face.bbox, frame, fit);

    ctx.lineWidth = 2;
    ctx.strokeStyle = style.color;
    ctx.strokeRect(box.x, box.y, box.width, box.height);

    const text = `${style.label} ${face.confidence.toFixed(1)}%`;
    const tagWidth = ctx.measureText(text).width + 10;
    const tagHeight = fontSize + 8;
    // Keep the tag inside the displayed frame horizontally; above the box if there is room.
    const tagX = Math.min(Math.max(box.x, fit.x), Math.max(fit.x, fit.x + fit.width - tagWidth));
    let tagY = box.y - tagHeight;
    if (tagY < fit.y) tagY = box.y;

    ctx.fillStyle = style.color;
    ctx.fillRect(tagX, tagY, tagWidth, tagHeight);
    ctx.fillStyle = style.labelTextColor;
    ctx.fillText(text, tagX + 5, tagY + tagHeight / 2 + 0.5);
  }
}
