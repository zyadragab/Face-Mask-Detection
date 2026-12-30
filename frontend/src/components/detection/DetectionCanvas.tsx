import { forwardRef, useCallback, useEffect, useImperativeHandle, useRef } from 'react';
import { drawDetections } from '@/lib/drawDetections';
import { containFit, type Size } from '@/lib/geometry';
import type { Face } from '@/types/api';

export interface DetectionDrawInput {
  faces: readonly Face[];
  /** frame_width x frame_height of the backend result (the bbox coordinate space). */
  frame: Size;
}

export interface DetectionCanvasHandle {
  /** Imperative drawing for live/video loops (no React state update per frame). null clears. */
  draw(input: DetectionDrawInput | null): void;
}

interface DetectionCanvasProps {
  /** Declarative drawing, for still results. */
  faces?: readonly Face[] | null;
  frame?: Size | null;
  /**
   * Intrinsic size of the media shown underneath (e.g. videoWidth x videoHeight). Only its
   * aspect ratio matters. Defaults to `frame`; the two normally share the same aspect ratio.
   */
  content?: Size | null;
  className?: string;
}

/** Positioning is inline so the overlay is correct even without any stylesheet. */
const OVERLAY_STYLE = {
  position: 'absolute',
  inset: 0,
  width: '100%',
  height: '100%',
  pointerEvents: 'none',
} as const;

/**
 * Transparent canvas that must be stacked exactly over a media element shown with
 * `object-fit: contain` (give both the same parent box). It reproduces the letterboxing,
 * maps backend bbox coordinates into it, and is re-rendered on every resize and DPR change.
 */
export const DetectionCanvas = forwardRef<DetectionCanvasHandle, DetectionCanvasProps>(
  function DetectionCanvas({ faces, frame, content, className }, ref) {
    const canvasRef = useRef<HTMLCanvasElement>(null);
    const latest = useRef<DetectionDrawInput | null>(null);
    const contentRef = useRef<Size | null>(null);
    contentRef.current = content ?? null;

    const paint = useCallback(() => {
      const canvas = canvasRef.current;
      const ctx = canvas?.getContext('2d');
      if (!canvas || !ctx) return;

      const cssWidth = canvas.clientWidth;
      const cssHeight = canvas.clientHeight;
      const dpr = window.devicePixelRatio || 1;
      const pixelWidth = Math.max(1, Math.round(cssWidth * dpr));
      const pixelHeight = Math.max(1, Math.round(cssHeight * dpr));
      if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
        canvas.width = pixelWidth;
        canvas.height = pixelHeight;
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, cssWidth, cssHeight);

      const current = latest.current;
      if (!current || current.faces.length === 0) return;
      const fit = containFit({ width: cssWidth, height: cssHeight }, contentRef.current ?? current.frame);
      drawDetections(ctx, current.faces, current.frame, fit);
    }, []);

    useImperativeHandle(
      ref,
      () => ({
        draw(input) {
          latest.current = input;
          paint();
        },
      }),
      [paint],
    );

    // Declarative mode
    useEffect(() => {
      if (faces === undefined && frame === undefined) return; // imperative mode: leave it alone
      latest.current = faces && frame ? { faces, frame } : null;
      paint();
    }, [faces, frame, content?.width, content?.height, paint]);

    // Keep the overlay aligned when the container is resized.
    useEffect(() => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const observer = new ResizeObserver(() => paint());
      observer.observe(canvas);
      return () => observer.disconnect();
    }, [paint]);

    return (
      <canvas
        ref={canvasRef}
        aria-hidden="true"
        className={className}
        style={OVERLAY_STYLE}
      />
    );
  },
);
