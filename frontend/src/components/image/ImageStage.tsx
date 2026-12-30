import { ImageOff, Loader2 } from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import { DetectionCanvas } from '@/components/detection/DetectionCanvas';
import type { Face } from '@/types/api';

const NO_FACES: readonly Face[] = [];

interface ImageStageProps {
  src: string | null;
  alt: string;
  /** Faces to draw. Omit (or pass null) to show the plain image. */
  faces?: readonly Face[] | null;
  /** frame_width x frame_height of the backend result: the coordinate space of every bbox. */
  frame?: { width: number; height: number } | null;
  /** false = Original view: the overlay is cleared. */
  showOverlay?: boolean;
  busy?: boolean;
}

/**
 * The image and the DetectionCanvas share one box and the image uses object-fit: contain, so
 * DetectionCanvas reproduces the same letterboxing and the boxes stay aligned at any size.
 */
export function ImageStage({ src, alt, faces, frame, showOverlay = true, busy = false }: ImageStageProps) {
  const [broken, setBroken] = useState(false);
  useEffect(() => setBroken(false), [src]);

  const frameSize = useMemo(
    () => (frame ? { width: frame.width, height: frame.height } : null),
    [frame?.width, frame?.height],
  );

  return (
    <div className="relative h-[min(62vh,520px)] min-h-[240px] w-full overflow-hidden rounded-lg bg-ink-900">
      {src && !broken && (
        <img
          src={src}
          alt={alt}
          onError={() => setBroken(true)}
          className="absolute inset-0 h-full w-full select-none object-contain"
          draggable={false}
        />
      )}
      {broken && (
        <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 text-sm text-fg-muted">
          <ImageOff className="h-6 w-6" aria-hidden="true" />
          Preview unavailable for this file.
        </div>
      )}
      {faces && frameSize && !broken && (
        <DetectionCanvas faces={showOverlay ? faces : NO_FACES} frame={frameSize} />
      )}
      {busy && (
        <div
          role="status"
          className="absolute inset-0 flex flex-col items-center justify-center gap-3 bg-ink-950/65 backdrop-blur-[1px]"
        >
          <Loader2 className="h-7 w-7 animate-spin text-cyan-300" aria-hidden="true" />
          <p className="text-sm font-medium">Analyzing image…</p>
        </div>
      )}
    </div>
  );
}
