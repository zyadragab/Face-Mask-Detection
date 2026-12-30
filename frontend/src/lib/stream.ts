import { formatFileSize } from '@/lib/format';
import type { Size } from '@/lib/geometry';

export const VIDEO_EXTENSIONS = ['.mp4', '.avi', '.mov', '.mkv', '.webm', '.m4v', '.wmv'];
export const MAX_VIDEO_BYTES = 500 * 1024 * 1024;

export function validateVideoFile(file: { name: string; size: number }): string | null {
  const ext = file.name.slice(file.name.lastIndexOf('.')).toLowerCase();
  if (!VIDEO_EXTENSIONS.includes(ext)) return `Unsupported video type. Use ${VIDEO_EXTENSIONS.join(', ')}.`;
  if (file.size === 0) return 'This file is empty.';
  if (file.size > MAX_VIDEO_BYTES) return `This video is ${formatFileSize(file.size)}. The maximum is 500 MB.`;
  return null;
}

/** Capture size: longest side at most STREAM_MAX_SIDE (960), so the upload is not wasted. */
export function captureSize({ width, height }: Size, max = 960): Size {
  const scale = Math.min(1, max / Math.max(width, height, 1));
  return { width: Math.round(width * scale), height: Math.round(height * scale) };
}

export function parseMessage<T extends { type: string }>(data: unknown): T | null {
  if (typeof data !== 'string') return null;
  try {
    const value = JSON.parse(data) as T;
    return value && typeof value.type === 'string' ? value : null;
  } catch {
    return null;
  }
}
