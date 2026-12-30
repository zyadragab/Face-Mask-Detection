import { formatFileSize } from '@/lib/format';

/** Formats documented for POST /api/image/predict (JPEG, PNG, BMP, WebP). */
export const ACCEPTED_IMAGE_TYPES = ['image/jpeg', 'image/png', 'image/bmp', 'image/webp'] as const;
export const ACCEPTED_IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.bmp', '.webp'] as const;
/** Value for <input accept>. */
export const IMAGE_ACCEPT_ATTRIBUTE = [...ACCEPTED_IMAGE_EXTENSIONS, ...ACCEPTED_IMAGE_TYPES].join(',');

/** Backend limit (MAX_IMAGE_MB = 20). The backend rejects anything larger with HTTP 413. */
export const MAX_IMAGE_MB = 20;
export const MAX_IMAGE_BYTES = MAX_IMAGE_MB * 1024 * 1024;

export type FileLike = Pick<File, 'name' | 'size' | 'type'>;

function extensionOf(name: string): string {
  const dot = name.lastIndexOf('.');
  return dot >= 0 ? name.slice(dot).toLowerCase() : '';
}

/** Returns a user-facing message when the file must not be uploaded, otherwise null. */
export function validateImageFile(file: FileLike): string | null {
  const extension = extensionOf(file.name);
  const type = file.type.toLowerCase();
  const typeOk = (ACCEPTED_IMAGE_TYPES as readonly string[]).includes(type);
  const extensionOk = (ACCEPTED_IMAGE_EXTENSIONS as readonly string[]).includes(extension);
  // Some systems report an empty MIME type; fall back to the extension only in that case.
  const formatOk = type === '' ? extensionOk : typeOk;

  if (!formatOk) {
    return 'Unsupported file format. Please choose a JPEG, PNG, BMP or WebP image.';
  }
  if (file.size === 0) {
    return 'This file is empty. Please choose another image.';
  }
  if (file.size > MAX_IMAGE_BYTES) {
    return `This image is ${formatFileSize(file.size)}. The maximum size is ${MAX_IMAGE_MB} MB.`;
  }
  return null;
}
