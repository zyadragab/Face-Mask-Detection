import { apiUrl } from '@/config/env';
import { ApiError, parseErrorDetail } from '@/services/api';
import type { VideoUploadResponse } from '@/types/api';

/** XHR rather than fetch: it reports upload progress. */
export function uploadVideo(file: File, onProgress: (fraction: number) => void, signal: AbortSignal) {
  return new Promise<VideoUploadResponse>((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', apiUrl('/api/video/upload'));
    xhr.responseType = 'json';
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300 && xhr.response) resolve(xhr.response as VideoUploadResponse);
      else reject(new ApiError(parseErrorDetail(xhr.response, `Upload failed (HTTP ${xhr.status}).`), xhr.status));
    };
    xhr.onerror = () => reject(new ApiError('Upload failed. Check that the backend is running.', 0));
    xhr.onabort = () => reject(new ApiError('Upload cancelled.', 0));
    signal.addEventListener('abort', () => xhr.abort());
    const form = new FormData();
    form.append('file', file, file.name);
    xhr.send(form);
  });
}

/** Best effort: the backend also expires old videos itself. */
export function deleteVideo(id: string): void {
  fetch(apiUrl(`/api/video/${id}`), { method: 'DELETE', keepalive: true }).catch(() => {});
}
