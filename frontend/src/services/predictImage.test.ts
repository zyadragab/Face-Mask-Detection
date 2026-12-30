import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError, predictImage } from '@/services/api';

const okBody = {
  success: true,
  message: null,
  frame_width: 1024,
  frame_height: 512,
  faces: [],
  statistics: { total_faces: 0, with_mask: 0, without_mask: 0, incorrect_mask: 0 },
  processing_time_ms: 42.5,
  timings_ms: {},
  annotated_image: null,
};

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });

const image = new File([new Uint8Array([1, 2, 3])], 'photo.jpg', { type: 'image/jpeg' });

afterEach(() => vi.unstubAllGlobals());

describe('predictImage', () => {
  it('POSTs multipart field "file" to /api/image/predict with return_image=false', async () => {
    const fetchMock = vi.fn().mockResolvedValue(json(okBody));
    vi.stubGlobal('fetch', fetchMock);

    const result = await predictImage(image);

    expect(result).toEqual(okBody);
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe('http://127.0.0.1:8000/api/image/predict?return_image=false');
    expect(init.method).toBe('POST');
    const body = init.body as FormData;
    expect(body).toBeInstanceOf(FormData);
    expect((body.get('file') as File).name).toBe('photo.jpg');
    // The browser must set the multipart boundary itself.
    expect(new Headers(init.headers).has('Content-Type')).toBe(false);
  });

  it.each([
    [400, 'The data is not a valid or supported image.'],
    [413, 'Image is larger than 20 MB.'],
    [503, 'Models are not loaded.'],
  ])('surfaces the backend detail for HTTP %i', async (status, detail) => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(json({ detail }, status)));
    await expect(predictImage(image)).rejects.toMatchObject({ name: 'ApiError', status, message: detail });
  });

  it('joins FastAPI 422 validation messages', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(json({ detail: [{ msg: 'Field required' }] }, 422)));
    await expect(predictImage(image)).rejects.toMatchObject({ status: 422, message: 'Field required' });
  });

  it('falls back to a generic message when the error body is not JSON', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response('boom', { status: 500 })));
    await expect(predictImage(image)).rejects.toMatchObject({ status: 500, message: 'The backend returned HTTP 500.' });
  });

  it('reports an unreachable backend as status 0', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')));
    const error = await predictImage(image).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ status: 0 });
    expect((error as ApiError).message).toMatch(/Cannot reach the backend/);
  });

  it('does not wrap a cancellation by the caller', async () => {
    const controller = new AbortController();
    vi.stubGlobal(
      'fetch',
      vi.fn((_url: string, init: RequestInit) =>
        new Promise((_resolve, reject) => {
          init.signal?.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')));
        }),
      ),
    );
    const pending = predictImage(image, controller.signal);
    controller.abort();
    const error = await pending.catch((e: unknown) => e);
    expect(error).not.toBeInstanceOf(ApiError);
    expect((error as DOMException).name).toBe('AbortError');
  });

  it('reports an unreadable success body', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response('not json', { status: 200 })));
    await expect(predictImage(image)).rejects.toMatchObject({ message: 'The backend returned an unreadable response.' });
  });
});
