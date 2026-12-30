import { useCallback, useEffect, useRef, useState } from 'react';
import type { DetectionCanvasHandle } from '@/components/detection/DetectionCanvas';
import { wsUrl } from '@/config/env';
import { captureSize, parseMessage } from '@/lib/stream';
import type { LiveFrameMessage, LiveServerMessage } from '@/types/api';

export type LiveStatus = 'idle' | 'starting' | 'connecting' | 'live' | 'reconnecting';
const MAX_RETRIES = 5;

function cameraError(error: unknown): string {
  const name = error instanceof DOMException ? error.name : '';
  if (name === 'NotAllowedError') return 'Camera permission was denied. Allow it in the browser address bar, then start again.';
  if (name === 'NotFoundError') return 'No camera was found on this device.';
  if (name === 'NotReadableError') return 'The camera is in use by another application.';
  return 'The camera is unavailable. Open the app on http://localhost and check your camera.';
}

export function useLiveCamera() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const overlayRef = useRef<DetectionCanvasHandle>(null);
  const cleanupRef = useRef<() => void>(() => {});
  const [status, setStatus] = useState<LiveStatus>('idle');
  const [result, setResult] = useState<LiveFrameMessage | null>(null);
  const [error, setError] = useState<string | null>(null);

  const stop = useCallback(() => {
    cleanupRef.current();
    cleanupRef.current = () => {};
    overlayRef.current?.draw(null);
    setResult(null);
    setStatus('idle');
  }, []);

  const start = useCallback(async () => {
    stop();
    setError(null);
    setStatus('starting');

    let active = true;
    let stream: MediaStream | null = null;
    let socket: WebSocket | null = null;
    let retry = 0;
    let timer = 0;
    let raf = 0;
    cleanupRef.current = () => {
      active = false;
      clearTimeout(timer);
      cancelAnimationFrame(raf);
      socket?.close();
      stream?.getTracks().forEach((track) => track.stop());
      if (videoRef.current) videoRef.current.srcObject = null;
    };
    const fail = (message: string) => {
      stop();
      setError(message);
    };

    try {
      const media = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 } }, audio: false });
      // Stopped or left the page while the permission prompt was open.
      if (!active) return media.getTracks().forEach((track) => track.stop());
      stream = media;
      const video = videoRef.current!;
      video.srcObject = media;
      await video.play();
      media.getVideoTracks()[0]?.addEventListener('ended', () => active && fail('The camera was disconnected.'));
    } catch (e) {
      if (active) fail(cameraError(e));
      return;
    }
    if (!active) return;

    const canvas = document.createElement('canvas');
    // One frame in flight: the next is sent only after the server answers, so no queue builds up.
    const send = (ws: WebSocket) => {
      raf = requestAnimationFrame(() => {
        const video = videoRef.current;
        if (!active || ws !== socket || ws.readyState !== WebSocket.OPEN || !video) return;
        if (!video.videoWidth) return send(ws);
        const size = captureSize({ width: video.videoWidth, height: video.videoHeight });
        canvas.width = size.width;
        canvas.height = size.height;
        canvas.getContext('2d')!.drawImage(video, 0, 0, size.width, size.height);
        canvas.toBlob((blob) => blob && ws.readyState === WebSocket.OPEN && ws.send(blob), 'image/jpeg', 0.8);
      });
    };

    const connect = () => {
      const ws = new WebSocket(wsUrl('/ws/live'));
      socket = ws;
      ws.onopen = () => {
        setStatus('live');
        setError(null);
        send(ws);
      };
      ws.onmessage = (event) => {
        if (!active) return;
        const message = parseMessage<LiveServerMessage>(event.data);
        if (message?.type === 'frame') {
          retry = 0;
          setError(null);
          setResult(message);
          overlayRef.current?.draw({
            faces: message.faces,
            frame: { width: message.frame_width, height: message.frame_height },
          });
        } else if (message?.type === 'error') setError(message.message);
        send(ws);
      };
      ws.onclose = () => {
        if (!active) return;
        overlayRef.current?.draw(null);
        setResult(null);
        if (retry >= MAX_RETRIES) return fail('Lost the connection to the backend. Check that it is running, then start again.');
        setStatus('reconnecting');
        timer = window.setTimeout(connect, Math.min(1000 * 2 ** retry++, 8000));
      };
    };
    setStatus('connecting');
    connect();
  }, [stop]);

  useEffect(() => () => cleanupRef.current(), []);

  return { videoRef, overlayRef, status, result, error, start, stop };
}
