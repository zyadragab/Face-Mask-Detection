import { useCallback, useEffect, useRef, useState } from 'react';
import { wsUrl } from '@/config/env';
import { parseMessage, validateVideoFile } from '@/lib/stream';
import { deleteVideo, uploadVideo } from '@/services/video';
import type { VideoFrameMessage, VideoServerMessage, VideoUploadResponse } from '@/types/api';

export type VideoStatus = 'idle' | 'ready' | 'uploading' | 'processing' | 'done' | 'stopped';

export function useVideoAnalysis() {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [status, setStatus] = useState<VideoStatus>('idle');
  const [uploaded, setUploaded] = useState(0);
  const [frame, setFrame] = useState<VideoFrameMessage | null>(null);
  const [error, setError] = useState<string | null>(null);
  const uploadRef = useRef<AbortController | null>(null);
  const socketRef = useRef<WebSocket | null>(null);
  const serverRef = useRef<VideoUploadResponse | null>(null);

  const halt = useCallback(() => {
    uploadRef.current?.abort();
    uploadRef.current = null;
    const socket = socketRef.current;
    socketRef.current = null; // handlers of a replaced socket are ignored
    socket?.close();
  }, []);

  const discard = useCallback(() => {
    halt();
    if (serverRef.current) deleteVideo(serverRef.current.video_id);
    serverRef.current = null;
  }, [halt]);

  useEffect(() => discard, [discard]);

  useEffect(() => {
    if (!file) return setPreviewUrl(null);
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const select = useCallback((next: File | null) => {
    const problem = next && validateVideoFile(next);
    if (problem) return setError(problem);
    discard();
    setFile(next);
    setFrame(null);
    setError(null);
    setStatus(next ? 'ready' : 'idle');
  }, [discard]);

  const stream = useCallback((info: VideoUploadResponse) => {
    const socket = new WebSocket(wsUrl(info.stream_url));
    socketRef.current = socket;
    let finished = false;
    const fail = (message: string) => {
      finished = true;
      setError(message);
      setStatus('stopped');
    };
    socket.onmessage = (event) => {
      if (socketRef.current !== socket) return;
      const message = parseMessage<VideoServerMessage>(event.data);
      if (message?.type === 'frame') setFrame(message);
      else if (message?.type === 'end') {
        finished = true;
        setStatus('done');
      } else if (message?.type === 'error') {
        // The stored file may have expired: upload again on the next run.
        if (message.message.startsWith('Video not found')) serverRef.current = null;
        fail(message.message);
      }
    };
    socket.onclose = () => {
      if (socketRef.current === socket && !finished) fail('The connection closed before the video finished.');
    };
  }, []);

  const run = useCallback(async () => {
    if (!file || uploadRef.current) return;
    halt();
    setError(null);
    setFrame(null);
    if (!serverRef.current) {
      const controller = new AbortController();
      uploadRef.current = controller;
      setStatus('uploading');
      setUploaded(0);
      try {
        const info = await uploadVideo(file, setUploaded, controller.signal);
        if (controller.signal.aborted) return deleteVideo(info.video_id);
        serverRef.current = info;
      } catch (e) {
        if (controller.signal.aborted) return;
        setError(e instanceof Error ? e.message : 'Upload failed.');
        setStatus('ready');
        return;
      } finally {
        if (uploadRef.current === controller) uploadRef.current = null;
      }
    }
    setStatus('processing');
    stream(serverRef.current);
  }, [file, halt, stream]);

  const cancel = useCallback(() => {
    halt();
    setStatus(serverRef.current ? 'stopped' : 'ready');
  }, [halt]);

  return { file, previewUrl, status, uploaded, frame, error, select, run, cancel };
}
