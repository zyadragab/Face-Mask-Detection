/**
 * Types for the backend contract. Verified against backend/app/schemas.py,
 * backend/app/routers/*.py and backend/API.md (do not add fields that the backend does not send).
 */

export type ClassName = 'with_mask' | 'without_mask' | 'mask_weared_incorrect';

export interface BBox {
  /** Pixels, origin top-left, in the coordinate space of frame_width x frame_height. */
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface Face {
  /** Position in the left-to-right order within the frame. NOT a tracking id. */
  id: number;
  bbox: BBox;
  class_index: number;
  class_name: ClassName;
  /** Backend wording ("Mask Worn Incorrectly"). The UI uses lib/classStyle.ts instead. */
  label: string;
  /** Softmax probability of the predicted class, in percent. */
  confidence: number;
  /** Softmax probability per class, in percent. */
  probabilities: Record<ClassName, number>;
  /** YuNet face-detection confidence, in percent. */
  detection_score: number;
  color: string;
}

/** Always describes ONE image or ONE frame. Never cumulative. */
export interface Statistics {
  total_faces: number;
  with_mask: number;
  without_mask: number;
  incorrect_mask: number;
}

/** Fields shared by image, live and video results. */
export interface FrameResultBase {
  /** "No face detected" when nothing was found, otherwise null. */
  message: string | null;
  /** Size of the returned (possibly downscaled) frame. All bbox values refer to it. */
  frame_width: number;
  frame_height: number;
  faces: Face[];
  statistics: Statistics;
  processing_time_ms: number;
  timings_ms: Record<string, number>;
  /** data:image/jpeg;base64,... (null when return_image=false) */
  annotated_image: string | null;
}

export interface ImagePredictionResponse extends FrameResultBase {
  success: boolean;
}

export interface HealthResponse {
  status: string;
  device: string;
  classes: Record<ClassName, number>;
  checkpoint_epoch: number;
  checkpoint_sha256: string;
  detector: string;
  detection_score_threshold: number;
  crop_margin: number;
  crop_square: boolean;
  opencv_version: string;
  warmup_ms: Record<string, number> | null;
}

export interface VideoUploadResponse {
  video_id: string;
  filename: string;
  width: number;
  height: number;
  fps: number;
  frame_count: number;
  duration_seconds: number;
  /** WebSocket path, e.g. /ws/video/<id> */
  stream_url: string;
}

// ---- WebSocket messages ---------------------------------------------------------

export interface ServerErrorMessage {
  type: 'error';
  message: string;
}

export interface LiveFrameMessage extends FrameResultBase {
  type: 'frame';
  frame_id: number;
  dropped_frames: number;
}

export type LiveServerMessage = LiveFrameMessage | ServerErrorMessage;

export interface VideoInfoMessage {
  type: 'info';
  video_id: string;
  width: number;
  height: number;
  fps: number;
  frame_count: number;
  duration_seconds: number;
  frame_stride: number;
  output_fps: number;
}

export interface VideoFrameMessage extends FrameResultBase {
  type: 'frame';
  frame_index: number;
  timestamp_seconds: number;
  /** 0..1, or null when the container does not report a frame count. */
  progress: number | null;
}

export interface VideoEndMessage {
  type: 'end';
  processed_frames: number;
  skipped_frames: number;
}

export type VideoServerMessage =
  | VideoInfoMessage
  | VideoFrameMessage
  | VideoEndMessage
  | ServerErrorMessage;

/** FastAPI error body: `detail` is a string, or a list for 422 validation errors. */
export interface ApiErrorBody {
  detail?: string | Array<{ msg?: string }>;
}
