/**
 * Capture loop coordinator for client-side inference.
 *
 * Manages the frame capture loop with:
 * - Light frame inference (face presence via FaceDetector) on every frame
 * - Heavy frame capture (JPEG upload) at configurable intervals
 * - Integration with RollingBuffer and WsClient
 *
 * **Gaze / head-pose computation is server-side only.**  The server runs
 * the full MediaPipe FaceLandmarker (478 landmarks, blendshapes, EAR
 * blink filtering) on the raw heavy frame JPEG — see
 * ``src/proctoring_engine/inference/head_pose_gaze.py``.  An earlier
 * version of this module ran a client-side FaceLandmarker and computed
 * a crude iris-offset heuristic, but it was dead code: the server's
 * ``TelemetryLightPayload`` Pydantic model only accepts
 * ``modality: "face_presence"`` (with a required ``face_count`` field),
 * so the client's ``head_pose_gaze`` messages were rejected at
 * validation.  Removed 2026-08-09.
 */

import { WsClient } from './ws-client.js';
import { RollingBuffer } from './rolling-buffer.js';
import { buildEnvelope, TelemetryLightPayload, TelemetryHeavyFramePayload, TelemetryAudioChunkPayload } from './envelope.js';
import { AudioCapture, AudioCaptureConfig } from './audio-capture.js';
import {
  initMediaCapture,
  MediaCaptureResult,
  captureFrameAsJpeg,
  getVideoDimensions,
} from './media-capture.js';
import {
  FaceInferenceRunner,
  FaceDetection,
  normalizeBbox,
} from './face-inference.js';

// ============================================================================
// Types
// ============================================================================

export interface CaptureLoopConfig {
  /** Heavy frame interval in ms (default 2500 = 2.5s) */
  heavyFrameIntervalMs?: number;
  /** Maximum frames per second for light detection (default 15) */
  maxLightFps?: number;
  /** Minimum time between light frame sends in ms (default 1000 = 1s) */
  lightFrameSendIntervalMs?: number;
  /** Enable microphone VAD audio capture alongside webcam (default true). */
  enableAudio?: boolean;
  /** Optional audio capture configuration overrides. */
  audioConfig?: AudioCaptureConfig;
}

export interface CaptureLoopDeps {
  sessionId: string;
  ws: WsClient;
  rollingBuffer: RollingBuffer;
  config?: CaptureLoopConfig;
}

export interface CaptureLoopState {
  isRunning: boolean;
  faceDetectorReady: boolean;
  lastHeavyFrameTimestamp: number;
  frameCount: number;
}

export class CaptureLoopError extends Error {
  constructor(message: string, public readonly cause?: unknown) {
    super(message);
    this.name = 'CaptureLoopError';
  }
}

// ============================================================================
// Capture Loop
// ============================================================================

/**
 * Coordinates webcam capture, face detection, and telemetry sending.
 *
 * Light frames (face presence) are processed on every frame but only
 * sent to the server at `lightFrameSendIntervalMs` intervals.
 * Heavy frames (JPEG) are captured at `heavyFrameIntervalMs`
 * intervals and stored in the rolling buffer.  Server-side inference
 * (gaze, identity, object detection) runs on the heavy frame JPEG.
 */
export class CaptureLoop {
  private sessionId: string;
  private ws: WsClient;
  private rollingBuffer: RollingBuffer;
  private config: Required<CaptureLoopConfig>;

  private mediaCapture: MediaCaptureResult | null = null;
  private faceInference: FaceInferenceRunner | null = null;
  private audioCapture: AudioCapture | null = null;
  private animationFrameId: number | null = null;
  private lastFrameTime: number = 0;
  private lastLightSendTime: number = 0;
  private lastHeavyFrameTime: number = 0;
  private frameCount: number = 0;
  private isRunningFlag: boolean = false;
  private isInitializingFlag: boolean = false;
  private stopRequested: boolean = false;
  private initError: Error | null = null;

  constructor(deps: CaptureLoopDeps) {
    this.sessionId = deps.sessionId;
    this.ws = deps.ws;
    this.rollingBuffer = deps.rollingBuffer;
    this.config = {
      heavyFrameIntervalMs: deps.config?.heavyFrameIntervalMs ?? 2500,
      maxLightFps: deps.config?.maxLightFps ?? 15,
      lightFrameSendIntervalMs: deps.config?.lightFrameSendIntervalMs ?? 1000,
      enableAudio: deps.config?.enableAudio ?? true,
      audioConfig: deps.config?.audioConfig ?? {},
    };
  }

  /**
   * Start the capture loop. Initializes media and inference asynchronously.
   */
  async start(): Promise<void> {
    if (this.isRunningFlag || this.isInitializingFlag) {
      return;
    }

    this.isInitializingFlag = true;
    this.stopRequested = false;
    this.initError = null;

    try {
      // Initialize media capture
      const mediaCapture = await initMediaCapture({
        width: 640,
        height: 480,
        frameRate: 30,
        mirror: true,
      });
      if (this.stopRequested) {
        mediaCapture.destroy();
        this.isInitializingFlag = false;
        return;
      }
      this.mediaCapture = mediaCapture;

      // Initialize face inference
      const faceInference = new FaceInferenceRunner();
      await faceInference.initialize();
      if (this.stopRequested) {
        faceInference.destroy();
        if (this.mediaCapture) {
          this.mediaCapture.destroy();
          this.mediaCapture = null;
        }
        this.isInitializingFlag = false;
        return;
      }
      this.faceInference = faceInference;

      // Start microphone energy-gate VAD alongside webcam. Permission denial
      // or track errors are reported as structured `audio_status` events and
      // never abort the webcam capture loop.
      if (this.config.enableAudio) {
        const userOnChunk = this.config.audioConfig?.onChunk;
        const userOnStatus = this.config.audioConfig?.onStatus;
        const audioCapture = new AudioCapture({
          ...this.config.audioConfig,
          onChunk: (chunk) => {
            const payload: TelemetryAudioChunkPayload = {
              audio: chunk.base64,
              sample_rate_hz: chunk.sampleRateHz,
              duration_ms: 20,
              encoding: chunk.encoding,
              chunk_duration_ms: chunk.chunkDurationMs,
            };
            this.ws.send(
              buildEnvelope(
                'audio_chunk',
                this.sessionId,
                payload,
                new Date(chunk.capturedAtMs),
              ),
            );
            userOnChunk?.(chunk);
          },
          onStatus: (ev) => {
            this.ws.send(
              buildEnvelope('browser_event', this.sessionId, {
                event_type: 'audio_status' as const,
                detail: {
                  state: ev.state,
                  ...(ev.detail ? { message: ev.detail } : {}),
                },
              }),
            );
            userOnStatus?.(ev);
          },
        });
        this.audioCapture = audioCapture;
        await audioCapture.start();
        if (this.stopRequested) {
          audioCapture.stop();
          this.audioCapture = null;
          if (this.faceInference) {
            this.faceInference.destroy();
            this.faceInference = null;
          }
          if (this.mediaCapture) {
            this.mediaCapture.destroy();
            this.mediaCapture = null;
          }
          this.isInitializingFlag = false;
          return;
        }
      }

      this.isRunningFlag = true;
      this.isInitializingFlag = false;

      // Start the frame loop
      this.lastFrameTime = performance.now();
      this.lastLightSendTime = this.lastFrameTime;
      this.lastHeavyFrameTime = this.lastFrameTime;
      this.scheduleNextFrame();
    } catch (err) {
      this.isInitializingFlag = false;
      this.initError = err instanceof Error ? err : new Error(String(err));
      throw new CaptureLoopError('Failed to start capture loop', err);
    }
  }

  /**
   * Stop the capture loop and release resources.
   */
  stop(): void {
    this.stopRequested = true;
    this.isRunningFlag = false;

    if (this.animationFrameId !== null) {
      cancelAnimationFrame(this.animationFrameId);
      this.animationFrameId = null;
    }

    if (this.audioCapture) {
      this.audioCapture.stop();
      this.audioCapture = null;
    }

    if (this.faceInference) {
      this.faceInference.destroy();
      this.faceInference = null;
    }

    if (this.mediaCapture) {
      this.mediaCapture.destroy();
      this.mediaCapture = null;
    }
  }

  /**
   * Check if the loop is running.
   */
  isRunning(): boolean {
    return this.isRunningFlag;
  }

  /**
   * Check if initialization is in progress.
   */
  isInitializing(): boolean {
    return this.isInitializingFlag;
  }

  /**
   * Get the initialization error, if any.
   */
  getInitError(): Error | null {
    return this.initError;
  }

  /**
   * Get current state for UI display.
   */
  getState(): CaptureLoopState {
    return {
      isRunning: this.isRunningFlag,
      faceDetectorReady: this.faceInference?.isReady() ?? false,
      lastHeavyFrameTimestamp: this.lastHeavyFrameTime,
      frameCount: this.frameCount,
    };
  }

  private scheduleNextFrame(): void {
    if (!this.isRunningFlag) {
      return;
    }

    this.animationFrameId = requestAnimationFrame(timestamp => this.processFrame(timestamp));
  }

  private processFrame(timestamp: number): void {
    if (!this.isRunningFlag || !this.mediaCapture || !this.faceInference) {
      return;
    }

    const video = this.mediaCapture.video;

    // Check if video is ready
    if (video.readyState < 2) {
      this.scheduleNextFrame();
      return;
    }

    // Frame rate limiting for light inference
    const elapsed = timestamp - this.lastFrameTime;
    const minFrameInterval = 1000 / this.config.maxLightFps;

    if (elapsed < minFrameInterval) {
      this.scheduleNextFrame();
      return;
    }

    this.lastFrameTime = timestamp;
    this.frameCount++;

    const [videoWidth, videoHeight] = getVideoDimensions(video);

    // Run face detection (light inference) on every frame
    const detection = this.faceInference.detectFaces(video, timestamp);

    if (detection) {
      // Send light telemetry at configured interval
      if (timestamp - this.lastLightSendTime >= this.config.lightFrameSendIntervalMs) {
        this.sendLightTelemetry(detection, videoWidth, videoHeight);
        this.lastLightSendTime = timestamp;
      }
    }

    // Check if it's time for a heavy frame
    if (timestamp - this.lastHeavyFrameTime >= this.config.heavyFrameIntervalMs) {
      this.processHeavyFrame(video, videoWidth, videoHeight);
      this.lastHeavyFrameTime = timestamp;
    }

    this.scheduleNextFrame();
  }

  private sendLightTelemetry(
    detection: FaceDetection,
    videoWidth: number,
    videoHeight: number
  ): void {
    const payload: TelemetryLightPayload = {
      modality: 'face_presence',
      face_count: detection.faceCount,
      confidence: detection.confidence,
    };

    // Normalize bounding box if present
    if (detection.bbox && videoWidth > 0 && videoHeight > 0) {
      payload.bbox = normalizeBbox(detection.bbox, videoWidth, videoHeight);
    }

    const envelope = buildEnvelope('telemetry_light', this.sessionId, payload);
    this.ws.send(envelope);
  }

  private processHeavyFrame(
    video: HTMLVideoElement,
    videoWidth: number,
    videoHeight: number
  ): void {
    // Capture JPEG
    const jpegBase64 = captureFrameAsJpeg(video, 0.85);
    if (!jpegBase64) {
      return;
    }

    // Use wall-clock UTC epoch ms (Date.now()), NOT rAF DOMHighResTimeStamp,
    // so RollingBuffer eviction and backend GazeAwayEvent windows match.
    const capturedAtMs = Date.now();

    // Add to rolling buffer (JPEG only — the server runs its own
    // FaceLandmarker on the raw frame for gaze/identity/object
    // detection, so no client-side landmarks are stored).
    const bufferEntry = {
      timestamp: capturedAtMs,
      jpegBase64,
      landmarks: null,
      dimensions: [videoWidth, videoHeight] as [number, number],
    };
    this.rollingBuffer.add(bufferEntry);

    // Send heavy frame envelope
    const payload: TelemetryHeavyFramePayload = {
      frame: jpegBase64,
      resolution: [videoWidth, videoHeight],
      encoding: 'jpeg',
    };

    const envelope = buildEnvelope(
      'telemetry_heavy_frame',
      this.sessionId,
      payload,
      new Date(capturedAtMs),
    );
    this.ws.send(envelope);
  }
}

/**
 * Create and start a capture loop.
 *
 * @param deps - Dependencies (sessionId, ws, rollingBuffer, config)
 * @returns Started capture loop
 */
export async function createCaptureLoop(deps: CaptureLoopDeps): Promise<CaptureLoop> {
  const loop = new CaptureLoop(deps);
  await loop.start();
  return loop;
}
