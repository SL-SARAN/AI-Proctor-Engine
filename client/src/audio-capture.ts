/**
 * Browser audio capture with lightweight energy-gate VAD and MediaRecorder chunking.
 *
 * - Requests microphone access with echoCancellation, noiseSuppression, and
 *   autoGainControl enabled.
 * - Handles permission denial, missing devices, and mid-exam track mute/ended
 *   events gracefully via structured `onStatus` callbacks (never crashing the
 *   webcam CaptureLoop).
 * - Polls an `AudioContext` + `AnalyserNode` time-domain RMS energy gate and
 *   records 3-to-5-second `MediaRecorder` chunks (preferring
 *   `audio/webm;codecs=opus`, falling back to `audio/ogg;codecs=opus` or the
 *   browser default) ONLY when speech energy crosses threshold (or on an
 *   optional baseline interval).
 * - Stamps every chunk with `Date.now()` at capture start so buffered chunks
 *   drain in chronological order across Wi-Fi reconnects.
 * - Releases all timers, MediaRecorder instances, AudioContext, and
 *   MediaStreamTracks synchronously inside `stop()` so the browser's red
 *   recording indicator turns off immediately.
 */

import { AudioEncoding } from './envelope.js';

export type AudioStatusState =
  | 'ready'
  | 'permission_denied'
  | 'not_found'
  | 'unavailable'
  | 'track_muted'
  | 'track_unmuted'
  | 'track_ended'
  | 'error';

export interface AudioStatusEvent {
  state: AudioStatusState;
  detail?: string;
}

export interface RecordedAudioChunk {
  base64: string;
  encoding: AudioEncoding;
  sampleRateHz: 8000 | 16000 | 32000 | 48000;
  chunkDurationMs: number;
  capturedAtMs: number;
  isBaseline: boolean;
}

export interface AudioCaptureConfig {
  /** RMS amplitude threshold [0..1] for speech detection (default 0.02). */
  energyThreshold?: number;
  /** How often to sample analyser RMS energy in ms (default 150). */
  vadPollIntervalMs?: number;
  /** Duration of each recorded MediaRecorder chunk in ms (default 4000). */
  chunkDurationMs?: number;
  /** Optional periodic baseline/keepalive chunk interval in ms (0 = disabled). */
  baselineIntervalMs?: number;
  /** Callback invoked with each encoded speech (or baseline) chunk. */
  onChunk?: (chunk: RecordedAudioChunk) => void;
  /** Callback invoked for permission, device, and track-lifecycle events. */
  onStatus?: (event: AudioStatusEvent) => void;
}

const VALID_SAMPLE_RATES = [8000, 16000, 32000, 48000] as const;

export function selectSupportedAudioMimeType(): {
  mimeType: string;
  encoding: AudioEncoding;
} {
  if (typeof MediaRecorder === 'undefined') {
    return { mimeType: '', encoding: 'unknown' };
  }
  const isSupported =
    typeof MediaRecorder.isTypeSupported === 'function'
      ? (t: string) => MediaRecorder.isTypeSupported(t)
      : () => false;

  if (isSupported('audio/webm;codecs=opus')) {
    return { mimeType: 'audio/webm;codecs=opus', encoding: 'webm_opus' };
  }
  if (isSupported('audio/ogg;codecs=opus')) {
    return { mimeType: 'audio/ogg;codecs=opus', encoding: 'ogg_opus' };
  }
  return { mimeType: '', encoding: 'unknown' };
}

function encodingFromMimeType(mimeType: string, fallback: AudioEncoding): AudioEncoding {
  const lower = mimeType.toLowerCase();
  if (lower.includes('ogg')) return 'ogg_opus';
  if (lower.includes('webm')) return 'webm_opus';
  return fallback;
}

function nearestValidSampleRate(
  rate: number | undefined,
): 8000 | 16000 | 32000 | 48000 {
  if (!rate || !Number.isFinite(rate)) return 48000;
  let best: 8000 | 16000 | 32000 | 48000 = 48000;
  let bestDiff = Math.abs(rate - best);
  for (const candidate of VALID_SAMPLE_RATES) {
    const diff = Math.abs(rate - candidate);
    if (diff < bestDiff) {
      best = candidate;
      bestDiff = diff;
    }
  }
  return best;
}

function computeRmsFromAnalyser(analyser: AnalyserNode): number {
  const size = analyser.fftSize || 512;
  if (typeof analyser.getFloatTimeDomainData === 'function') {
    const samples = new Float32Array(size);
    analyser.getFloatTimeDomainData(samples);
    let sumSq = 0;
    for (let i = 0; i < samples.length; i++) {
      const s = samples[i] ?? 0;
      sumSq += s * s;
    }
    return samples.length > 0 ? Math.sqrt(sumSq / samples.length) : 0;
  }
  if (typeof analyser.getByteTimeDomainData === 'function') {
    const samples = new Uint8Array(size);
    analyser.getByteTimeDomainData(samples);
    let sumSq = 0;
    for (let i = 0; i < samples.length; i++) {
      const centered = ((samples[i] ?? 128) - 128) / 128;
      sumSq += centered * centered;
    }
    return samples.length > 0 ? Math.sqrt(sumSq / samples.length) : 0;
  }
  return 0;
}

function arrayBufferToBase64(buffer: ArrayBuffer): string {
  const bytes = new Uint8Array(buffer);
  let binary = '';
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
  }
  return btoa(binary);
}

function readBlobAsArrayBuffer(blob: Blob): Promise<ArrayBuffer> {
  if (typeof blob.arrayBuffer === 'function') {
    return blob.arrayBuffer();
  }
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result as ArrayBuffer);
    reader.onerror = () => reject(reader.error ?? new Error('FileReader failed'));
    reader.readAsArrayBuffer(blob);
  });
}

export class AudioCapture {
  private readonly energyThreshold: number;
  private readonly vadPollIntervalMs: number;
  private readonly chunkDurationMs: number;
  private readonly baselineIntervalMs: number;
  private readonly onChunk: (chunk: RecordedAudioChunk) => void;
  private readonly onStatus: (event: AudioStatusEvent) => void;

  private stream: MediaStream | null = null;
  private track: MediaStreamTrack | null = null;
  private audioContext: AudioContext | null = null;
  private sourceNode: MediaStreamAudioSourceNode | null = null;
  private analyser: AnalyserNode | null = null;
  private recorder: MediaRecorder | null = null;
  private vadTimer: ReturnType<typeof setInterval> | null = null;
  private chunkStopTimer: ReturnType<typeof setTimeout> | null = null;
  private lastChunkSentAtMs = 0;
  private active = false;
  private stopped = false;
  private generation = 0;

  private readonly handleMute = () => {
    this.onStatus({ state: 'track_muted', detail: 'Microphone track muted.' });
  };
  private readonly handleUnmute = () => {
    this.onStatus({ state: 'track_unmuted', detail: 'Microphone track unmuted.' });
  };
  private readonly handleEnded = () => {
    this.stop();
    this.onStatus({ state: 'track_ended', detail: 'Microphone track ended.' });
  };

  constructor(config: AudioCaptureConfig = {}) {
    this.energyThreshold =
      typeof config.energyThreshold === 'number' && Number.isFinite(config.energyThreshold)
        ? config.energyThreshold
        : 0.02;
    const rawPoll =
      typeof config.vadPollIntervalMs === 'number' && Number.isFinite(config.vadPollIntervalMs)
        ? config.vadPollIntervalMs
        : 150;
    this.vadPollIntervalMs = Math.max(20, Math.round(rawPoll));
    const rawChunk =
      typeof config.chunkDurationMs === 'number' && Number.isFinite(config.chunkDurationMs)
        ? config.chunkDurationMs
        : 4000;
    this.chunkDurationMs = Math.min(60000, Math.max(50, Math.round(rawChunk)));
    const rawBaseline =
      typeof config.baselineIntervalMs === 'number' && Number.isFinite(config.baselineIntervalMs)
        ? config.baselineIntervalMs
        : 0;
    this.baselineIntervalMs = Math.max(0, Math.round(rawBaseline));
    this.onChunk = config.onChunk ?? (() => {});
    this.onStatus = config.onStatus ?? (() => {});
  }

  /**
   * Request microphone permission, wire energy-gate VAD, and start monitoring.
   * Never throws on denial/unavailability; reports via `onStatus` instead.
   * Returns `true` if audio monitoring started, `false` otherwise.
   */
  public async start(): Promise<boolean> {
    if (this.active) return true;
    const gen = ++this.generation;
    this.stopped = false;

    if (!navigator.mediaDevices?.getUserMedia) {
      this.onStatus({
        state: 'unavailable',
        detail: 'getUserMedia is not available for audio capture.',
      });
      return false;
    }

    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
        video: false,
      });
    } catch (err) {
      if (this.stopped || gen !== this.generation) {
        return false;
      }
      const name = err instanceof Error ? err.name : '';
      const msg = err instanceof Error ? err.message : String(err);
      if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
        this.onStatus({ state: 'permission_denied', detail: msg });
      } else if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
        this.onStatus({ state: 'not_found', detail: msg });
      } else {
        this.onStatus({ state: 'error', detail: msg });
      }
      return false;
    }

    // If stop() or a newer start() ran while waiting on the permission prompt,
    // release this stream immediately.
    if (this.stopped || gen !== this.generation) {
      stream.getTracks().forEach((t) => t.stop());
      return false;
    }

    const audioTracks = stream.getAudioTracks();
    const track = audioTracks[0] ?? null;
    if (!track) {
      stream.getTracks().forEach((t) => t.stop());
      this.onStatus({
        state: 'not_found',
        detail: 'No audio track returned by getUserMedia.',
      });
      return false;
    }

    this.stream = stream;
    this.track = track;
    track.addEventListener('mute', this.handleMute);
    track.addEventListener('unmute', this.handleUnmute);
    track.addEventListener('ended', this.handleEnded);

    const AudioCtxCtor =
      globalThis.AudioContext ??
      (globalThis as unknown as { webkitAudioContext?: typeof AudioContext })
        .webkitAudioContext;

    if (!AudioCtxCtor || typeof MediaRecorder === 'undefined') {
      this.onStatus({
        state: 'unavailable',
        detail: 'AudioContext or MediaRecorder is unavailable in this browser.',
      });
      this.stop();
      return false;
    }

    try {
      const ctx = new AudioCtxCtor();
      this.audioContext = ctx;
      if (ctx.state === 'suspended' && typeof ctx.resume === 'function') {
        try {
          await ctx.resume();
        } catch {
          // Reported below if state remains suspended
        }
        if (this.stopped || gen !== this.generation) {
          // Clean up only this invocation's local resources so a newer
          // concurrent start() is never torn down.
          if (this.audioContext === ctx) {
            this.audioContext = null;
          }
          try {
            if ((ctx.state as AudioContextState) !== 'closed') {
              void ctx.close().catch(() => {});
            }
          } catch {
            // Ignore
          }
          track.removeEventListener('mute', this.handleMute);
          track.removeEventListener('unmute', this.handleUnmute);
          track.removeEventListener('ended', this.handleEnded);
          if (this.track === track) {
            this.track = null;
          }
          if (this.stream === stream) {
            this.stream = null;
          }
          stream.getTracks().forEach((t) => {
            try {
              t.stop();
            } catch {
              // Ignore
            }
          });
          return false;
        }
      }
      if (ctx.state === 'suspended') {
        this.onStatus({
          state: 'unavailable',
          detail: 'AudioContext is suspended; browser autoplay policy prevented resume.',
        });
        this.stop();
        return false;
      }
      const source = ctx.createMediaStreamSource(stream);
      this.sourceNode = source;
      const analyser = ctx.createAnalyser();
      this.analyser = analyser;
      analyser.fftSize = 512;
      source.connect(analyser);

      this.active = true;
      this.lastChunkSentAtMs = Date.now();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.onStatus({ state: 'error', detail: `AudioContext init failed: ${msg}` });
      this.stop();
      return false;
    }

    this.onStatus({ state: 'ready', detail: 'Microphone monitoring active.' });
    this.vadTimer = setInterval(() => this.pollVad(), this.vadPollIntervalMs);
    return true;
  }

  public isActive(): boolean {
    return this.active;
  }

  /**
   * Synchronously tear down timers, MediaRecorder, AudioContext, and all
   * MediaStreamTracks so the browser's red mic indicator turns off at once.
   */
  public stop(): void {
    this.generation++;
    this.stopped = true;
    this.active = false;

    if (this.vadTimer !== null) {
      clearInterval(this.vadTimer);
      this.vadTimer = null;
    }
    if (this.chunkStopTimer !== null) {
      clearTimeout(this.chunkStopTimer);
      this.chunkStopTimer = null;
    }

    if (this.recorder) {
      const rec = this.recorder;
      this.recorder = null;
      rec.ondataavailable = null;
      rec.onstop = null;
      rec.onerror = null;
      try {
        if (rec.state !== 'inactive') {
          rec.stop();
        }
      } catch {
        // Ignore already-stopped recorder errors
      }
    }

    if (this.track) {
      this.track.removeEventListener('mute', this.handleMute);
      this.track.removeEventListener('unmute', this.handleUnmute);
      this.track.removeEventListener('ended', this.handleEnded);
      this.track = null;
    }

    if (this.sourceNode) {
      try {
        this.sourceNode.disconnect();
      } catch {
        // Ignore
      }
      this.sourceNode = null;
    }
    if (this.analyser) {
      try {
        this.analyser.disconnect();
      } catch {
        // Ignore
      }
      this.analyser = null;
    }

    if (this.audioContext) {
      const ctx = this.audioContext;
      this.audioContext = null;
      try {
        if (ctx.state !== 'closed') {
          void ctx.close().catch(() => {});
        }
      } catch {
        // Ignore
      }
    }

    if (this.stream) {
      const stream = this.stream;
      this.stream = null;
      stream.getTracks().forEach((t) => {
        try {
          t.stop();
        } catch {
          // Ignore
        }
      });
    }
  }

  private pollVad(): void {
    if (!this.active || this.stopped || !this.analyser || this.recorder) {
      return;
    }
    if (this.track?.muted || this.track?.readyState === 'ended') {
      return;
    }
    const rms = computeRmsFromAnalyser(this.analyser);
    const speechDetected = rms >= this.energyThreshold;
    const baselineDue =
      this.baselineIntervalMs > 0 &&
      Date.now() - this.lastChunkSentAtMs >= this.baselineIntervalMs;

    if (speechDetected || baselineDue) {
      this.startChunkRecording(!speechDetected && baselineDue);
    }
  }

  private startChunkRecording(isBaseline: boolean): void {
    if (!this.stream || this.stopped || this.recorder) {
      return;
    }
    const { mimeType, encoding: fallbackEncoding } = selectSupportedAudioMimeType();
    const capturedAtMs = Date.now();
    const sampleRateHz = nearestValidSampleRate(this.audioContext?.sampleRate);
    const parts: Blob[] = [];

    let rec: MediaRecorder;
    try {
      rec = mimeType
        ? new MediaRecorder(this.stream, { mimeType })
        : new MediaRecorder(this.stream);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.onStatus({ state: 'error', detail: `MediaRecorder init failed: ${msg}` });
      return;
    }

    const gen = this.generation;
    this.recorder = rec;

    rec.ondataavailable = (ev: BlobEvent) => {
      if (this.stopped || gen !== this.generation) return;
      if (ev.data && ev.data.size > 0) {
        parts.push(ev.data);
      }
    };

    rec.onerror = () => {
      if (this.chunkStopTimer !== null) {
        clearTimeout(this.chunkStopTimer);
        this.chunkStopTimer = null;
      }
      if (this.recorder === rec) {
        this.recorder = null;
      }
      rec.ondataavailable = null;
      rec.onstop = null;
      rec.onerror = null;
      try {
        if (rec.state !== 'inactive') {
          rec.stop();
        }
      } catch {
        // Ignore already-stopped recorder errors
      }
      this.onStatus({ state: 'error', detail: 'MediaRecorder error during capture.' });
    };

    rec.onstop = () => {
      if (this.chunkStopTimer !== null) {
        clearTimeout(this.chunkStopTimer);
        this.chunkStopTimer = null;
      }
      if (this.recorder === rec) {
        this.recorder = null;
      }
      if (this.stopped || gen !== this.generation || parts.length === 0) {
        return;
      }
      const effectiveMime = rec.mimeType || mimeType || 'audio/webm';
      const encoding = encodingFromMimeType(effectiveMime, fallbackEncoding);
      const combined = new Blob(parts, { type: effectiveMime });
      void readBlobAsArrayBuffer(combined)
        .then((buf) => {
          if (this.stopped || gen !== this.generation || buf.byteLength === 0) return;
          this.onChunk({
            base64: arrayBufferToBase64(buf),
            encoding,
            sampleRateHz,
            chunkDurationMs: this.chunkDurationMs,
            capturedAtMs,
            isBaseline,
          });
        })
        .catch(() => {
          // Ignore read errors after teardown
        });
    };

    try {
      rec.start();
    } catch (err) {
      this.recorder = null;
      const msg = err instanceof Error ? err.message : String(err);
      this.onStatus({ state: 'error', detail: `MediaRecorder start failed: ${msg}` });
      return;
    }

    this.lastChunkSentAtMs = capturedAtMs;

    this.chunkStopTimer = setTimeout(() => {
      this.chunkStopTimer = null;
      try {
        if (rec.state !== 'inactive') {
          rec.stop();
        }
      } catch {
        // Ignore
      }
    }, this.chunkDurationMs);
  }
}
