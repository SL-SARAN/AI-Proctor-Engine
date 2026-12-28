/**
 * Tests for Step G: browser audio capture with energy-gate VAD, codec fallback,
 * permission/track-event handling, OfflineBuffer compatibility, and teardown.
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import {
  AudioCapture,
  AudioStatusEvent,
  RecordedAudioChunk,
  selectSupportedAudioMimeType,
} from '../src/audio-capture.js';
import { buildEnvelope } from '../src/envelope.js';
import { OfflineBuffer } from '../src/offline-buffer.js';

type Listener = () => void;

class MockAudioTrack {
  muted = false;
  readyState: MediaStreamTrackState = 'live';
  stop = vi.fn(() => {
    this.readyState = 'ended';
  });
  private listeners = new Map<string, Set<Listener>>();

  addEventListener(name: string, fn: Listener) {
    if (!this.listeners.has(name)) this.listeners.set(name, new Set());
    this.listeners.get(name)!.add(fn);
  }

  removeEventListener(name: string, fn: Listener) {
    this.listeners.get(name)?.delete(fn);
  }

  dispatch(name: string) {
    if (name === 'mute') this.muted = true;
    if (name === 'unmute') this.muted = false;
    if (name === 'ended') this.readyState = 'ended';
    this.listeners.get(name)?.forEach((fn) => fn());
  }
}

class MockMediaStream {
  constructor(private readonly tracks: MockAudioTrack[]) {}
  getAudioTracks() {
    return this.tracks;
  }
  getTracks() {
    return this.tracks;
  }
}

class MockMediaRecorder {
  static isTypeSupported = vi.fn((t: string): boolean => t === 'audio/webm;codecs=opus');
  static instances: MockMediaRecorder[] = [];

  state: 'inactive' | 'recording' = 'inactive';
  mimeType: string;
  ondataavailable: ((ev: { data: Blob }) => void) | null = null;
  onstop: (() => void) | null = null;
  onerror: (() => void) | null = null;

  constructor(_stream: unknown, opts?: { mimeType?: string }) {
    this.mimeType = opts?.mimeType ?? 'audio/webm;codecs=opus';
    MockMediaRecorder.instances.push(this);
  }

  start = vi.fn(() => {
    this.state = 'recording';
  });

  stop = vi.fn(() => {
    if (this.state === 'inactive') return;
    this.state = 'inactive';
    this.ondataavailable?.({
      data: new Blob([new Uint8Array([1, 2, 3, 4])], { type: this.mimeType }),
    });
    this.onstop?.();
  });
}

describe('selectSupportedAudioMimeType', () => {
  const originalRecorder = globalThis.MediaRecorder;

  afterEach(() => {
    (globalThis as Record<string, unknown>).MediaRecorder = originalRecorder;
  });

  it('prefers webm/opus, falls back to ogg/opus, then browser default', () => {
    (globalThis as Record<string, unknown>).MediaRecorder = MockMediaRecorder;

    MockMediaRecorder.isTypeSupported = vi.fn((t: string): boolean => t === 'audio/webm;codecs=opus');
    expect(selectSupportedAudioMimeType()).toEqual({
      mimeType: 'audio/webm;codecs=opus',
      encoding: 'webm_opus',
    });

    MockMediaRecorder.isTypeSupported = vi.fn((t: string): boolean => t === 'audio/ogg;codecs=opus');
    expect(selectSupportedAudioMimeType()).toEqual({
      mimeType: 'audio/ogg;codecs=opus',
      encoding: 'ogg_opus',
    });

    MockMediaRecorder.isTypeSupported = vi.fn((): boolean => false);
    expect(selectSupportedAudioMimeType()).toEqual({
      mimeType: '',
      encoding: 'unknown',
    });
  });
});

describe('AudioCapture lifecycle, VAD gating, and teardown', () => {
  const originalMediaDevices = navigator.mediaDevices;
  const originalAudioContext = globalThis.AudioContext;
  const originalMediaRecorder = globalThis.MediaRecorder;

  let rmsLevel = 0;
  let mockTrack: MockAudioTrack;
  let mockGetUserMedia: ReturnType<typeof vi.fn>;
  let mockCtxClose: ReturnType<typeof vi.fn>;
  let mockSourceDisconnect: ReturnType<typeof vi.fn>;
  let mockAnalyserDisconnect: ReturnType<typeof vi.fn>;

  beforeEach(() => {
    vi.useFakeTimers();
    rmsLevel = 0;
    MockMediaRecorder.instances = [];
    mockTrack = new MockAudioTrack();
    mockGetUserMedia = vi.fn().mockResolvedValue(new MockMediaStream([mockTrack]));
    mockCtxClose = vi.fn().mockResolvedValue(undefined);
    mockSourceDisconnect = vi.fn();
    mockAnalyserDisconnect = vi.fn();

    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: { getUserMedia: mockGetUserMedia },
    });

    MockMediaRecorder.isTypeSupported = vi.fn((t: string): boolean => t === 'audio/webm;codecs=opus');
    (globalThis as Record<string, unknown>).MediaRecorder = MockMediaRecorder;

    (globalThis as Record<string, unknown>).AudioContext = class {
      state = 'running';
      sampleRate = 48000;
      createMediaStreamSource() {
        return { connect: vi.fn(), disconnect: mockSourceDisconnect };
      }
      createAnalyser() {
        return {
          fftSize: 512,
          disconnect: mockAnalyserDisconnect,
          getFloatTimeDomainData(out: Float32Array) {
            out.fill(rmsLevel);
          },
        };
      }
      close() {
        this.state = 'closed';
        return mockCtxClose();
      }
    };
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: originalMediaDevices,
    });
    (globalThis as Record<string, unknown>).AudioContext = originalAudioContext;
    (globalThis as Record<string, unknown>).MediaRecorder = originalMediaRecorder;
  });

  it('requests audio with echoCancellation, noiseSuppression, and autoGainControl', async () => {
    const statuses: AudioStatusEvent[] = [];
    const cap = new AudioCapture({ onStatus: (s) => statuses.push(s) });

    const ok = await cap.start();
    expect(ok).toBe(true);
    expect(mockGetUserMedia).toHaveBeenCalledWith({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
      video: false,
    });
    expect(statuses.map((s) => s.state)).toContain('ready');
    cap.stop();
  });

  it('handles permission denial gracefully without throwing', async () => {
    const err = new Error('Permission denied');
    err.name = 'NotAllowedError';
    mockGetUserMedia.mockRejectedValueOnce(err);

    const statuses: AudioStatusEvent[] = [];
    const cap = new AudioCapture({ onStatus: (s) => statuses.push(s) });
    expect(await cap.start()).toBe(false);
    expect(statuses).toEqual([{ state: 'permission_denied', detail: 'Permission denied' }]);
    expect(cap.isActive()).toBe(false);
  });

  it('records ONLY when speech energy crosses threshold and preserves capture-time timestamp', async () => {
    const chunks: RecordedAudioChunk[] = [];
    const cap = new AudioCapture({
      energyThreshold: 0.05,
      vadPollIntervalMs: 100,
      chunkDurationMs: 3000,
      onChunk: (c) => chunks.push(c),
    });

    await cap.start();

    // Silence: no recorder created
    rmsLevel = 0.005;
    vi.advanceTimersByTime(500);
    expect(MockMediaRecorder.instances).toHaveLength(0);

    // Speech crosses threshold at t_start
    const speechStartMs = Date.now();
    rmsLevel = 0.1;
    vi.advanceTimersByTime(100);
    expect(MockMediaRecorder.instances).toHaveLength(1);

    // Advance chunkDurationMs to stop & emit blob
    vi.advanceTimersByTime(3000);
    await vi.waitFor(() => {
      expect(chunks).toHaveLength(1);
    });
    expect(chunks[0]!.encoding).toBe('webm_opus');
    expect(chunks[0]!.sampleRateHz).toBe(48000);
    expect(chunks[0]!.chunkDurationMs).toBe(3000);
    expect(chunks[0]!.base64).toBe(btoa(String.fromCharCode(1, 2, 3, 4)));
    expect(chunks[0]!.capturedAtMs).toBeGreaterThanOrEqual(speechStartMs);
    expect(chunks[0]!.capturedAtMs).toBeLessThan(Date.now());

    // Confirm envelope fits OfflineBuffer cleanly preserving captured_at
    const env = buildEnvelope(
      'audio_chunk',
      '11111111-1111-1111-1111-111111111111',
      {
        audio: chunks[0]!.base64,
        sample_rate_hz: chunks[0]!.sampleRateHz,
        duration_ms: 20 as const,
        encoding: chunks[0]!.encoding,
        chunk_duration_ms: chunks[0]!.chunkDurationMs,
      },
      new Date(chunks[0]!.capturedAtMs),
    );
    const offline = new OfflineBuffer();
    expect(offline.push(env)).toBe(true);
    expect(offline.drainChronological()[0]!.envelope.captured_at).toBe(
      new Date(chunks[0]!.capturedAtMs).toISOString(),
    );

    cap.stop();
  });

  it('handles mid-exam track mute, unmute, and ended events cleanly and releases resources on stop', async () => {
    const statuses: AudioStatusEvent[] = [];
    const cap = new AudioCapture({
      energyThreshold: 0.01,
      vadPollIntervalMs: 100,
      chunkDurationMs: 4000,
      onStatus: (s) => statuses.push(s),
    });
    await cap.start();

    mockTrack.dispatch('mute');
    mockTrack.dispatch('unmute');
    expect(statuses.map((s) => s.state)).toContain('track_muted');
    expect(statuses.map((s) => s.state)).toContain('track_unmuted');

    // Start recording, then trigger track ended
    rmsLevel = 0.2;
    vi.advanceTimersByTime(100);
    expect(MockMediaRecorder.instances).toHaveLength(1);
    mockTrack.dispatch('ended');

    expect(statuses.map((s) => s.state)).toContain('track_ended');
    expect(cap.isActive()).toBe(false);
    expect(mockTrack.stop).toHaveBeenCalledTimes(1);
    expect(mockCtxClose).toHaveBeenCalledTimes(1);
    expect(mockSourceDisconnect).toHaveBeenCalledTimes(1);
    expect(mockAnalyserDisconnect).toHaveBeenCalledTimes(1);
    expect(MockMediaRecorder.instances[0]!.stop).toHaveBeenCalledTimes(1);
  });

  it('releases track immediately if stop() is called while awaiting getUserMedia', async () => {
    let resolvePerm!: (s: MockMediaStream) => void;
    mockGetUserMedia.mockReturnValueOnce(
      new Promise<MockMediaStream>((res) => {
        resolvePerm = res;
      }),
    );

    const cap = new AudioCapture();
    const startPromise = cap.start();
    cap.stop();
    resolvePerm(new MockMediaStream([mockTrack]));
    expect(await startPromise).toBe(false);
    expect(mockTrack.stop).toHaveBeenCalledTimes(1);
    expect(cap.isActive()).toBe(false);
  });

  it('rounds and clamps chunkDurationMs to [50, 60000] to satisfy server schema', async () => {
    const chunks: RecordedAudioChunk[] = [];
    const cap = new AudioCapture({
      energyThreshold: 0.01,
      vadPollIntervalMs: 100,
      chunkDurationMs: 99999.7,
      onChunk: (c) => chunks.push(c),
    });
    await cap.start();
    rmsLevel = 0.2;
    vi.advanceTimersByTime(100);
    vi.advanceTimersByTime(60000);
    await vi.waitFor(() => {
      expect(chunks).toHaveLength(1);
    });
    expect(chunks[0]!.chunkDurationMs).toBe(60000);
    cap.stop();
  });

  it('resumes suspended AudioContext and closes context on mid-init throw', async () => {
    const resumeSpy = vi.fn().mockResolvedValue(undefined);
    (globalThis as Record<string, unknown>).AudioContext = class {
      state = 'suspended';
      sampleRate = 48000;
      resume() {
        this.state = 'running';
        return resumeSpy();
      }
      createMediaStreamSource() {
        return { connect: vi.fn(), disconnect: mockSourceDisconnect };
      }
      createAnalyser() {
        return {
          fftSize: 512,
          disconnect: mockAnalyserDisconnect,
          getFloatTimeDomainData(out: Float32Array) {
            out.fill(rmsLevel);
          },
        };
      }
      close() {
        this.state = 'closed';
        return mockCtxClose();
      }
    };

    const cap = new AudioCapture();
    expect(await cap.start()).toBe(true);
    expect(resumeSpy).toHaveBeenCalledTimes(1);
    cap.stop();

    // Mid-init throw must still close AudioContext and disconnect source
    mockCtxClose.mockClear();
    mockSourceDisconnect.mockClear();
    (globalThis as Record<string, unknown>).AudioContext = class {
      state = 'running';
      sampleRate = 48000;
      createMediaStreamSource() {
        return { connect: vi.fn(), disconnect: mockSourceDisconnect };
      }
      createAnalyser() {
        throw new Error('analyser boom');
      }
      close() {
        this.state = 'closed';
        return mockCtxClose();
      }
    };
    const cap2 = new AudioCapture();
    expect(await cap2.start()).toBe(false);
    expect(mockCtxClose).toHaveBeenCalledTimes(1);
    expect(mockSourceDisconnect).toHaveBeenCalledTimes(1);
  });

  it('guards against start() -> stop() -> start() race and detaches listeners on stop', async () => {
    let resolveFirst!: (s: MockMediaStream) => void;
    const staleTrack = new MockAudioTrack();
    const freshTrack = new MockAudioTrack();
    mockGetUserMedia
      .mockReturnValueOnce(new Promise<MockMediaStream>((res) => { resolveFirst = res; }))
      .mockResolvedValueOnce(new MockMediaStream([freshTrack]));

    const statuses: AudioStatusEvent[] = [];
    const cap = new AudioCapture({ onStatus: (s) => statuses.push(s) });
    const first = cap.start();
    cap.stop();
    const second = cap.start();
    expect(await second).toBe(true);

    resolveFirst(new MockMediaStream([staleTrack]));
    expect(await first).toBe(false);
    expect(staleTrack.stop).toHaveBeenCalledTimes(1);
    expect(freshTrack.stop).not.toHaveBeenCalled();

    cap.stop();
    expect(freshTrack.stop).toHaveBeenCalledTimes(1);
    const countBefore = statuses.length;
    freshTrack.dispatch('mute');
    expect(statuses).toHaveLength(countBefore);
  });

  it('cleans up MediaRecorder on onerror and still releases track if onStatus throws on ended', async () => {
    const statuses: AudioStatusEvent[] = [];
    const cap = new AudioCapture({
      energyThreshold: 0.01,
      vadPollIntervalMs: 100,
      chunkDurationMs: 4000,
      onStatus: (s) => {
        statuses.push(s);
        if (s.state === 'track_ended') throw new Error('ws closed');
      },
    });
    await cap.start();
    rmsLevel = 0.2;
    vi.advanceTimersByTime(100);
    const rec = MockMediaRecorder.instances[0]!;
    rec.onerror?.();
    expect(rec.stop).toHaveBeenCalledTimes(1);
    expect(rec.onstop).toBeNull();
    expect(statuses.map((s) => s.state)).toContain('error');

    expect(() => mockTrack.dispatch('ended')).toThrow('ws closed');
    expect(mockTrack.stop).toHaveBeenCalledTimes(1);
    expect(cap.isActive()).toBe(false);
  });

  it('guards NaN chunkDurationMs, stays quiet on stale getUserMedia rejection, and stops if AudioContext remains suspended', async () => {
    const chunks: RecordedAudioChunk[] = [];
    const capNan = new AudioCapture({
      energyThreshold: 0.01,
      vadPollIntervalMs: 100,
      chunkDurationMs: Number.NaN,
      onChunk: (c) => chunks.push(c),
    });
    await capNan.start();
    rmsLevel = 0.2;
    vi.advanceTimersByTime(100);
    vi.advanceTimersByTime(4000);
    await vi.waitFor(() => {
      expect(chunks).toHaveLength(1);
    });
    expect(chunks[0]!.chunkDurationMs).toBe(4000);
    capNan.stop();

    // Stale getUserMedia rejection after stop() must not emit status
    let rejectStale!: (e: Error) => void;
    mockGetUserMedia.mockReturnValueOnce(
      new Promise<MockMediaStream>((_res, rej) => { rejectStale = rej; }),
    );
    const staleStatuses: AudioStatusEvent[] = [];
    const capStale = new AudioCapture({ onStatus: (s) => staleStatuses.push(s) });
    const p = capStale.start();
    capStale.stop();
    const denied = new Error('late deny');
    denied.name = 'NotAllowedError';
    rejectStale(denied);
    expect(await p).toBe(false);
    expect(staleStatuses).toEqual([]);

    // AudioContext that stays suspended after resume() reports unavailable and returns false
    mockCtxClose.mockClear();
    (globalThis as Record<string, unknown>).AudioContext = class {
      state = 'suspended';
      sampleRate = 48000;
      resume() {
        return Promise.resolve();
      }
      createMediaStreamSource() {
        return { connect: vi.fn(), disconnect: mockSourceDisconnect };
      }
      createAnalyser() {
        return {
          fftSize: 512,
          disconnect: mockAnalyserDisconnect,
          getFloatTimeDomainData(out: Float32Array) {
            out.fill(0);
          },
        };
      }
      close() {
        this.state = 'closed';
        return mockCtxClose();
      }
    };
    const suspStatuses: AudioStatusEvent[] = [];
    const capSusp = new AudioCapture({ onStatus: (s) => suspStatuses.push(s) });
    expect(await capSusp.start()).toBe(false);
    expect(suspStatuses.map((s) => s.state)).toEqual(['unavailable']);
    expect(mockCtxClose).toHaveBeenCalledTimes(1);
    expect(capSusp.isActive()).toBe(false);
  });
});
