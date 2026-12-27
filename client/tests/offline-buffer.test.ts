/**
 * Tests for Step D: bounded post-session_ready offline ring buffer,
 * chronological reconnect drain, capture-time timestamps, and
 * kill-switch / pagehide evidence upload with SHA-256 digests.
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';

vi.hoisted(() => {
  (globalThis as Record<string, unknown>).__PROCTOR_TEST_NO_AUTOBOOT__ = true;
});

import { OfflineBuffer } from '../src/offline-buffer.js';
import { WsClient, WSStatus } from '../src/ws-client.js';
import { buildEnvelope, ClientEnvelope, TelemetryBrowserEventEnvelope } from '../src/envelope.js';
import {
  MAX_KEEPALIVE_BYTES,
  sealAndUploadEvidence,
  uploadEvidenceSyncForPageHide,
} from '../src/evidence-upload.js';
import { boot } from '../src/main.js';
import { _resetHandledFlagIds } from '../src/kill-switch.js';

function readBlobText(blob: Blob): Promise<string> {
  if (typeof blob.text === 'function') {
    return blob.text();
  }
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result ?? ''));
    reader.onerror = () => reject(reader.error ?? new Error('FileReader failed'));
    reader.readAsText(blob);
  });
}

class MockWebSocket {
  static readonly CONNECTING = 0;
  static readonly OPEN = 1;
  static readonly CLOSING = 2;
  static readonly CLOSED = 3;

  readyState = MockWebSocket.CONNECTING;
  url: string;
  sentMessages: string[] = [];
  throwOnSend = false;
  onopen: ((ev: Event) => void) | null = null;
  onmessage: ((ev: MessageEvent) => void) | null = null;
  onclose: ((ev: CloseEvent) => void) | null = null;
  onerror: ((ev: Event) => void) | null = null;

  constructor(url: string, _protocol?: string | string[]) {
    this.url = url;
  }

  send(data: string) {
    if (this.throwOnSend) {
      throw new Error('simulated send failure');
    }
    this.sentMessages.push(data);
  }

  close() {
    this.readyState = MockWebSocket.CLOSED;
  }

  simulateOpen() {
    this.readyState = MockWebSocket.OPEN;
    this.onopen?.(new Event('open'));
  }

  simulateSessionReady(sessionId = 's-1') {
    this.onmessage?.({
      data: JSON.stringify({
        type: 'session_ready',
        payload: { session_id: sessionId, status: 'active' },
      }),
    } as MessageEvent);
  }

  simulateKillSwitch(flagId: string, reason = 'second_person') {
    this.onmessage?.({
      data: JSON.stringify({
        type: 'kill_switch',
        payload: { flag_id: flagId, reason },
      }),
    } as MessageEvent);
  }

  simulateClose(code: number, reason = '') {
    this.readyState = MockWebSocket.CLOSED;
    this.onclose?.({ code, reason } as CloseEvent);
  }
}

function makeBlur(
  sessionId: string,
  detail: Record<string, unknown> = {},
  capturedAt?: Date,
): TelemetryBrowserEventEnvelope {
  return buildEnvelope(
    'browser_event',
    sessionId,
    { event_type: 'blur' as const, detail },
    capturedAt,
  );
}

describe('OfflineBuffer', () => {
  it('enforces maxEntries FIFO eviction and tracks dropped count', () => {
    const buf = new OfflineBuffer({ maxEntries: 3, maxBytes: 1024 * 1024 });
    for (let i = 1; i <= 5; i++) {
      expect(buf.push(makeBlur('s-1', { i }, new Date(1000 * i)))).toBe(true);
    }

    expect(buf.size()).toBe(3);
    expect(buf.getDroppedCount()).toBe(2);
    const drained = buf.drainChronological();
    expect(
      drained.map(
        (e) => (e.envelope as TelemetryBrowserEventEnvelope).payload.detail.i,
      ),
    ).toEqual([3, 4, 5]);
    expect(buf.size()).toBe(0);
    expect(buf.byteSize()).toBe(0);
  });

  it('enforces maxBytes cap and drops single oversized entries cleanly', () => {
    const tiny = makeBlur('s-1', { s: 'x'.repeat(20) });
    const singleBytes = new TextEncoder().encode(JSON.stringify(tiny)).byteLength;

    const buf = new OfflineBuffer({ maxEntries: 60, maxBytes: singleBytes * 2 + 5 });
    expect(buf.push(tiny)).toBe(true);
    expect(buf.push(tiny)).toBe(true);
    expect(buf.push(tiny)).toBe(true);
    expect(buf.size()).toBe(2);
    expect(buf.getDroppedCount()).toBe(1);

    const oversized = makeBlur('s-1', { s: 'z'.repeat(singleBytes * 3) });
    expect(buf.push(oversized)).toBe(false);
    expect(buf.size()).toBe(2);
    expect(buf.getDroppedCount()).toBe(2);
  });

  it('preserves original captured_at and drains in ascending chronological order', () => {
    const buf = new OfflineBuffer({ maxEntries: 10, maxBytes: 1024 * 1024 });
    const t1 = '2026-12-27T12:00:01.000Z';
    const t2 = '2026-12-27T12:00:02.000Z';
    const t3 = '2026-12-27T12:00:03.000Z';

    buf.push(makeBlur('s-1', { n: 3 }, new Date(t3)));
    buf.push(makeBlur('s-1', { n: 1 }, new Date(t1)));
    buf.push(makeBlur('s-1', { n: 2 }, new Date(t2)));

    const drained = buf.drainChronological();
    expect(drained.map((e) => e.envelope.captured_at)).toEqual([t1, t2, t3]);
  });

  it('handles NaN config values safely with defaults', () => {
    const buf = new OfflineBuffer({ maxEntries: NaN, maxBytes: NaN });
    expect(buf.push(makeBlur('s-1'))).toBe(true);
    expect(buf.size()).toBe(1);
  });
});

describe('WsClient post-session_ready buffering & reconnect drain', () => {
  let originalWebSocket: unknown;
  let sockets: MockWebSocket[] = [];

  beforeEach(() => {
    sockets = [];
    originalWebSocket = (globalThis as Record<string, unknown>).WebSocket;
    (globalThis as Record<string, unknown>).WebSocket = class extends MockWebSocket {
      constructor(url: string, protocol?: string | string[]) {
        super(url, protocol);
        sockets.push(this);
      }
    };
    Object.assign(globalThis as object, {
      CONNECTING: 0,
      OPEN: 1,
      CLOSING: 2,
      CLOSED: 3,
    });
  });

  afterEach(() => {
    (globalThis as Record<string, unknown>).WebSocket = originalWebSocket;
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it('does NOT buffer pre-session_ready messages (drops them strictly)', () => {
    const client = new WsClient({
      url: 'ws://localhost/ws',
      sessionToken: 'tok',
    });
    client.connect();
    const ws1 = sockets[0]!;
    ws1.simulateOpen();

    client.send(makeBlur('s-1'));
    expect(client.getOfflineBufferStats().size).toBe(0);
    expect(ws1.sentMessages).toHaveLength(0);

    ws1.simulateClose(4009, 'Consent required');
    expect(client.getOfflineBufferStats().size).toBe(0);
    client.disconnect();
  });

  it('buffers offline post-session_ready messages and drains chronologically BEFORE onStatusChange(connected)', () => {
    vi.useFakeTimers();
    const eventOrder: string[] = [];
    const client = new WsClient({
      url: 'ws://localhost/ws',
      sessionToken: 'tok',
      reconnectBaseMs: 50,
      onStatusChange: (s: WSStatus) => {
        if (s === 'connected') {
          eventOrder.push(`status:connected:sent=${sockets[sockets.length - 1]!.sentMessages.length}`);
        }
      },
    });

    try {
      client.connect();
      const ws1 = sockets[0]!;
      ws1.simulateOpen();
      ws1.simulateSessionReady('s-1');
      expect(eventOrder).toEqual(['status:connected:sent=0']);

      // Simulate network drop (1006 non-terminal)
      ws1.simulateClose(1006, 'Wi-Fi drop');
      expect(client.getStatus()).toBe('reconnecting');

      const t1 = '2026-12-27T12:00:10.000Z';
      const t2 = '2026-12-27T12:00:11.000Z';
      const m2 = makeBlur('s-1', { seq: 2 }, new Date(t2));
      const m1 = makeBlur('s-1', { seq: 1 }, new Date(t1));

      // Push out of order while offline
      client.send(m2);
      client.send(m1);
      expect(client.getOfflineBufferStats().size).toBe(2);

      // Trigger reconnect
      vi.advanceTimersByTime(100);
      const ws2 = sockets[1]!;
      ws2.simulateOpen();
      // Still not drained before session_ready!
      expect(ws2.sentMessages).toHaveLength(0);

      ws2.simulateSessionReady('s-1');

      // Both buffered messages must be flushed in ascending captured_at order BEFORE status callback!
      expect(ws2.sentMessages).toHaveLength(2);
      const sent1 = JSON.parse(ws2.sentMessages[0]!) as ClientEnvelope;
      const sent2 = JSON.parse(ws2.sentMessages[1]!) as ClientEnvelope;
      expect(sent1.captured_at).toBe(t1);
      expect(sent2.captured_at).toBe(t2);
      expect(eventOrder[1]).toBe('status:connected:sent=2');
      expect(client.getOfflineBufferStats().size).toBe(0);
    } finally {
      client.disconnect();
    }
  });

  it('keeps status non-connected and re-queues remaining entries if send throws mid-drain', () => {
    vi.useFakeTimers();
    const statuses: WSStatus[] = [];
    const client = new WsClient({
      url: 'ws://localhost/ws',
      sessionToken: 'tok',
      reconnectBaseMs: 50,
      onStatusChange: (s: WSStatus) => statuses.push(s),
    });

    try {
      client.connect();
      const ws1 = sockets[0]!;
      ws1.simulateOpen();
      ws1.simulateSessionReady('s-1');
      ws1.simulateClose(1006, 'drop');

      client.send(makeBlur('s-1', { n: 1 }));
      client.send(makeBlur('s-1', { n: 2 }));

      vi.advanceTimersByTime(100);
      const ws2 = sockets[1]!;
      ws2.simulateOpen();
      ws2.throwOnSend = true;
      statuses.length = 0;

      ws2.simulateSessionReady('s-1');

      expect(statuses).not.toContain('connected');
      expect(client.getOfflineBufferStats().size).toBe(2);
    } finally {
      client.disconnect();
    }
  });

  it('delivers kill_switch_ack on an OPEN socket even if kill_switch arrives before session_ready', () => {
    let clientRef: WsClient | null = null;
    clientRef = new WsClient({
      url: 'ws://localhost/ws',
      sessionToken: 'tok',
      onKillSwitch: (payload) => {
        clientRef!.send(
          buildEnvelope('kill_switch_ack', 's-1', { flag_id: payload.flag_id }),
        );
      },
    });
    clientRef.connect();
    const ws = sockets[0]!;
    ws.simulateOpen();
    ws.simulateKillSwitch('33333333-3333-3333-3333-333333333333', 'second_person');

    expect(ws.sentMessages).toHaveLength(1);
    expect(JSON.parse(ws.sentMessages[0]!).type).toBe('kill_switch_ack');
    clientRef.disconnect();
  });
});

describe('sealAndUploadEvidence & main.ts kill-switch/pagehide upload', () => {
  beforeEach(() => {
    _resetHandledFlagIds();
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('uploads sealed multipart blob with SHA-256 digests and keepalive=true for small payloads', async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, status: 201 });
    const env = makeBlur(
      '11111111-1111-1111-1111-111111111111',
      {},
      new Date('2026-12-27T12:00:05.000Z'),
    );

    const res = await sealAndUploadEvidence({
      sessionId: '11111111-1111-1111-1111-111111111111',
      sessionToken: 'jwt-abc',
      flagId: '22222222-2222-2222-2222-222222222222',
      reason: 'second_person',
      rollingEntries: [
        {
          data: 'dGVzdC1qcGVn',
          timestamp: Date.parse('2026-12-27T12:00:01.000Z'),
          modality: 'heavy_frame',
        },
      ],
      offlineEnvelopes: [env],
      fetchImpl: fetchMock as unknown as typeof fetch,
    });

    expect(res.uploaded).toBe(true);
    expect(res.keepalive).toBe(true);
    expect(res.droppedForKeepalive).toBe(false);
    expect(fetchMock).toHaveBeenCalledTimes(1);

    const [url, init] = fetchMock.mock.calls[0]!;
    expect(url).toContain('/sessions/11111111-1111-1111-1111-111111111111/flags/22222222-2222-2222-2222-222222222222/evidence?');
    expect(url).toContain('artifact_type=event_export');
    expect(url).toContain('media_type=application%2Fjson');
    expect(url).toContain('capture_started_at=2026-12-27T12%3A00%3A01.000Z');
    expect(url).toContain('capture_ended_at=2026-12-27T12%3A00%3A05.000Z');
    expect(init.method).toBe('POST');
    expect(init.keepalive).toBe(true);
    expect(init.headers.Authorization).toBe('Bearer jwt-abc');
    expect(init.body).toBeInstanceOf(FormData);

    const blob = (init.body as FormData).get('blob') as Blob;
    expect(blob).toBeTruthy();
    const parsed = JSON.parse(await readBlobText(blob));
    expect(parsed.rolling_entries).toHaveLength(1);
    expect(parsed.rolling_entries[0].sha256).toMatch(/^[0-9a-f]{64}$/);
    expect(parsed.offline_envelopes).toHaveLength(1);
    expect(parsed.offline_envelopes[0].captured_at).toBe('2026-12-27T12:00:05.000Z');
  });

  it('uploadEvidenceSyncForPageHide dispatches fetch synchronously and records stripped metadata over keepalive cap', async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, status: 201 });
    const bigData = 'a'.repeat(MAX_KEEPALIVE_BYTES + 20_000);

    const promise = uploadEvidenceSyncForPageHide({
      sessionId: '11111111-1111-1111-1111-111111111111',
      sessionToken: 'jwt-abc',
      flagId: '33333333-3333-3333-3333-333333333333',
      reason: 'second_person',
      rollingEntries: [{ data: bigData, timestamp: Date.now(), modality: 'heavy_frame' }],
      offlineEnvelopes: [],
      fetchImpl: fetchMock as unknown as typeof fetch,
    });

    // fetch MUST be dispatched synchronously inside the pagehide turn (no microtask wait!)
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const res = await promise;
    expect(res.keepalive).toBe(true);
    expect(res.droppedForKeepalive).toBe(true);

    const [, init] = fetchMock.mock.calls[0]!;
    expect(init.keepalive).toBe(true);
    const blob = (init.body as FormData).get('blob') as Blob;
    const text = await readBlobText(blob);
    expect(new TextEncoder().encode(text).byteLength).toBeLessThanOrEqual(MAX_KEEPALIVE_BYTES);
    const parsed = JSON.parse(text);
    expect(parsed.truncated_for_keepalive).toBe(true);
    expect(parsed.rolling_entries[0].stripped).toBe(true);
    expect(parsed.rolling_entries[0].original_byte_size).toBe(bigData.length);
  });

  it('main.ts uploads on kill_switch and retries synchronously on pagehide if first upload failed', async () => {
    const originalWebSocket = (globalThis as Record<string, unknown>).WebSocket;
    const originalFetch = globalThis.fetch;
    const originalMediaDevices = navigator.mediaDevices;
    const originalBody = document.body.innerHTML;
    let lastWs: MockWebSocket | null = null;
    (globalThis as Record<string, unknown>).WebSocket = class extends MockWebSocket {
      constructor(url: string, protocol?: string | string[]) {
        super(url, protocol);
        lastWs = this;
      }
    };
    const fetchMock = vi
      .fn()
      .mockRejectedValueOnce(new Error('network blip'))
      .mockResolvedValueOnce({ ok: true, status: 201 });
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: { getUserMedia: vi.fn().mockRejectedValue(new Error('NoCam')) },
    });
    document.body.innerHTML = '<div id="main-content"></div><div id="error-display"></div><div id="status-dot"></div><div id="status-text"></div>';
    window.location.hash = '#session_token=test-jwt&session_id=11111111-1111-1111-1111-111111111111';
    vi.spyOn(console, 'error').mockImplementation(() => {});
    vi.spyOn(console, 'warn').mockImplementation(() => {});

    let cleanup = () => {};
    try {
      cleanup = boot();
      lastWs!.simulateOpen();
      lastWs!.simulateSessionReady('11111111-1111-1111-1111-111111111111');
      lastWs!.simulateKillSwitch('33333333-3333-3333-3333-333333333333', 'second_person');

      await vi.waitFor(() => {
        expect(fetchMock).toHaveBeenCalledTimes(1);
      });
      // First upload failed -> pagehide MUST retry with keepalive: true
      window.dispatchEvent(new Event('pagehide'));
      await vi.waitFor(() => {
        expect(fetchMock).toHaveBeenCalledTimes(2);
      });
      const [url, init] = fetchMock.mock.calls[1]!;
      expect(url).toContain('/flags/33333333-3333-3333-3333-333333333333/evidence?');
      expect(init.keepalive).toBe(true);
    } finally {
      cleanup();
      window.location.hash = '';
      document.body.innerHTML = originalBody;
      (globalThis as Record<string, unknown>).WebSocket = originalWebSocket;
      globalThis.fetch = originalFetch;
      Object.defineProperty(navigator, 'mediaDevices', {
        configurable: true,
        value: originalMediaDevices,
      });
    }
  });
});
