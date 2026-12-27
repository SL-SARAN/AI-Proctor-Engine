/**
 * Bounded FIFO ring buffer for outbound WebSocket telemetry while offline.
 *
 * Used strictly AFTER the server has confirmed `session_ready` at least
 * once so pre-consent or rejected sessions never accumulate frames.
 * Enforces both an entry-count cap and a UTF-8 byte-size cap so a
 * prolonged outage cannot OOM the student's browser tab.
 */

import { ClientEnvelope } from './envelope.js';

export const DEFAULT_MAX_OFFLINE_ENTRIES = 60;
export const DEFAULT_MAX_OFFLINE_BYTES = 10 * 1024 * 1024; // 10 MiB

export interface OfflineBufferConfig {
  maxEntries?: number;
  maxBytes?: number;
}

export interface OfflineBufferEntry {
  envelope: ClientEnvelope;
  capturedAtMs: number;
  serialized: string;
  byteSize: number;
}

const textEncoder = new TextEncoder();

function measureUtf8Bytes(text: string): number {
  return textEncoder.encode(text).byteLength;
}

export class OfflineBuffer {
  private readonly maxEntries: number;
  private readonly maxBytes: number;
  private entries: OfflineBufferEntry[] = [];
  private totalBytes = 0;
  private droppedCount = 0;

  constructor(config: OfflineBufferConfig = {}) {
    const entries = config.maxEntries ?? DEFAULT_MAX_OFFLINE_ENTRIES;
    const bytes = config.maxBytes ?? DEFAULT_MAX_OFFLINE_BYTES;
    this.maxEntries = Number.isFinite(entries) && entries >= 1
      ? Math.floor(entries)
      : DEFAULT_MAX_OFFLINE_ENTRIES;
    this.maxBytes = Number.isFinite(bytes) && bytes >= 1
      ? Math.floor(bytes)
      : DEFAULT_MAX_OFFLINE_BYTES;
  }

  /**
   * Append an envelope while preserving its original capture-time `captured_at`.
   * Stamps `Date.now()` only if `captured_at` is missing or unparseable.
   * Evicts oldest entries FIFO when entry-count or byte-size caps are exceeded.
   * Returns `false` if a single entry exceeds `maxBytes` on its own.
   */
  public push(envelope: ClientEnvelope): boolean {
    const nowMs = Date.now();
    const parsedMs = envelope.captured_at ? Date.parse(envelope.captured_at) : NaN;
    const hasValidTimestamp = Number.isFinite(parsedMs);
    const capturedAtMs = hasValidTimestamp ? parsedMs : nowMs;
    const stampedEnvelope: ClientEnvelope = hasValidTimestamp
      ? envelope
      : {
          ...envelope,
          captured_at: new Date(capturedAtMs).toISOString(),
        };

    const serialized = JSON.stringify(stampedEnvelope);
    const byteSize = measureUtf8Bytes(serialized);

    if (byteSize > this.maxBytes) {
      this.droppedCount++;
      return false;
    }

    while (
      this.entries.length > 0 &&
      (this.entries.length >= this.maxEntries ||
        this.totalBytes + byteSize > this.maxBytes)
    ) {
      const evicted = this.entries.shift();
      if (evicted) {
        this.totalBytes -= evicted.byteSize;
        this.droppedCount++;
      }
    }

    this.entries.push({
      envelope: stampedEnvelope,
      capturedAtMs,
      serialized,
      byteSize,
    });
    this.totalBytes += byteSize;
    return true;
  }

  /**
   * Drain and clear all buffered entries sorted ascending by `capturedAtMs`
   * (preserving insertion order for equal timestamps).
   */
  public drainChronological(): OfflineBufferEntry[] {
    if (this.entries.length === 0) {
      return [];
    }
    const sorted = this.entries
      .slice()
      .sort((a, b) => a.capturedAtMs - b.capturedAtMs);
    this.entries = [];
    this.totalBytes = 0;
    return sorted;
  }

  public peekChronological(): OfflineBufferEntry[] {
    return this.entries
      .slice()
      .sort((a, b) => a.capturedAtMs - b.capturedAtMs);
  }

  public clear(): void {
    this.entries = [];
    this.totalBytes = 0;
  }

  public size(): number {
    return this.entries.length;
  }

  public byteSize(): number {
    return this.totalBytes;
  }

  public getDroppedCount(): number {
    return this.droppedCount;
  }
}
