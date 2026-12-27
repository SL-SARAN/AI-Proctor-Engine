/**
 * Evidence sealing & upload helper for kill-switch and `pagehide` events.
 *
 * Uploads buffered rolling heavy frames and unsent offline envelopes to:
 *   POST /sessions/{session_id}/flags/{flag_id}/evidence
 * matching `SealEvidenceApiRequest` in
 * `src/proctoring_engine/orchestration/_schemas.py`.
 *
 * Dual-mode dispatch:
 * - Live `kill_switch` (`sealAndUploadEvidence`): computes per-entry SHA-256
 *   digests asynchronously via Web Crypto, then uploads the full unstripped
 *   bundle (`keepalive: true` when <= 60 KiB, `keepalive: false` otherwise).
 * - Unload `pagehide` (`uploadEvidenceSyncForPageHide`): dispatches
 *   `fetch(..., { keepalive: true })` **synchronously** with zero `await`s
 *   so the browser actually fires the request during teardown. Enforces the
 *   64 KiB keepalive cap by stripping raw frame `data` (while preserving
 *   timestamps, `original_byte_size`, `stripped`, and any precomputed
 *   `sha256` digest) and recording `dropped_*_count` if metadata itself must
 *   be trimmed.
 */

import { ClientEnvelope } from './envelope.js';
import { RollingBufferEntry } from './rolling-buffer.js';

/** Safe margin below the 64 KiB browser `fetch(..., { keepalive: true })` cap. */
export const MAX_KEEPALIVE_BYTES = 60_000;

export interface EvidenceUploadOptions {
  sessionId: string;
  sessionToken: string;
  flagId: string;
  reason: string;
  rollingEntries: RollingBufferEntry[];
  offlineEnvelopes: ClientEnvelope[];
  /** True when called from `pagehide` (dispatches synchronously with keepalive). */
  isPageHide?: boolean;
  /** Injectable fetch implementation for tests. */
  fetchImpl?: typeof fetch;
}

export interface EvidenceUploadResult {
  uploaded: boolean;
  status?: number;
  keepalive: boolean;
  droppedForKeepalive: boolean;
}

interface SealedRollingEntry {
  timestamp_ms: number;
  captured_at: string;
  modality: string;
  sha256: string | null;
  data: string;
  stripped?: boolean;
  original_byte_size?: number;
}

const textEncoder = new TextEncoder();

export async function computeSha256Hex(
  input: Uint8Array | string,
): Promise<string | null> {
  const subtle = globalThis.crypto?.subtle;
  if (!subtle || typeof subtle.digest !== 'function') {
    return null;
  }
  try {
    const bytes = typeof input === 'string' ? textEncoder.encode(input) : input;
    const copy = new Uint8Array(bytes.byteLength);
    copy.set(bytes);
    const digest = await subtle.digest('SHA-256', copy.buffer);
    const view = new Uint8Array(digest);
    let hex = '';
    for (let i = 0; i < view.length; i++) {
      hex += view[i]!.toString(16).padStart(2, '0');
    }
    return hex;
  } catch {
    return null;
  }
}

function safeIso(timestampMs: number, fallbackIso: string): string {
  if (!Number.isFinite(timestampMs)) return fallbackIso;
  try {
    return new Date(timestampMs).toISOString();
  } catch {
    return fallbackIso;
  }
}

function buildQuery(
  captureStartedAtIso: string,
  captureEndedAtIso: string,
): string {
  const params = new URLSearchParams({
    artifact_type: 'event_export',
    media_type: 'application/json',
    capture_started_at: captureStartedAtIso,
    capture_ended_at: captureEndedAtIso,
  });
  return params.toString();
}

function getBoundsIso(
  rollingEntries: SealedRollingEntry[],
  offlineEnvelopes: ClientEnvelope[],
  sealedAtIso: string,
): { startedAt: string; endedAt: string } {
  const timestamps: number[] = [];
  for (const r of rollingEntries) {
    if (Number.isFinite(r.timestamp_ms)) timestamps.push(r.timestamp_ms);
  }
  for (const env of offlineEnvelopes) {
    const parsed = Date.parse(env.captured_at);
    if (Number.isFinite(parsed)) timestamps.push(parsed);
  }
  if (timestamps.length === 0) {
    return { startedAt: sealedAtIso, endedAt: sealedAtIso };
  }
  const minMs = Math.min(...timestamps);
  const maxMs = Math.max(...timestamps);
  return {
    startedAt: safeIso(minMs, sealedAtIso),
    endedAt: safeIso(maxMs, sealedAtIso),
  };
}

function sortOfflineChronological(envelopes: ClientEnvelope[]): ClientEnvelope[] {
  return envelopes.slice().sort((a, b) => {
    const ta = Date.parse(a.captured_at);
    const tb = Date.parse(b.captured_at);
    return (Number.isFinite(ta) ? ta : 0) - (Number.isFinite(tb) ? tb : 0);
  });
}

function dispatchUpload(
  options: EvidenceUploadOptions,
  sealedRolling: SealedRollingEntry[],
  sortedOffline: ClientEnvelope[],
  sealedAtIso: string,
  forceKeepalive: boolean,
): { promise: Promise<EvidenceUploadResult>; keepalive: boolean; droppedForKeepalive: boolean } {
  const fetchFn = options.fetchImpl ?? globalThis.fetch;
  if (typeof fetchFn !== 'function') {
    return {
      promise: Promise.resolve({
        uploaded: false,
        keepalive: false,
        droppedForKeepalive: false,
      }),
      keepalive: false,
      droppedForKeepalive: false,
    };
  }

  let payloadObj = {
    session_id: options.sessionId,
    flag_id: options.flagId,
    reason: options.reason,
    sealed_at: sealedAtIso,
    rolling_entries: sealedRolling,
    offline_envelopes: sortedOffline,
    truncated_for_keepalive: false,
    dropped_rolling_count: 0,
    dropped_offline_count: 0,
  };
  let payloadJson = JSON.stringify(payloadObj);
  let payloadBytes = textEncoder.encode(payloadJson);
  let droppedForKeepalive = false;

  if (forceKeepalive && payloadBytes.byteLength > MAX_KEEPALIVE_BYTES) {
    droppedForKeepalive = true;
    const strippedRolling: SealedRollingEntry[] = sealedRolling.map((e) => ({
      timestamp_ms: e.timestamp_ms,
      captured_at: e.captured_at,
      modality: e.modality,
      sha256: e.sha256,
      data: '',
      stripped: true,
      original_byte_size: textEncoder.encode(e.data).byteLength,
    }));
    payloadObj = {
      ...payloadObj,
      rolling_entries: strippedRolling,
      truncated_for_keepalive: true,
    };
    payloadJson = JSON.stringify(payloadObj);
    payloadBytes = textEncoder.encode(payloadJson);

    // Keep newest entries when trimming metadata to fit under 60 KiB.
    while (
      payloadObj.offline_envelopes.length > 0 &&
      payloadBytes.byteLength > MAX_KEEPALIVE_BYTES
    ) {
      payloadObj.offline_envelopes = payloadObj.offline_envelopes.slice(1);
      payloadObj.dropped_offline_count++;
      payloadJson = JSON.stringify(payloadObj);
      payloadBytes = textEncoder.encode(payloadJson);
    }
    while (
      payloadObj.rolling_entries.length > 0 &&
      payloadBytes.byteLength > MAX_KEEPALIVE_BYTES
    ) {
      payloadObj.rolling_entries = payloadObj.rolling_entries.slice(1);
      payloadObj.dropped_rolling_count++;
      payloadJson = JSON.stringify(payloadObj);
      payloadBytes = textEncoder.encode(payloadJson);
    }
  }

  const keepalive = Boolean(
    forceKeepalive || payloadBytes.byteLength <= MAX_KEEPALIVE_BYTES,
  );
  // Compute bounds from the actual serialized payload entries.
  const { startedAt, endedAt } = getBoundsIso(
    payloadObj.rolling_entries,
    payloadObj.offline_envelopes,
    sealedAtIso,
  );

  const formData = new FormData();
  const blob = new Blob([payloadJson], { type: 'application/json' });
  formData.append('blob', blob, `evidence-${options.flagId}.json`);

  const url =
    `/sessions/${encodeURIComponent(options.sessionId)}` +
    `/flags/${encodeURIComponent(options.flagId)}/evidence?` +
    buildQuery(startedAt, endedAt);

  let promise: Promise<EvidenceUploadResult>;
  try {
    promise = Promise.resolve(
      fetchFn(url, {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${options.sessionToken}`,
        },
        body: formData,
        keepalive,
      }),
    )
      .then((response) => ({
        uploaded: Boolean(response?.ok),
        status: response?.status,
        keepalive,
        droppedForKeepalive,
      }))
      .catch((err) => {
        console.warn('Evidence upload failed:', err);
        return {
          uploaded: false,
          keepalive,
          droppedForKeepalive,
        };
      });
  } catch (err) {
    console.warn('Evidence upload failed synchronously:', err);
    promise = Promise.resolve({
      uploaded: false,
      keepalive,
      droppedForKeepalive,
    });
  }

  return { promise, keepalive, droppedForKeepalive };
}

/**
 * Synchronously dispatch `fetch(..., { keepalive: true })` for `pagehide`
 * without awaiting Web Crypto microtasks (browsers abort async work during
 * page teardown). Never throws.
 */
export function uploadEvidenceSyncForPageHide(
  options: EvidenceUploadOptions,
): Promise<EvidenceUploadResult> {
  try {
    const sealedAtIso = new Date().toISOString();
    const sealedRolling: SealedRollingEntry[] = options.rollingEntries.map((entry) => ({
      timestamp_ms: entry.timestamp,
      captured_at: safeIso(entry.timestamp, sealedAtIso),
      modality: entry.modality ?? 'heavy_frame',
      sha256: null,
      data: entry.data,
    }));
    const sortedOffline = sortOfflineChronological(options.offlineEnvelopes);
    return dispatchUpload(options, sealedRolling, sortedOffline, sealedAtIso, true).promise;
  } catch (err) {
    console.warn('Synchronous pagehide evidence upload failed:', err);
    return Promise.resolve({
      uploaded: false,
      keepalive: true,
      droppedForKeepalive: false,
    });
  }
}

/**
 * Seal rolling heavy frames and unsent offline envelopes (with per-entry
 * SHA-256 digests on live uploads) and POST them to the backend
 * evidence-sealing route. Never throws.
 */
export async function sealAndUploadEvidence(
  options: EvidenceUploadOptions,
): Promise<EvidenceUploadResult> {
  if (options.isPageHide) {
    return uploadEvidenceSyncForPageHide(options);
  }
  try {
    const sealedAtIso = new Date().toISOString();
    const sealedRolling: SealedRollingEntry[] = await Promise.all(
      options.rollingEntries.map(async (entry) => ({
        timestamp_ms: entry.timestamp,
        captured_at: safeIso(entry.timestamp, sealedAtIso),
        modality: entry.modality ?? 'heavy_frame',
        sha256: await computeSha256Hex(entry.data),
        data: entry.data,
      })),
    );
    const sortedOffline = sortOfflineChronological(options.offlineEnvelopes);
    return await dispatchUpload(
      options,
      sealedRolling,
      sortedOffline,
      sealedAtIso,
      false,
    ).promise;
  } catch (err) {
    console.warn('Evidence sealing failed:', err);
    return {
      uploaded: false,
      keepalive: false,
      droppedForKeepalive: false,
    };
  }
}
