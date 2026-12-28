/**
 * Type definitions matching the server-side Pydantic envelope definitions
 * in `src/proctoring_engine/websocket/client.py` and `server.py`.
 *
 * Every message over the WebSocket follows this exact envelope shape.
 */

// ============================================================================
// Client -> Server Messages
// ============================================================================

export type ClientMessageType =
  | 'telemetry_light'
  | 'telemetry_heavy_frame'
  | 'audio_chunk'
  | 'browser_event'
  | 'kill_switch_ack';

export interface Envelope<TType extends ClientMessageType, TPayload> {
  type: TType;
  session_id: string;
  captured_at: string; // ISO-8601
  payload: TPayload;
}

// ----------------------------------------------------------------------------
// Telemetry: Light (Face / Head pose points)
// ----------------------------------------------------------------------------

export interface TelemetryLightPayload {
  modality: 'face_presence';
  face_count: number;
  confidence: number;
  bbox?: [number, number, number, number]; // [x, y, w, h] normalized 0-1
}

export type TelemetryLightEnvelope = Envelope<'telemetry_light', TelemetryLightPayload>;

// ----------------------------------------------------------------------------
// Telemetry: Heavy Frame (JPEG upload)
// ----------------------------------------------------------------------------

export interface TelemetryHeavyFramePayload {
  frame: string; // Base64 jpeg
  resolution: [number, number]; // [w, h]
  encoding: 'jpeg';
}

export type TelemetryHeavyFrameEnvelope = Envelope<'telemetry_heavy_frame', TelemetryHeavyFramePayload>;

// ----------------------------------------------------------------------------
// Telemetry: Audio Chunk
// ----------------------------------------------------------------------------

export type AudioEncoding = 'pcm16_le' | 'pcm16_be' | 'webm_opus' | 'ogg_opus' | 'unknown';

export interface TelemetryAudioChunkPayload {
  audio: string; // Base64 PCM-16 or Opus/WebM container
  sample_rate_hz: 8000 | 16000 | 32000 | 48000;
  duration_ms: 10 | 20 | 30;
  encoding?: AudioEncoding;
  chunk_duration_ms?: number;
}

export type TelemetryAudioChunkEnvelope = Envelope<'audio_chunk', TelemetryAudioChunkPayload>;

// ----------------------------------------------------------------------------
// Telemetry: Browser Events
// ----------------------------------------------------------------------------

export const VALID_BROWSER_EVENTS = [
  'visibilitychange',
  'blur',
  'focus',
  'fullscreenchange',
  'copy',
  'paste',
  'contextmenu',
  'audio_status'
] as const;

export type BrowserEventType = typeof VALID_BROWSER_EVENTS[number];

export interface TelemetryBrowserEventPayload {
  event_type: BrowserEventType;
  detail: Record<string, unknown>;
}

export type TelemetryBrowserEventEnvelope = Envelope<'browser_event', TelemetryBrowserEventPayload>;

// ----------------------------------------------------------------------------
// Kill Switch Acknowledge
// ----------------------------------------------------------------------------

export interface KillSwitchAcknowledgePayload {
  flag_id: string;
  answered_questions?: number;
}

export type KillSwitchAcknowledgeEnvelope = Envelope<'kill_switch_ack', KillSwitchAcknowledgePayload>;


// Union of all possible outbound envelopes
export type ClientEnvelope =
  | TelemetryLightEnvelope
  | TelemetryHeavyFrameEnvelope
  | TelemetryAudioChunkEnvelope
  | TelemetryBrowserEventEnvelope
  | KillSwitchAcknowledgeEnvelope;


/**
 * Builder for outbound envelopes that figures out `captured_at` for us.
 */
export function buildEnvelope<TType extends ClientMessageType, TPayload>(
  type: TType,
  session_id: string,
  payload: TPayload,
  captured_at?: Date | null
): Envelope<TType, TPayload> {
  return {
    type,
    session_id,
    payload,
    captured_at: (captured_at ?? new Date()).toISOString()
  };
}


// ============================================================================
// Server -> Client Messages
// ============================================================================

export type ServerMessageType = 'session_ready' | 'ack' | 'kill_switch' | 'policy_update';

export interface ServerEnvelope<TType extends ServerMessageType, TPayload> {
  type: TType;
  payload: TPayload;
}

export interface SessionReadyPayload {
  session_id: string;
  status: string;
}

export interface SessionAcknowledgePayload {
  /** Monotonically increasing sequence number for this session (matches server's `seq`). */
  seq: number;
  /** Server-side wall-clock timestamp when the frame was processed (ISO-8601). */
  received_at: string;
}

export interface KillSwitchPayload {
  reason:
    | 'second_person'
    | 'gaze_away_frequency'
    | 'accumulated_score'
    | 'liveness_check_failed'
    | 'identity_mismatch'
    | 'retry'
    | string;
  flag_id: string;
}

export interface PolicyUpdatePayload {
  updates: Record<string, unknown>;
}

export type SessionReadyServerEnvelope = ServerEnvelope<'session_ready', SessionReadyPayload>;
export type SessionAcknowledgeServerEnvelope = ServerEnvelope<'ack', SessionAcknowledgePayload>;
export type KillSwitchServerEnvelope = ServerEnvelope<'kill_switch', KillSwitchPayload>;
export type PolicyUpdateServerEnvelope = ServerEnvelope<'policy_update', PolicyUpdatePayload>;

export type ServerMessage =
  | SessionReadyServerEnvelope
  | SessionAcknowledgeServerEnvelope
  | KillSwitchServerEnvelope
  | PolicyUpdateServerEnvelope;

/**
 * Validate an inbound JSON string meets the basic server envelope shape.
 */
export function parseServerMessage(rawText: string): ServerMessage | null {
  try {
    const raw = JSON.parse(rawText);
    if (!raw || typeof raw !== 'object') return null;

    // Both type and payload are required
    if (!('type' in raw) || !('payload' in raw)) return null;

    // Check type enum
    if (!['session_ready', 'ack', 'kill_switch', 'policy_update'].includes(raw.type)) {
      return null;
    }

    // We do not exhaustively validate the payload shape here in TS since the
    // server is trusted and generating from strict Pydantic types, but we
    // downcast safely.
    return raw as ServerMessage;
  } catch {
    return null;
  }
}
