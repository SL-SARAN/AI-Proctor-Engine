import {
  ClientEnvelope,
  parseServerMessage,
  KillSwitchPayload,
} from './envelope.js';
import {
  OfflineBuffer,
  DEFAULT_MAX_OFFLINE_BYTES,
  DEFAULT_MAX_OFFLINE_ENTRIES,
} from './offline-buffer.js';

export type WSStatus = 'connecting' | 'connected' | 'reconnecting' | 'disconnected_terminal';

export interface WsClientOptions {
  url: string;
  sessionToken: string;
  onStatusChange?: (status: WSStatus) => void;
  onKillSwitch?: (payload: KillSwitchPayload) => void;
  onDisconnect?: (reason: string) => void;
  // Make these overridable for tests so we don't wait seconds
  reconnectBaseMs?: number;
  reconnectMaxMs?: number;
  pingIntervalMs?: number;
  // Timeout from WebSocket open until server sends 'session_ready'.
  // Default (15s) is flagged for calibration against real-world network
  // latency and cold Durable Object startup times.
  sessionReadyTimeoutMs?: number;
  // Bounded FIFO offline buffer caps (engaged strictly after session_ready).
  maxOfflineEntries?: number;
  maxOfflineBytes?: number;
}

/**
 * Manages the authenticated WebSocket connection.
 * Sends the session token as a Sec-WebSocket-Protocol subprotocol value
 * rather than a query parameter, per the RFC 6455 auth pattern used by
 * the orchestrator.
 */
export class WsClient {
  private ws: WebSocket | null = null;
  private readonly options: Required<WsClientOptions>;
  private status: WSStatus = 'disconnected_terminal';
  private reconnectAttempt = 0;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private pingTimer: ReturnType<typeof setInterval> | null = null;
  private sessionReadyTimer: ReturnType<typeof setTimeout> | null = null;

  // Track if we purposefully disconnected or if it's considered terminal
  private isTerminal = false;
  // Buffering is strictly gated behind at least one server `session_ready`
  // so pre-consent / rejected sessions never accumulate frames.
  private hasBeenReady = false;
  private readonly offlineBuffer: OfflineBuffer;

  constructor(options: WsClientOptions) {
    this.options = {
      url: options.url,
      sessionToken: options.sessionToken,
      onStatusChange: options.onStatusChange ?? (() => {}),
      onKillSwitch: options.onKillSwitch ?? (() => {}),
      onDisconnect: options.onDisconnect ?? (() => {}),
      reconnectBaseMs: options.reconnectBaseMs ?? 1000,
      reconnectMaxMs: options.reconnectMaxMs ?? 30000,
      pingIntervalMs: options.pingIntervalMs ?? 15000,
      // Flagged for calibration: generous enough for a slow network plus
      // cold Durable Object start + origin handshake DB/identity checks.
      sessionReadyTimeoutMs: options.sessionReadyTimeoutMs ?? 15000,
      maxOfflineEntries: options.maxOfflineEntries ?? DEFAULT_MAX_OFFLINE_ENTRIES,
      maxOfflineBytes: options.maxOfflineBytes ?? DEFAULT_MAX_OFFLINE_BYTES,
    };
    this.offlineBuffer = new OfflineBuffer({
      maxEntries: this.options.maxOfflineEntries,
      maxBytes: this.options.maxOfflineBytes,
    });
  }

  public connect() {
    if (this.isTerminal) return;

    this.clearSessionReadyTimer();
    this.stopHeartbeat();
    this.clearReconnect();

    if (this.ws) {
      const prevWs = this.ws;
      this.ws = null;
      prevWs.onopen = null;
      prevWs.onmessage = null;
      prevWs.onclose = null;
      prevWs.onerror = null;
      try {
        prevWs.close(1000, 'Reconnecting');
      } catch {
        // Ignore errors from closing an already-closed socket
      }
    }

    this.setStatus('connecting');

    // Token goes into the subprotocol header. The server explicitly rejects
    // ?session_token=... on the query string.
    // Offer the bare 'proctoring-v1' marker alongside the token-bearing
    // subprotocol so the server can select only the bare marker in its
    // 101 response without echoing the JWT back.
    const subprotocols = ['proctoring-v1', `proctoring-v1.${this.options.sessionToken}`];

    try {
      this.ws = new WebSocket(this.options.url, subprotocols);
    } catch (err) {
      this.handleTerminalDisconnect(`WebSocket creation failed: ${(err as Error).message}`);
      return;
    }

    this.ws.onopen = this.handleOpen.bind(this);
    this.ws.onmessage = this.handleMessage.bind(this);
    this.ws.onclose = this.handleClose.bind(this);
    this.ws.onerror = this.handleError.bind(this);
  }

  public disconnect() {
    this.isTerminal = true;
    this.clearSessionReadyTimer();
    this.stopHeartbeat();
    this.clearReconnect();
    if (this.ws) {
      this.ws.onopen = null;
      this.ws.onmessage = null;
      this.ws.onclose = null;
      this.ws.onerror = null;
      // 1000 = Normal closure
      this.ws.close(1000, 'Client intentionally disconnecting');
      this.ws = null;
    }
    this.setStatus('disconnected_terminal');
  }

  /**
   * Send a message immediately when connected, or buffer it in the bounded
   * FIFO offline ring buffer strictly AFTER `session_ready` has been received
   * at least once. Pre-consent / unauthenticated / terminal messages are
   * dropped synchronously.
   */
  public send(msg: ClientEnvelope) {
    // Always allow kill_switch_ack on an OPEN socket, even if kill_switch
    // arrived before session_ready during a reconnect.
    if (
      msg.type === 'kill_switch_ack' &&
      this.ws?.readyState === WebSocket.OPEN
    ) {
      this.ws.send(JSON.stringify(msg));
      return;
    }
    if (this.ws?.readyState === WebSocket.OPEN && this.status === 'connected') {
      this.ws.send(JSON.stringify(msg));
      return;
    }
    if (this.hasBeenReady && !this.isTerminal) {
      this.offlineBuffer.push(msg);
    }
  }

  /**
   * Drain any offline-buffered envelopes in chronological (`captured_at`)
   * ascending order (e.g., to seal into the evidence bundle on kill-switch
   * or `pagehide`).
   */
  public drainOfflineBuffer(): ClientEnvelope[] {
    return this.offlineBuffer.drainChronological().map((entry) => entry.envelope);
  }

  public getOfflineBufferStats(): { size: number; bytes: number; dropped: number } {
    return {
      size: this.offlineBuffer.size(),
      bytes: this.offlineBuffer.byteSize(),
      dropped: this.offlineBuffer.getDroppedCount(),
    };
  }

  private handleOpen() {
    if (this.isTerminal) return;
    // Do NOT mark 'connected' yet: the server completes the 101 handshake
    // before checking auth, consent, and session status so that rejections
    // can travel as 4xxx RFC 6455 close frames. We wait for 'session_ready'
    // before transitioning to 'connected' and triggering camera capture.
    // Guard against a hung server that accepts 101 and never sends either
    // session_ready or a close frame.
    this.clearSessionReadyTimer();
    this.sessionReadyTimer = setTimeout(() => {
      this.sessionReadyTimer = null;
      const ws = this.ws;
      this.ws = null;
      this.handleTerminalDisconnect(
        `Session unavailable: timed out waiting for session_ready after ${this.options.sessionReadyTimeoutMs}ms`,
      );
      if (ws) {
        ws.close(4000, 'Timed out waiting for session_ready');
      }
    }, this.options.sessionReadyTimeoutMs);
  }

  private handleMessage(event: MessageEvent) {
    if (this.isTerminal) return;

    const rawData = event.data;
    if (typeof rawData !== 'string') return;

    try {
      const parsed = JSON.parse(rawData) as { type?: unknown };
      if (parsed && typeof parsed === 'object' && parsed.type === 'ping') {
        // Server ping, we must reply pong so the server heartbeat doesn't timeout
        if (this.ws?.readyState === WebSocket.OPEN) {
          this.ws.send(JSON.stringify({ type: 'pong' }));
        }
        return;
      }
    } catch {
      return; // Ignore malformed JSON messages
    }

    const msg = parseServerMessage(rawData);
    if (!msg) return; // Ignore unknown or malformed messages

    if (msg.type === 'session_ready') {
      this.clearSessionReadyTimer();
      this.reconnectAttempt = 0;
      this.hasBeenReady = true;
      // Drain buffered frames/events in chronological order BEFORE notifying
      // listeners or resuming live streaming. If sending fails mid-drain,
      // stay out of 'connected' so live sends cannot overtake older entries.
      const flushedAll = this.flushOfflineBufferOnConnect();
      if (!flushedAll) {
        return;
      }
      this.setStatus('connected');
      this.startHeartbeat();
      return;
    }

    if (msg.type === 'kill_switch') {
      // We got the kill switch. This is structurally terminal.
      this.isTerminal = true; // Stop trying to reconnect if the connection subsequently drops
      this.clearSessionReadyTimer();
      this.stopHeartbeat();
      this.clearReconnect();
      this.options.onKillSwitch(msg.payload);
    }
  }

  private handleClose(event: CloseEvent) {
    this.clearSessionReadyTimer();
    this.stopHeartbeat();
    this.ws = null;

    if (this.isTerminal) {
      this.setStatus('disconnected_terminal');
      return;
    }

    // Server-defined 4000-level codes are terminal
    if (event.code >= 4000 && event.code < 5000) {
      this.handleTerminalDisconnect(`Authentication or session error (${event.code}): ${event.reason}`);
      return;
    }

    // Otherwise, we lost connection unexpectedly. Try to reconnect.
    this.scheduleReconnect();
  }

  private handleError(event: Event) {
    // We just log it; the onclose event will fire immediately after for
    // any underlying transport error.
    console.warn('WebSocket error:', event);
  }

  private flushOfflineBufferOnConnect(): boolean {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      return false;
    }
    const entries = this.offlineBuffer.drainChronological();
    for (let i = 0; i < entries.length; i++) {
      const entry = entries[i]!;
      if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
        // Re-queue remaining entries if socket closed mid-drain.
        for (let j = i; j < entries.length; j++) {
          this.offlineBuffer.push(entries[j]!.envelope);
        }
        return false;
      }
      try {
        this.ws.send(entry.serialized);
      } catch {
        for (let j = i; j < entries.length; j++) {
          this.offlineBuffer.push(entries[j]!.envelope);
        }
        return false;
      }
    }
    return true;
  }

  private handleTerminalDisconnect(reason: string) {
    this.isTerminal = true;
    if (!this.hasBeenReady) {
      this.offlineBuffer.clear();
    }
    this.clearSessionReadyTimer();
    this.stopHeartbeat();
    this.clearReconnect();
    this.setStatus('disconnected_terminal');
    this.options.onDisconnect(reason);
  }

  private scheduleReconnect() {
    if (this.isTerminal) return;
    this.setStatus('reconnecting');

    const base = this.options.reconnectBaseMs;
    const max = this.options.reconnectMaxMs;

    // Exponential backoff with jitter
    const delay = Math.min(max, base * Math.pow(2, this.reconnectAttempt));
    const jitter = delay * 0.2 * (Math.random() - 0.5); // +/- 10%
    const finalDelay = Math.max(0, delay + jitter);

    this.reconnectAttempt++;

    this.reconnectTimer = setTimeout(() => {
      this.connect();
    }, finalDelay);
  }

  private clearSessionReadyTimer() {
    if (this.sessionReadyTimer !== null) {
      clearTimeout(this.sessionReadyTimer);
      this.sessionReadyTimer = null;
    }
  }

  private clearReconnect() {
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
  }

  private startHeartbeat() {
    this.stopHeartbeat();
    this.pingTimer = setInterval(() => {
      if (this.ws?.readyState === WebSocket.OPEN) {
        this.ws.send(JSON.stringify({ type: 'ping' }));
      }
    }, this.options.pingIntervalMs);
  }

  private stopHeartbeat() {
    if (this.pingTimer !== null) {
      clearInterval(this.pingTimer);
      this.pingTimer = null;
    }
  }

  private setStatus(newStatus: WSStatus) {
    if (this.status !== newStatus) {
      this.status = newStatus;
      this.options.onStatusChange(newStatus);
    }
  }

  public getStatus(): WSStatus {
    return this.status;
  }
}
