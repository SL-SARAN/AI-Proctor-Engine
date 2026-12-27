/**
 * Client entry point.
 *
 * Wires the redirect-fragment reader, the WebSocket client, the
 * browser-event listeners, the rolling buffer, the kill-switch
 * handler, and the capture loop (client-side inference) together.
 *
 * Turn N+8: WS connection + browser events + rolling buffer + kill-switch UI.
 * Turn N+9: Client-side inference (FaceDetector, FaceLandmarker) + capture loop.
 */

import { consumeRedirectFragment, RedirectError } from './redirect.js';
import { WsClient, WSStatus } from './ws-client.js';
import { attachBrowserEventListeners } from './browser-events.js';
import { buildEnvelope, BrowserEventType, KillSwitchPayload } from './envelope.js';
import { RollingBuffer, RollingBufferEntry } from './rolling-buffer.js';
import { handleKillSwitch } from './kill-switch.js';
import { CaptureLoop } from './capture-loop.js';
import {
  sealAndUploadEvidence,
  uploadEvidenceSyncForPageHide,
} from './evidence-upload.js';
import { ClientEnvelope } from './envelope.js';

function showError(msg: string): void {
  const el = document.getElementById('error-display');
  if (el) {
    el.textContent = msg;
    el.style.display = 'block';
  }
  const mainContent = document.getElementById('main-content');
  if (mainContent) {
    mainContent.textContent = 'Proctoring session is not active.';
  }
}

function updateStatusUI(status: WSStatus): void {
  const dot = document.getElementById('status-dot');
  const text = document.getElementById('status-text');
  if (dot) {
    dot.className = `dot ${status}`;
  }
  if (text) {
    const labels: Record<WSStatus, string> = {
      connecting: 'Connecting…',
      connected: 'Connected',
      reconnecting: 'Reconnecting…',
      disconnected_terminal: 'Disconnected',
    };
    text.textContent = labels[status];
  }
}

export function boot(): () => void {
  // 1. Extract launch params from URL fragment
  let sessionToken: string;
  let sessionId: string;

  try {
    const params = consumeRedirectFragment(window);
    sessionToken = params.sessionToken;
    sessionId = params.sessionId;
  } catch (err) {
    if (err instanceof RedirectError) {
      showError(`Launch error: ${err.message}. Please relaunch from your LMS.`);
    } else {
      showError('Unexpected error during launch.');
    }
    return () => {};
  }

  // 2. Create rolling buffer (10 seconds window)
  const rollingBuffer = new RollingBuffer({ windowMs: 10_000 });

  // 3. Resolve the WebSocket URL relative to the current page
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const wsUrl = `${protocol}//${window.location.host}/ws`;

  // 7. Capture loop — created and started only once the WebSocket reaches
  //    'connected', which requires an explicit server `session_ready` message
  //    confirming token, role, consent, session status, and identity gates
  //    have all passed. WsClient.send() also drops messages until then, so
  //    camera access and telemetry cannot begin before consent is verified.
  let captureLoop: CaptureLoop | null = null;
  let captureLoopStarted = false;

  function startCaptureLoopOnce(): void {
    if (captureLoopStarted) return;
    captureLoopStarted = true;

    captureLoop = new CaptureLoop({
      sessionId,
      ws,
      rollingBuffer,
      config: {
        heavyFrameIntervalMs: 2500,    // Heavy frame every 2.5s
        maxLightFps: 15,                // Light inference at 15fps max
        lightFrameSendIntervalMs: 1000, // Send light telemetry every 1s
      },
    });

    captureLoop.start().catch((err) => {
      showError(`Camera/init error: ${err.message}. Reload the page or check camera permissions.`);
      console.error('Capture loop failed:', err);
    });
  }

  // 4. Create WebSocket client
  let activeFlagId: string | null = null;
  let activeKillReason = 'terminated';
  let evidenceUploadSucceeded = false;
  let pendingRollingEntries: RollingBufferEntry[] = [];
  let pendingOfflineEnvelopes: ClientEnvelope[] = [];

  const ws = new WsClient({
    url: wsUrl,
    sessionToken,
    onStatusChange: (status: WSStatus) => {
      updateStatusUI(status);

      // Start capture loop once the WebSocket connection is established.
      // This ensures no telemetry is silently dropped during the
      // connecting / reconnecting window.
      if (status === 'connected') {
        startCaptureLoopOnce();
      }
    },
    onKillSwitch: (payload: KillSwitchPayload) => {
      activeFlagId = payload.flag_id;
      activeKillReason = payload.reason;
      if (captureLoop) {
        captureLoop.stop();
      }
      const ksResult = handleKillSwitch(payload, {
        ws,
        sessionId,
        rollingBuffer,
      });
      const offlineEnvelopes = ws.drainOfflineBuffer();
      if (!evidenceUploadSucceeded) {
        // Retain drained entries until upload succeeds so a transient error
        // or immediate pagehide can still retry with keepalive: true.
        pendingRollingEntries = pendingRollingEntries.concat(
          ksResult.bufferedEntries,
        );
        pendingOfflineEnvelopes = pendingOfflineEnvelopes.concat(
          offlineEnvelopes,
        );
        void sealAndUploadEvidence({
          sessionId,
          sessionToken,
          flagId: ksResult.flagId,
          reason: ksResult.reason,
          rollingEntries: pendingRollingEntries,
          offlineEnvelopes: pendingOfflineEnvelopes,
          isPageHide: false,
        }).then((res) => {
          if (res.uploaded) {
            evidenceUploadSucceeded = true;
            pendingRollingEntries = [];
            pendingOfflineEnvelopes = [];
          }
        });
      }
    },
    onDisconnect: (reason: string) => {
      showError(`Disconnected: ${reason}`);
    },
  });

  // 5. Attach browser event listeners
  const detachBrowserEvents = attachBrowserEventListeners(
    (eventType: BrowserEventType, detail: Record<string, unknown>) => {
      const envelope = buildEnvelope('browser_event', sessionId, {
        event_type: eventType,
        detail,
      });
      ws.send(envelope);
    }
  );

  // 6. Connect — the capture loop starts via the onStatusChange callback
  //    once the connection reaches 'connected' state.
  ws.connect();

  // Clean up capture loop and flush any sealed evidence synchronously on pagehide
  const onPageHide = (): void => {
    if (captureLoop) {
      captureLoop.stop();
    }
    if (activeFlagId && !evidenceUploadSucceeded) {
      pendingRollingEntries = pendingRollingEntries.concat(
        rollingBuffer.drain(),
      );
      pendingOfflineEnvelopes = pendingOfflineEnvelopes.concat(
        ws.drainOfflineBuffer(),
      );
      // Dispatch synchronously with zero awaits so the browser honors keepalive.
      void uploadEvidenceSyncForPageHide({
        sessionId,
        sessionToken,
        flagId: activeFlagId,
        reason: activeKillReason,
        rollingEntries: pendingRollingEntries,
        offlineEnvelopes: pendingOfflineEnvelopes,
        isPageHide: true,
      }).then((res) => {
        if (res.uploaded) {
          evidenceUploadSucceeded = true;
          pendingRollingEntries = [];
          pendingOfflineEnvelopes = [];
        }
      });
    }
  };

  const onBeforeUnload = (): void => {
    if (captureLoop) {
      captureLoop.stop();
    }
  };

  window.addEventListener('pagehide', onPageHide);
  window.addEventListener('beforeunload', onBeforeUnload);

  return () => {
    detachBrowserEvents();
    window.removeEventListener('pagehide', onPageHide);
    window.removeEventListener('beforeunload', onBeforeUnload);
    if (captureLoop) {
      captureLoop.stop();
    }
    ws.disconnect();
  };
}

// Boot on DOMContentLoaded if document is still loading, otherwise
// run directly (the script is type="module" so it's deferred).
// Tests can set __PROCTOR_TEST_NO_AUTOBOOT__ to invoke boot() explicitly.
if (
  typeof document !== 'undefined' &&
  !(globalThis as Record<string, unknown>).__PROCTOR_TEST_NO_AUTOBOOT__
) {
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }
}
