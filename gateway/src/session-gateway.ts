import type { Env } from "./types.js";

const textEncoder = new TextEncoder();

/**
 * Return a WebSocket close code permitted in outbound `.close()` frames.
 * Explicitly excludes reserved pseudo-codes (1005, 1006, 1015).
 */
export function sanitizeCloseCode(code?: number): number {
  if (code === 1000 || (typeof code === "number" && code >= 3000 && code <= 4999)) {
    return code;
  }
  return 1000;
}

/**
 * Truncate a WebSocket close reason to at most 123 UTF-8 bytes (RFC 6455 §5.5)
 * without splitting multi-byte UTF-8 characters.
 */
export function sanitizeCloseReason(reason?: string): string {
  if (!reason) return "";
  if (textEncoder.encode(reason).byteLength <= 123) {
    return reason;
  }
  let bytes = 0;
  let end = 0;
  for (const char of reason) {
    const charBytes = textEncoder.encode(char).byteLength;
    if (bytes + charBytes > 123) break;
    bytes += charBytes;
    end += char.length;
  }
  return reason.slice(0, end);
}

/**
 * SessionGatewayDO is a session-scoped Durable Object proxy.
 *
 * Responsibilities:
 * - Deterministic edge session-affinity: Exactly one DO instance per session_id.
 * - Pure byte-forwarding proxy: Transparent bidirectional streaming (text & binary).
 * - Zero-trust auth passthrough: Passes Sec-WebSocket-Protocol (bare proctoring-v1 marker
 *   alongside proctoring-v1.{token}) unchanged to FastAPI.
 * - 1:1 Connection Lifecycle: When client disconnects, origin socket is closed cleanly.
 *   When client reconnects, a fresh outbound origin connection is established.
 */
export class SessionGatewayDO {
  private state: DurableObjectState;
  private env: Env;

  constructor(state: DurableObjectState, env: Env) {
    this.state = state;
    this.env = env;
  }

  async fetch(request: Request): Promise<Response> {
    const upgradeHeader = request.headers.get("Upgrade");
    if (!upgradeHeader || upgradeHeader.toLowerCase() !== "websocket") {
      return new Response("Expected WebSocket Upgrade", {
        status: 426,
        headers: { Upgrade: "websocket" },
      });
    }

    const subprotocolHeader = request.headers.get("Sec-WebSocket-Protocol");
    const originBaseUrl = this.env.ORIGIN_WS_URL || "ws://localhost:8000/ws";

    // 1. Prepare outbound request to origin FastAPI backend
    const originHeaders: Record<string, string> = {
      Upgrade: "websocket",
      Connection: "Upgrade",
    };

    if (subprotocolHeader) {
      originHeaders["Sec-WebSocket-Protocol"] = subprotocolHeader;
    }

    const clientIp = request.headers.get("cf-connecting-ip") || request.headers.get("x-forwarded-for");
    if (clientIp) {
      originHeaders["X-Forwarded-For"] = clientIp;
    }

    const originReq = new Request(originBaseUrl, {
      headers: originHeaders,
    });

    let originResponse: Response;
    try {
      originResponse = await fetch(originReq);
    } catch (err) {
      console.error("Failed to reach origin WebSocket backend:", err);
      return new Response("Origin backend unavailable", { status: 502 });
    }

    // 2. If origin rejected the upgrade (e.g. non-101 HTTP status), pass the origin response directly
    const originWs = originResponse.webSocket;
    if (originResponse.status !== 101 || !originWs) {
      return new Response(originResponse.body, {
        status: originResponse.status,
        headers: originResponse.headers,
      });
    }

    // 3. Origin accepted! Create client WebSocket pair and bind 1:1 bidirectional forwarding
    const webSocketPair = new WebSocketPair();
    const [clientSocket, serverSocket] = Object.values(webSocketPair);

    // Bidirectional message forwarding
    serverSocket.addEventListener("message", (event: MessageEvent) => {
      try {
        if (originWs.readyState === WebSocket.OPEN || typeof originWs.readyState === "undefined") {
          originWs.send(event.data);
        }
      } catch (err) {
        console.error("Error forwarding client message to origin:", err);
      }
    });

    originWs.addEventListener("message", (event: MessageEvent) => {
      try {
        if (serverSocket.readyState === WebSocket.OPEN || typeof serverSocket.readyState === "undefined") {
          serverSocket.send(event.data);
        }
      } catch (err) {
        console.error("Error forwarding origin message to client:", err);
      }
    });

    serverSocket.accept();
    originWs.accept();

    // 1:1 Connection Lifecycle: Clean close propagation
    serverSocket.addEventListener("close", (event: CloseEvent) => {
      try {
        originWs.close(
          sanitizeCloseCode(event.code),
          sanitizeCloseReason(event.reason || "Client disconnected")
        );
      } catch (err) {
        // Already closed or terminating
      }
    });

    originWs.addEventListener("close", (event: CloseEvent) => {
      try {
        serverSocket.close(
          sanitizeCloseCode(event.code),
          sanitizeCloseReason(event.reason || "Origin disconnected")
        );
      } catch (err) {
        // Already closed or terminating
      }
    });

    // Error propagation
    serverSocket.addEventListener("error", () => {
      try {
        originWs.close(1011, "Client socket error");
      } catch {}
    });

    originWs.addEventListener("error", () => {
      try {
        serverSocket.close(1011, "Origin socket error");
      } catch {}
    });

    const responseHeaders: Record<string, string> = {};
    const originSubprotocol = originResponse.headers.get("Sec-WebSocket-Protocol");
    if (originSubprotocol) {
      responseHeaders["Sec-WebSocket-Protocol"] = originSubprotocol;
    }

    return new Response(null, {
      status: 101,
      webSocket: clientSocket,
      headers: responseHeaders,
    });
  }
}
