# CLAUDE

Navigation aid for new AI coding sessions on the AI Proctoring Engine.
Read this first, then read the four cross-cutting files it points to,
then read the design doc for the layer you are about to touch.

---

## Read in this order, every session

1. **`SYSTEM_STATE.md`** — what is built, what is verified, what is
   open, and the System State Status checklist at the end.
2. **`SKILLS_ALIGNMENT.md`** — the role contract, guardrails, and
   verification rules.
3. **`ARCHITECTURE.md`** — the layer-by-layer architecture, data flow,
   state machine, invariants, deployment topology, and iteration log.
4. **`CONTEXT.md`** — locked decisions, open items, file map, and
   cross-cutting rules.

Then read the layer-specific design doc in `docs/0X-…-design.md` and
the locked spec at `docs/proctoring-engine-v1-spec.md` before
touching code.

---

## The hard rules (do not violate)

- One atomic system layer or step per turn. Verify with real tests
  (including live PostgreSQL 15 for any DB, migration, or locking
  change) and an independent read-only review before committing.
- No placeholders, no truncation, no fabricated outputs. Files are
  complete end-to-end or the turn halts.
- No invented APIs, methods, libraries, configurations, or numbers.
  Cite a verified source (`docs/`, the actual source tree,
  `pyproject.toml`) or halt and ask.
- Every flag must carry a structural proof path: contributing
  `TelemetryEvent` IDs, `confidence_interval`, bounding box where
  applicable, immutable audit record.
- `Flag`, `TerminationRecord`, and `TerminationDeliveryEvent` rows
  are append-only. `ProctorReview` sits alongside `Flag` and never
  replaces it. Both ORM listeners and PostgreSQL triggers enforce
  this.
- `ExamSession.consent_recorded_at` must be set before any telemetry
  or capture starts. Enforced server-side at the WebSocket handshake
  (`4009`) and client-side by gating capture strictly on `session_ready`.
- The client rolling buffer is never transmitted during normal
  operation; flush only on a confirmed flag / kill-switch / `pagehide`.
- The internal `/sessions/{id}/terminate` route uses a distinct
  service-to-service credential (`INTERNAL_TERMINATE_TOKEN`), never an
  LTI-derived student or instructor token.
- Thresholds live in `PolicyConfig` / `PolicySnapshot`, not in ad-hoc
  conditionals. `PolicySnapshot.default_hardcoded()` is isolated behind
  `USE_HARDCODED_POLICY`, which the boot guard forbids in `staging` /
  `prod` / `production`.
- Schema changes are verified against real PostgreSQL 15 (migrations
  upgrade + downgrade + triggers + locking), not SQLite alone.
- Keep `main` clean with atomic commits pushed to `origin/main`.

---

## What is built today (HEAD `22b445e` + docs alignment)

All core application layers, edge gateway, browser client, Steps A–G
reliability/security hardening, and operational P1 runtime wiring are
implemented on `main` (test counts: see CI):

- **Data model & Alembic chain (`20260717_0001` → `20261228_0006`):**
  - `src/proctoring_engine/models.py` — core entities including
    `AdminUser`, `IdentityVerificationOverrideRequest`,
    `TerminationDeliveryEvent`, and `LmsDeliveryOutbox`.
  - Migrations: `0001` initial schema + `termination_record_immutable`,
    `0002` `flag_immutable` trigger, `0003` nullable
    `triggering_flag_id` + CHECK constraint, `0004` drop unique
    constraint on `termination_records.exam_session_id` (enabling
    append-only re-termination), `0005` append-only
    `termination_delivery_events` + trigger, `0006` transactional
    `lms_delivery_outbox` + `lms_delivery_status` enum.
  - `tests/test_migration_chain.py` enforces case-insensitive checks
    preventing unguarded duplicate DDL in post-initial migrations
    (idempotent `IF NOT EXISTS` guards are allowed for upgrading
    pre-existing databases).
- **LTI 1.3 launch & active-exam lock (`src/proctoring_engine/lti/`):**
  - `GET /lti/login`, `POST /lti/launch`, HS256 session tokens
    delivered in the URL fragment (`#`).
  - `LaunchStateStore` Protocol with `InMemoryLaunchStateStore` and
    `RedisLaunchStateStore` (Lua atomic consume).
  - Layer 2 student-level active-exam lock (`409 active_session_exists`)
    plus `_activate_session` `Participant FOR UPDATE` guard.
- **Authenticated WebSocket protocol (`src/proctoring_engine/websocket/`):**
  - Token exclusively via `Sec-WebSocket-Protocol` (`proctoring-v1.<jwt>`).
  - Explicit `session_ready` gate emitted only after all handshake
    checks pass.
  - Close codes: `4001` auth failed, `4002` expired, `4003` session
    invalid (also missing `PolicyConfig`), `4004` session mismatch,
    `4005` not learner, `4006` protocol error, `4007` heartbeat timeout,
    `4008` identity backend unavailable, `4009` consent required,
    `4010` session already connected / another active session for same
    participant.
  - Layer 1 single-connection lease (`RedisConnectionLeaseStore` /
    `InMemoryConnectionLeaseStore` + Lua compare-and-expire/delete) and
    pong-driven heartbeat (`DEFAULT_LEASE_TTL_SECONDS = 25`).
- **Cloudflare Durable Objects edge gateway (`gateway/`):**
  - Session-affinity WebSocket proxy, origin rejection passthrough,
    cross-platform Vitest unit + E2E suite against real FastAPI.
- **Preprocessing, inference, and fusion:**
  - `src/proctoring_engine/preprocessing/` — frame/audio decode,
    hardened `ffmpeg` `transcode_opus_to_pcm16()` (`webm_opus` /
    `ogg_opus` → mono int16 PCM with `-protocol_whitelist pipe`,
    `-threads 1`, `-vn -sn -dn`, pre-decode base64 cap, and hard
    duration/output caps), scheduler, rolling-buffer contract.
  - `src/proctoring_engine/inference/` — face presence, identity match,
    head pose / gaze, object detection (denylist), audio VAD
    (`webrtcvad-wheels`), liveness (`uniface[cpu]` MiniFASNetV2),
    browser events, and pure-stdlib SHA-256-verified
    `model_manifest.py` (4 artifacts baked into `/models` in
    `Dockerfile`, including `minifasnet/minifasnet_v2.onnx`).
  - `src/proctoring_engine/fusion/` — `SessionAggregator` (zero-tolerance,
    gaze ladder, accumulated score, exemptions, book severity),
    `to_snapshot()` / `from_snapshot()`, `RedisAggregatorStateStore`
    with Postgres fallback (`rehydrate_snapshot_from_db()`),
    live DB/Redis `PolicyConfig` lookup (`policy_store.py` with
    invalidation on `POST /admin/policy-config`),
    `PolicySnapshot.default_hardcoded()` swap boundary, and
    non-flagging `audio_status` lifecycle events.
- **Evidence store & retention (`src/proctoring_engine/evidence/`, `src/proctoring_engine/retention.py`):**
  - S3-compatible adapter (R2 / MinIO) with self-contained versioned
    `AIPE\x01` AES-256-GCM KMS envelope encryption (`_kms.py`,
    `Boto3KmsProvider`, `LocalDeterministicKmsProvider` for dev/tests,
    AAD binding `exam_session_id`/`artifact_id`/`artifact_type`,
    fail-closed `KMS_KEY_ID` guard in `staging`/`prod`/`production`,
    thread-safe concrete `encryption_key_reference` recording).
  - Plaintext SHA-256 integrity verification, hardened
    `POST /sessions/{id}/flags/{flag_id}/evidence`, and keyset/savepoint
    `run_retention_deletion` invoked by `python -m proctoring_engine.retention`
    (`k8s/13-cronjob-retention.yaml`).
- **API, standalone worker, orchestration & metrics:**
  - `SELECT ... FOR UPDATE` row-level locking in `apply_transition`,
    atomic `TERMINATED` + `TerminationRecord` + `Flag` commits,
    `REINSTATED` fast-track undo and re-termination (`REINSTATED → TERMINATED`),
    `FrameDispatcher` (removes `_AlwaysZeroBackend`; skips identity
    cleanly on approved-override path without suppressing `LIVENESS`;
    transcodes `webm_opus`/`ogg_opus` via `ffmpeg` into `webrtcvad`),
    `FlagPersistenceWorker` (drain-on-stop, persists audio `encoding`
    and `chunk_duration_ms`).
  - Standalone `python -m proctoring_engine.worker` (`worker.py`) with
    graceful `SIGINT`/`SIGTERM` drain, `RUN_EMBEDDED_WORKERS` gate,
    and `/healthz` + `/readyz` + `/metrics` probe server (`:8081`).
  - Transactional LMS callback outbox (`LmsDeliveryWorker`,
    `FOR UPDATE SKIP LOCKED`, `Idempotency-Key`, exponential backoff,
    dead-lettering, proctor endpoints and learner-safe masking).
  - Bounded-cardinality Prometheus telemetry (`metrics.py`) exposed on
    `/metrics` for both API (`:8000`) and worker (`:8081`), with
    optional constant-time `METRICS_AUTH_TOKEN` Bearer auth.
- **Browser client (`client/`):**
  - Vanilla TypeScript + Vite + Vitest.
  - `session_ready` timeout + capture gating, `CaptureLoop` with
    `FaceDetector`, bounded FIFO `OfflineBuffer` (60 entries / 10 MiB)
    with chronological reconnect drain and synchronous `pagehide` /
    kill-switch evidence upload, and VAD-gated `AudioCapture`
    (`webm_opus`/`ogg_opus` chunking with graceful permission/track
    handling).
- **Kubernetes manifests (`k8s/00-` through `k8s/13-`):**
  - Complete namespace, ConfigMap (`USE_HARDCODED_POLICY: "false"`,
    `LTI_STATE_STORE_BACKEND: "redis"`, `KMS_*`, `LTI_*`, `LMS_*`,
    `WORKER_*`, ML model paths), Secret, API & worker Deployments with
    `prometheus.io/*` annotations, Services, Ingresses, HPAs,
    NetworkPolicies (scoped Redis `6379`, retention external HTTPS
    `443`, `monitoring` scrape ingress), Redis 7 (`noeviction`,
    `12-redis.yaml`), and daily retention CronJob (`13-cronjob-retention.yaml`).
  - Validated in pytest via `tests/test_k8s_manifests.py` (`pyyaml`
    declared in `[project.optional-dependencies].dev`).
- **CI (`.github/workflows/ci.yml`):**
  - Python unit (SQLite, 3.11 & 3.12), PostgreSQL 15 integration,
    Docker build smoke test (verifying runtime `face_recognition`, all 4
    SHA-256-verified ML model artifacts, and `ffmpeg` `webm_opus` /
    `ogg_opus` → PCM → `webrtcvad`), `client/` tests + typecheck +
    build, and `gateway/` typecheck + unit + E2E tests.

## Known remaining gaps (operational / post-v1)

- Live Kubernetes cluster provisioning, external secret manager / IRSA
  wiring, Redis AUTH/TLS overlay, pinned image tags/digests, and load
  testing against real exam traffic.
- Pilot threshold calibration and legal review of consent/retention
  windows.
- `pyannote.audio` diarization and earbuds/smartwatch detection are
  **explicitly out of v1**.

## At the end of every turn

- Keep verification outputs raw and exact (no trimming or guesses).
- Run independent read-only review + real tests before committing.
- Update `SYSTEM_STATE.md` / `ARCHITECTURE.md` / `CONTEXT.md` when
  contracts, migrations, or architecture decisions change.
- Commit atomically and push to `origin/main` with a clean `git status`.
