# Context

Cross-session mental model for the AI Proctoring Engine. Read together
with `CLAUDE.md`, `SYSTEM_STATE.md`, `SKILLS_ALIGNMENT.md`, and
`ARCHITECTURE.md`.

---

## 1. What this project is

A **low-latency AI Proctoring Engine** that:

- Integrates with an LMS via **LTI 1.3** to establish a proctored exam
  session.
- Captures webcam and microphone in the browser (strictly after
  `session_ready`), runs lightweight face presence client-side, buffers
  offline telemetry in a bounded FIFO ring buffer, and streams sparse
  frames, VAD-gated Opus/WebM audio chunks, and browser events over an
  authenticated WebSocket (optionally via the Cloudflare Durable
  Objects edge gateway).
- Runs server-side modalities: face presence / count, identity match vs.
  enrollment, head pose / gaze, object detection (denylist), audio
  voice-activity detection (`pcm16_le` / `pcm16_be`), liveness
  (MiniFASNetV2 via ONNX Runtime, print/screen-replay only), and
  browser events (`audio_status` is lifecycle-only and never flags).
- Fuses signals into immutable `Flag`s via `SessionAggregator`
  (zero-tolerance, gaze-away ladder, accumulated-score path,
  accommodation exemptions, book severity), persisted atomically with
  `TerminationRecord` and `ExamSession.status` under
  `SELECT ... FOR UPDATE`.
- Persists an append-only audit trail in PostgreSQL (`Flag`,
  `TerminationRecord`, `TerminationDeliveryEvent`) plus S3-compatible
  evidence storage (Cloudflare R2 / MinIO) with SHA-256 verification
  and `retention_expires_at`.
- Enqueues outbound LMS callbacks through a transactional outbox
  (`lms_delivery_outbox`) processed by `LmsDeliveryWorker`.

## 2. Current state summary

- All core application layers, the browser client, the Cloudflare DO
  edge gateway, Steps A–G hardening, and all P1 operational wiring
  (live DB/Redis `PolicyConfig` lookup, standalone
  `proctoring_engine.worker`, `k8s/` Redis 7 + aligned prod env/secrets,
  SHA-256-verified ML model baking + `_AlwaysZeroBackend` removal,
  retention CronJob + CLI, KMS AES-256-GCM envelope encryption,
  bounded-cardinality Prometheus `/metrics`, and hardened `ffmpeg`
  Opus/WebM → PCM transcoding) are implemented on `main` (HEAD
  `22b445e`; Alembic head: `20261228_0006`; test counts: see CI).
- Remaining items are live cluster provisioning (external secret
  manager/IRSA, Redis AUTH/TLS overlay, pinned tags/digests, load
  testing), pilot threshold calibration, and legal review.

## 3. Locked decisions (do not re-derive or re-litigate)

| Decision | Source |
|---|---|
| Backend: Python 3.11+ / FastAPI, async-native | `docs/proctoring-engine-v1-spec.md` §1 |
| Hybrid inference: lightweight client-side, heavy server-side | `docs/proctoring-engine-v1-spec.md` §1, §2 |
| LMS integration: LTI 1.3 (OAuth2 / JWT) | `docs/proctoring-engine-v1-spec.md` §1, `docs/02` §1 |
| Transport: WebSocket with `Sec-WebSocket-Protocol` (`proctoring-v1.<jwt>`), LTI redirect in URL fragment (`#`) | `src/proctoring_engine/websocket/routes.py`, `src/proctoring_engine/lti/service.py` |
| Edge WebSocket gateway: Cloudflare Durable Objects (proxy-only, fresh origin connection per reconnect) | `gateway/`, `docs/02-ingestion-layer-design.md` |
| Persistence: PostgreSQL 15+ (audit) + S3-compatible R2/MinIO (evidence) + Redis (state/lease/aggregator snapshots) | `docs/DEPLOYMENT.md`, `src/proctoring_engine/` |
| Scale: thousands of concurrent sessions | `docs/proctoring-engine-v1-spec.md` §1, `docs/DEPLOYMENT.md` §3 |
| CI: GitHub Actions (`unit`, `integration` Postgres 15, `build`, `client`, `gateway`) | `.github/workflows/ci.yml` |
| Consent & readiness gate: WS rejects missing consent (`4009`); client waits for `session_ready` before `getUserMedia` / capture / buffering | `src/proctoring_engine/websocket/routes.py`, `client/src/ws-client.ts`, `client/src/main.ts` |
| Concurrency control: Layer 1 Redis WS lease (`4010`), Layer 2 active-exam lock (`409` / `4010`), `SELECT ... FOR UPDATE` in `apply_transition` | `src/proctoring_engine/websocket/lease.py`, `src/proctoring_engine/lti/service.py`, `src/proctoring_engine/orchestration/_state_machine.py` |
| State-change atomicity & re-termination: `Flag` + `TerminationRecord` + `ExamSession.status=TERMINATED` + `LmsDeliveryOutbox` commit together; `TERMINATED → REINSTATED → TERMINATED` allowed with append-only `TerminationRecord` rows (unique constraint dropped in `0004`) | `migrations/versions/20261226_0004_drop_termination_session_unique.py`, `migrations/versions/20261228_0006_lms_delivery_outbox.py` |
| Append-only audit trail: `Flag`, `TerminationRecord`, `TerminationDeliveryEvent` (ORM + DB triggers) | `src/proctoring_engine/models.py`, `migrations/versions/` |
| Policy swap boundary: `PolicySnapshot.default_hardcoded()` gated by `USE_HARDCODED_POLICY` (forbidden in `staging`/`prod`/`production`) | `src/proctoring_engine/config.py`, `src/proctoring_engine/fusion/aggregator.py` |
| Object detection: denylist (`cell phone`, `laptop`, `tv`, conditional `book`). Earbuds / smartwatches deferred from v1. | `docs/proctoring-engine-v1-spec.md` §3.2 |
| Liveness: `uniface[cpu]` MiniFASNetV2 via ONNX Runtime (`LIVENESS_MODEL_PATH`); print/screen-replay only | `src/proctoring_engine/inference/liveness.py` |
| Audio capture & transcoding: browser VAD-gated `MediaRecorder` (`webm_opus`/`ogg_opus`); backend transcodes via hardened `ffmpeg`/`libopus` (`-protocol_whitelist pipe`, `-threads 1`, `-vn -sn -dn`) into `webrtcvad` and also supports `pcm16_le`/`pcm16_be` | `client/src/audio-capture.ts`, `src/proctoring_engine/preprocessing/audio.py`, `src/proctoring_engine/orchestration/_frame_dispatcher.py` |
| Evidence encryption & retention: self-contained `AIPE\x01` AES-256-GCM KMS envelope encryption (fail-closed `KMS_KEY_ID` in staging/prod, AAD bound to session/flag/artifact_type) + daily retention CronJob (`k8s/13-cronjob-retention.yaml`, keyset/savepoint batching) | `src/proctoring_engine/evidence/_kms.py`, `src/proctoring_engine/evidence/_s3.py`, `src/proctoring_engine/retention.py` |
| Observability: bounded-cardinality Prometheus `/metrics` on both API (`:8000`) and worker (`:8081`) with optional `METRICS_AUTH_TOKEN` Bearer auth | `src/proctoring_engine/metrics.py`, `src/proctoring_engine/api.py`, `src/proctoring_engine/worker.py` |
| `kill_switch` reason codes: Python `RULE_*` constants (`second_person`, `gaze_away_frequency`, `accumulated_score`, `liveness_check_failed`, `identity_mismatch`) | `src/proctoring_engine/fusion/aggregator.py`, `client/src/kill-switch.ts` |
| `PolicyConfig.name` uniqueness: partial unique index on active non-retired rows (`uq_policy_configs_active_name`) | `src/proctoring_engine/models.py` |
| Embedding storage: JSONB float array for v1 (`pgvector` not used) | `src/proctoring_engine/models.py` |

## 4. Remaining open / follow-up items

1. **Live Kubernetes cluster provisioning** — external secret manager /
   IRSA annotations for AWS KMS/S3, Redis AUTH/TLS overlay, pinned
   container image digests, and load testing against target exam
   concurrency.
2. **Threshold calibration & legal review** — default policy thresholds
   and jurisdiction-specific consent/retention windows require pilot
   calibration and legal sign-off.
3. **TelemetryEvent retention column** — retention currently cascades
   from `ExamSession.retention_expires_at`; `run_retention_deletion`
   scopes to `EvidenceArtifact` only in v1.

## 5. File map

| If you need to… | Read |
|---|---|
| Current implementation state & checklist | `SYSTEM_STATE.md` |
| Role contract & guardrails | `SKILLS_ALIGNMENT.md` |
| Architecture, data flow, state machine, log | `ARCHITECTURE.md` |
| Deployment topology & sizing | `docs/DEPLOYMENT.md` |
| Locked v1 spec | `docs/proctoring-engine-v1-spec.md` |
| Layer design docs | `docs/00-index-and-architecture-flow.md`, `docs/01`–`08` |
| ORM models | `src/proctoring_engine/models.py` |
| Migrations (`0001` → `0006`) | `migrations/versions/` |
| Migration regression test | `tests/test_migration_chain.py` |
| LTI 1.3 launch & session lock | `src/proctoring_engine/lti/` |
| WebSocket protocol & lease | `src/proctoring_engine/websocket/` |
| Edge gateway (Cloudflare DO) | `gateway/` |
| Preprocessing | `src/proctoring_engine/preprocessing/` |
| Inference (incl. liveness) | `src/proctoring_engine/inference/` |
| Fusion & Redis state store | `src/proctoring_engine/fusion/` |
| Evidence store, KMS & retention | `src/proctoring_engine/evidence/`, `src/proctoring_engine/retention.py` |
| Standalone background worker | `src/proctoring_engine/worker.py` |
| Prometheus metrics | `src/proctoring_engine/metrics.py` |
| ML model manifest | `src/proctoring_engine/inference/model_manifest.py` |
| Kubernetes manifests (`00-` → `13-`) | `k8s/` |
| Orchestration & LMS outbox | `src/proctoring_engine/orchestration/` |
| Browser client (capture, buffer, audio) | `client/` |
| CI workflow | `.github/workflows/ci.yml` |
| Environment variable template | `.env.example` |
