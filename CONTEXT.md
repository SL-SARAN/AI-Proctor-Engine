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
  edge gateway, and Steps A–G hardening are implemented on `main`
  (Alembic head: `20261228_0006`; test counts: see CI).
- Remaining work is operational/runtime wiring rather than missing core
  layers: live DB/Redis policy lookup for `/ws`, server-side Opus/WebM
  decoding (`ffmpeg`/`libopus`), standalone `proctoring_engine.worker`
  entrypoint, retention CronJob, `/metrics`, KMS envelope encryption,
  `k8s/` Redis/LTI/ML wiring, `_AlwaysZeroBackend` cleanup, and live
  cluster provisioning.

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
| Audio capture: browser VAD-gated `MediaRecorder` (`webm_opus`/`ogg_opus`); backend accepts containers cleanly without `4006` and decodes `pcm16_le`/`pcm16_be` for `webrtcvad` | `client/src/audio-capture.ts`, `src/proctoring_engine/orchestration/_frame_dispatcher.py` |
| `kill_switch` reason codes: Python `RULE_*` constants (`second_person`, `gaze_away_frequency`, `accumulated_score`, `liveness_check_failed`, `identity_mismatch`) | `src/proctoring_engine/fusion/aggregator.py`, `client/src/kill-switch.ts` |
| `PolicyConfig.name` uniqueness: partial unique index on active non-retired rows (`uq_policy_configs_active_name`) | `src/proctoring_engine/models.py` |
| Embedding storage: JSONB float array for v1 (`pgvector` not used) | `src/proctoring_engine/models.py` |

## 4. Remaining open / follow-up items

1. **Server-side Opus/WebM transcoding** — wire `ffmpeg`/`libopus` to
   decode browser `webm_opus`/`ogg_opus` chunks into PCM for `webrtcvad`.
2. **Live `/ws` `PolicyConfig` loading** — replace
   `PolicySnapshot.default_hardcoded()` at the single swap boundary so
   `POST /admin/policy-config` reports `active_in_live_ws: true`.
3. **Production runtime wiring** — standalone `proctoring_engine.worker`
   entrypoint (`k8s/04-deployment-worker.yaml`), retention CronJob,
   `/metrics`, KMS envelope encryption, Redis/LTI env wiring in `k8s/`,
   ML weights/deps in `Dockerfile`/`pyproject.toml`, and replacing
   `_AlwaysZeroBackend`.
4. **Threshold calibration & legal review** — default policy thresholds
   and jurisdiction-specific consent/retention windows require pilot
   calibration and legal sign-off.
5. **TelemetryEvent retention column** — retention currently cascades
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
| Evidence store & retention | `src/proctoring_engine/evidence/` |
| Orchestration & LMS outbox | `src/proctoring_engine/orchestration/` |
| Browser client (capture, buffer, audio) | `client/` |
| CI workflow | `.github/workflows/ci.yml` |
| Environment variable template | `.env.example` |
