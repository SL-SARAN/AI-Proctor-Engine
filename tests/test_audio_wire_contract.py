"""Tests for Step G backend audio wire contract (Opus/WebM, PCM16-BE, audio_status)."""

from __future__ import annotations

import base64
import struct
import uuid
from datetime import datetime, timezone

import pytest

from proctoring_engine.fusion.aggregator import PolicySnapshot, SessionContext
from proctoring_engine.orchestration._flag_persistence_worker import (
    _build_from_telemetry_audio,
)
from proctoring_engine.orchestration._frame_dispatcher import (
    FrameDispatcher,
    FrameDispatcherConfig,
)
from proctoring_engine.websocket import (
    BufferedEvent,
    TelemetryEventBuffer,
    parse_client_message,
)
from proctoring_engine.websocket.client import (
    EnvelopeValidationError,
    TelemetryAudioChunk,
    TelemetryBrowserEvent,
    VALID_BROWSER_EVENTS,
)


def _make_dispatcher() -> FrameDispatcher:
    return FrameDispatcher(
        config=FrameDispatcherConfig(
            policy_snapshot=PolicySnapshot.default_hardcoded(),
            context=SessionContext(
                exam_session_id=uuid.uuid4(),
                participant_id=uuid.uuid4(),
                exam_reference="exam-1",
                policy_config_id=uuid.uuid4(),
            ),
        ),
        event_buffer=TelemetryEventBuffer(maxlen=16),
    )


def test_parse_audio_encodings_default_and_validation() -> None:
    now = datetime.now(timezone.utc).isoformat()
    sid = str(uuid.uuid4())

    # Omitted encoding defaults to pcm16_le
    default_msg = parse_client_message(
        {
            "type": "audio_chunk",
            "session_id": sid,
            "captured_at": now,
            "payload": {
                "audio": "AQIDBA==",
                "sample_rate_hz": 16000,
                "duration_ms": 20,
            },
        }
    )
    assert isinstance(default_msg, TelemetryAudioChunk)
    assert default_msg.payload.encoding == "pcm16_le"
    assert default_msg.payload.chunk_duration_ms is None

    for enc in ("webm_opus", "ogg_opus", "pcm16_le", "pcm16_be", "unknown"):
        msg = parse_client_message(
            {
                "type": "audio_chunk",
                "session_id": sid,
                "captured_at": now,
                "payload": {
                    "audio": "AQIDBA==",
                    "sample_rate_hz": 48000,
                    "duration_ms": 20,
                    "encoding": enc,
                    "chunk_duration_ms": 4000,
                },
            }
        )
        assert isinstance(msg, TelemetryAudioChunk)
        assert msg.payload.encoding == enc
        assert msg.payload.chunk_duration_ms == 4000

    with pytest.raises(EnvelopeValidationError):
        parse_client_message(
            {
                "type": "audio_chunk",
                "session_id": sid,
                "captured_at": now,
                "payload": {
                    "audio": "AQIDBA==",
                    "sample_rate_hz": 48000,
                    "duration_ms": 20,
                    "encoding": "mp3",
                },
            }
        )

    for bad_dur in (0, 60001, 4000.5):
        with pytest.raises(EnvelopeValidationError):
            parse_client_message(
                {
                    "type": "audio_chunk",
                    "session_id": sid,
                    "captured_at": now,
                    "payload": {
                        "audio": "AQIDBA==",
                        "sample_rate_hz": 48000,
                        "duration_ms": 20,
                        "encoding": "webm_opus",
                        "chunk_duration_ms": bad_dur,
                    },
                }
            )


@pytest.mark.parametrize("enc", ["webm_opus", "ogg_opus", "unknown"])
def test_dispatcher_skips_pcm_decode_for_non_pcm_without_error(enc: str) -> None:
    now = datetime.now(timezone.utc).isoformat()
    disp = _make_dispatcher()
    msg = parse_client_message(
        {
            "type": "audio_chunk",
            "session_id": str(disp._config.context.exam_session_id),
            "captured_at": now,
            "payload": {
                "audio": "AQIDBA==",
                "sample_rate_hz": 48000,
                "duration_ms": 20,
                "encoding": enc,
                "chunk_duration_ms": 4000,
            },
        }
    )
    assert isinstance(msg, TelemetryAudioChunk)
    disp._dispatch_audio_chunk(msg, uuid.uuid4())
    assert disp.error_count == 0
    assert disp.flag_decisions.qsize() == 0


def test_dispatcher_decodes_pcm16_be_without_error() -> None:
    # 160 samples of silence @ 8 kHz = 20 ms
    pcm_be = base64.b64encode(struct.pack(">160h", *([0] * 160))).decode("ascii")
    disp = _make_dispatcher()
    msg = parse_client_message(
        {
            "type": "audio_chunk",
            "session_id": str(disp._config.context.exam_session_id),
            "captured_at": datetime.now(timezone.utc).isoformat(),
            "payload": {
                "audio": pcm_be,
                "sample_rate_hz": 8000,
                "duration_ms": 20,
                "encoding": "pcm16_be",
            },
        }
    )
    assert isinstance(msg, TelemetryAudioChunk)
    disp._dispatch_audio_chunk(msg, uuid.uuid4())
    assert disp.error_count == 0
    assert disp.flag_decisions.qsize() == 0


def test_audio_status_browser_event_emits_zero_flags() -> None:
    assert "audio_status" in VALID_BROWSER_EVENTS
    disp = _make_dispatcher()
    for state in ("ready", "track_unmuted", "track_muted", "permission_denied", "track_ended"):
        msg = parse_client_message(
            {
                "type": "browser_event",
                "session_id": str(disp._config.context.exam_session_id),
                "captured_at": datetime.now(timezone.utc).isoformat(),
                "payload": {
                    "event_type": "audio_status",
                    "detail": {"state": state},
                },
            }
        )
        assert isinstance(msg, TelemetryBrowserEvent)
        disp._dispatch_browser_event(msg, uuid.uuid4())
    assert disp.error_count == 0
    assert disp.flag_decisions.qsize() == 0


def test_telemetry_audio_persistence_preserves_encoding_and_chunk_duration() -> None:
    now = datetime.now(timezone.utc)
    msg = parse_client_message(
        {
            "type": "audio_chunk",
            "session_id": str(uuid.uuid4()),
            "captured_at": now.isoformat(),
            "payload": {
                "audio": "AQIDBA==",
                "sample_rate_hz": 48000,
                "duration_ms": 20,
                "encoding": "webm_opus",
                "chunk_duration_ms": 4000,
            },
        }
    )
    assert isinstance(msg, TelemetryAudioChunk)
    ev = BufferedEvent(
        synthetic_id=uuid.uuid4(),
        seq=1,
        received_at=now,
        message=msg,
    )
    row = _build_from_telemetry_audio(msg, ev)
    assert row.raw_value["encoding"] == "webm_opus"
    assert row.raw_value["chunk_duration_ms"] == 4000
    assert row.raw_value["sample_rate_hz"] == 48000
    assert row.raw_value["duration_ms"] == 20
