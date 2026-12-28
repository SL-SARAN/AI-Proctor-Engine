"""Tests for Step G backend audio wire contract (Opus/WebM, PCM16-BE, audio_status)."""

from __future__ import annotations

import base64
import struct
import subprocess
import uuid
from datetime import datetime, timezone
from unittest.mock import MagicMock

import numpy as np
import pytest

from proctoring_engine.fusion.aggregator import PolicySnapshot, SessionContext
from proctoring_engine.orchestration._flag_persistence_worker import (
    _build_from_telemetry_audio,
)
from proctoring_engine.orchestration._frame_dispatcher import (
    FrameDispatcher,
    FrameDispatcherConfig,
)
from proctoring_engine.preprocessing.audio import (
    AudioDecodeError,
    DecoderUnknownEncoding,
    FfmpegUnavailableError,
    transcode_opus_to_pcm16,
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
def test_dispatcher_skips_pcm_decode_for_non_pcm_without_error(
    monkeypatch: pytest.MonkeyPatch, enc: str
) -> None:
    # Force ffmpeg absent so this test stays deterministic on Linux CI runners
    # where ffmpeg is preinstalled.
    monkeypatch.setattr(
        "proctoring_engine.preprocessing.audio.shutil.which", lambda _: None
    )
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


@pytest.mark.parametrize(
    ("encoding", "expected_fmt"),
    [("webm_opus", "webm"), ("ogg_opus", "ogg")],
)
def test_transcode_opus_to_pcm16_invokes_hardened_ffmpeg_command(
    monkeypatch: pytest.MonkeyPatch, encoding: str, expected_fmt: str
) -> None:
    captured: dict[str, object] = {}
    pcm_out = struct.pack("<320h", *([100] * 320))

    monkeypatch.setattr(
        "proctoring_engine.preprocessing.audio.shutil.which",
        lambda name: "/usr/bin/ffmpeg",
    )

    def _fake_run(cmd, *, input, capture_output, timeout, check):
        captured["cmd"] = cmd
        captured["input"] = input
        captured["timeout"] = timeout
        return subprocess.CompletedProcess(cmd, 0, stdout=pcm_out, stderr=b"")

    monkeypatch.setattr(
        "proctoring_engine.preprocessing.audio.subprocess.run", _fake_run
    )

    b64 = base64.b64encode(b"fake-opus-bytes").decode("ascii")
    samples = transcode_opus_to_pcm16(b64, encoding=encoding, sample_rate_hz=16000)

    assert isinstance(samples, np.ndarray)
    assert samples.dtype == np.int16
    assert len(samples) == 320
    assert int(samples[0]) == 100
    cmd = captured["cmd"]
    assert isinstance(cmd, list)
    assert cmd[cmd.index("-threads") + 1] == "1"
    assert "-protocol_whitelist" in cmd and cmd[cmd.index("-protocol_whitelist") + 1] == "pipe"
    assert cmd[cmd.index("-f") + 1] == expected_fmt
    assert "-vn" in cmd and "-sn" in cmd and "-dn" in cmd
    assert cmd[cmd.index("-ac") + 1] == "1"
    assert cmd[cmd.index("-ar") + 1] == "16000"
    assert cmd[cmd.index("-t") + 1] == "60"
    assert captured["input"] == b"fake-opus-bytes"
    assert captured["timeout"] == 5.0


def test_transcode_opus_to_pcm16_validation_and_error_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    b64 = base64.b64encode(b"fake-opus").decode("ascii")

    with pytest.raises(DecoderUnknownEncoding):
        transcode_opus_to_pcm16(b64, encoding="mp3", sample_rate_hz=16000)
    with pytest.raises(AudioDecodeError, match="sample_rate_hz"):
        transcode_opus_to_pcm16(b64, encoding="webm_opus", sample_rate_hz=44100)
    with pytest.raises(AudioDecodeError, match="empty"):
        transcode_opus_to_pcm16("", encoding="webm_opus", sample_rate_hz=16000)
    with pytest.raises(AudioDecodeError, match="base64"):
        transcode_opus_to_pcm16("not!base64", encoding="webm_opus", sample_rate_hz=16000)
    with pytest.raises(AudioDecodeError, match="max base64 size"):
        transcode_opus_to_pcm16(
            b64, encoding="webm_opus", sample_rate_hz=16000, max_input_bytes=4
        )
    for bad_timeout in (0, -1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="timeout_seconds"):
            transcode_opus_to_pcm16(
                b64, encoding="webm_opus", sample_rate_hz=16000, timeout_seconds=bad_timeout  # type: ignore[arg-type]
            )
    for bad_int in (0, -1, True, 1.5, float("nan")):
        with pytest.raises(ValueError, match="max_input_bytes"):
            transcode_opus_to_pcm16(
                b64, encoding="webm_opus", sample_rate_hz=16000, max_input_bytes=bad_int  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="max_duration_seconds"):
            transcode_opus_to_pcm16(
                b64, encoding="webm_opus", sample_rate_hz=16000, max_duration_seconds=bad_int  # type: ignore[arg-type]
            )

    # Missing ffmpeg
    monkeypatch.setattr(
        "proctoring_engine.preprocessing.audio.shutil.which", lambda _: None
    )
    with pytest.raises(FfmpegUnavailableError):
        transcode_opus_to_pcm16(b64, encoding="webm_opus", sample_rate_hz=16000)

    # Non-zero exit code, timeout, odd byte count, oversized output
    monkeypatch.setattr(
        "proctoring_engine.preprocessing.audio.shutil.which",
        lambda _: "/usr/bin/ffmpeg",
    )
    monkeypatch.setattr(
        "proctoring_engine.preprocessing.audio.subprocess.run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=b"bad header"),
    )
    with pytest.raises(AudioDecodeError, match="exit 1"):
        transcode_opus_to_pcm16(b64, encoding="webm_opus", sample_rate_hz=16000)

    monkeypatch.setattr(
        "proctoring_engine.preprocessing.audio.subprocess.run",
        lambda *a, **kw: (_ for _ in ()).throw(subprocess.TimeoutExpired("ffmpeg", 5.0)),
    )
    with pytest.raises(AudioDecodeError, match="timed out"):
        transcode_opus_to_pcm16(b64, encoding="webm_opus", sample_rate_hz=16000)

    monkeypatch.setattr(
        "proctoring_engine.preprocessing.audio.subprocess.run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout=b"\x00\x01\x02", stderr=b""),
    )
    with pytest.raises(AudioDecodeError, match="odd byte count"):
        transcode_opus_to_pcm16(b64, encoding="webm_opus", sample_rate_hz=16000)

    monkeypatch.setattr(
        "proctoring_engine.preprocessing.audio.subprocess.run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout=b"\x00" * (16000 * 2 + 2), stderr=b""),
    )
    with pytest.raises(AudioDecodeError, match="max output size"):
        transcode_opus_to_pcm16(
            b64, encoding="webm_opus", sample_rate_hz=16000, max_duration_seconds=1
        )


def test_dispatcher_feeds_transcoded_webm_opus_into_vad(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    disp = _make_dispatcher()
    fake_vad = MagicMock()
    fake_result = MagicMock()
    fake_result.event_type = "silence"
    fake_vad.run.return_value = fake_result
    disp._audio_vad = fake_vad

    monkeypatch.setattr(
        "proctoring_engine.orchestration._frame_dispatcher.transcode_opus_to_pcm16",
        lambda *a, **kw: np.zeros(640, dtype=np.int16),
    )
    msg = parse_client_message(
        {
            "type": "audio_chunk",
            "session_id": str(disp._config.context.exam_session_id),
            "captured_at": datetime.now(timezone.utc).isoformat(),
            "payload": {
                "audio": base64.b64encode(b"webm-opus").decode("ascii"),
                "sample_rate_hz": 16000,
                "duration_ms": 20,
                "encoding": "webm_opus",
                "chunk_duration_ms": 40,
            },
        }
    )
    assert isinstance(msg, TelemetryAudioChunk)
    disp._dispatch_audio_chunk(msg, uuid.uuid4())
    assert disp.error_count == 0
    fake_vad.run.assert_called_once()
    frames_arg = fake_vad.run.call_args.args[0]
    assert len(frames_arg) == 2  # 640 samples @ 16 kHz / 20 ms = 2 frames

    # Missing ffmpeg -> skipped cleanly (error_count unchanged)
    monkeypatch.setattr(
        "proctoring_engine.orchestration._frame_dispatcher.transcode_opus_to_pcm16",
        lambda *a, **kw: (_ for _ in ()).throw(FfmpegUnavailableError("missing")),
    )
    disp._dispatch_audio_chunk(msg, uuid.uuid4())
    assert disp.error_count == 0

    # Corrupt container -> increments error_count
    monkeypatch.setattr(
        "proctoring_engine.orchestration._frame_dispatcher.transcode_opus_to_pcm16",
        lambda *a, **kw: (_ for _ in ()).throw(AudioDecodeError("corrupt")),
    )
    disp._dispatch_audio_chunk(msg, uuid.uuid4())
    assert disp.error_count == 1
