"""Tests for ML model artifact manifest and _AlwaysZeroBackend removal."""

from __future__ import annotations

import base64
import hashlib
import io
import uuid
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import yaml

from proctoring_engine.fusion.aggregator import (
    PolicySnapshot,
    SessionContext,
)
from proctoring_engine.inference._types import (
    ConfidenceInterval,
    HeadPoseGazeResult,
    LivenessResult,
)
from proctoring_engine.inference.model_manifest import (
    MODEL_ARTIFACTS,
    ModelArtifact,
    compute_file_sha256,
    fetch_model_artifacts,
    verify_model_artifacts,
)
from proctoring_engine.orchestration import _frame_dispatcher as fd_mod
from proctoring_engine.orchestration._frame_dispatcher import (
    FrameDispatcher,
    FrameDispatcherConfig,
)
from proctoring_engine.websocket.client import TelemetryHeavyFrame
from proctoring_engine.websocket.server import TelemetryEventBuffer

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_artifact(
    tmp_path: Path, payload: bytes, *, rel: str = "m.bin"
) -> ModelArtifact:
    return ModelArtifact(
        name="test_model",
        env_var="TEST_MODEL_PATH",
        env_path=f"/models/{rel}",
        relative_file=rel,
        url="https://example.invalid/m.bin",
        sha256=hashlib.sha256(payload).hexdigest(),
        expected_bytes=len(payload),
    )


def test_verify_model_artifacts_checks_presence_and_sha256(tmp_path: Path) -> None:
    payload = b"valid-model-weights"
    artifact = _make_artifact(tmp_path, payload, rel="sub/m.bin")

    # Missing file
    with pytest.raises(ValueError, match="missing file"):
        verify_model_artifacts(tmp_path, artifacts=[artifact])

    # Present with wrong bytes (size mismatch caught before hashing)
    target = tmp_path / artifact.relative_file
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="size mismatch"):
        verify_model_artifacts(tmp_path, artifacts=[artifact])

    # Present with matching size but wrong bytes (SHA-256 mismatch)
    target.write_bytes(b"X" * len(payload))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_model_artifacts(tmp_path, artifacts=[artifact])

    # Existence-only check passes when SHA-256 skipped
    assert verify_model_artifacts(tmp_path, artifacts=[artifact], check_sha256=False) == [
        target
    ]

    # Correct bytes pass full verification
    target.write_bytes(payload)
    assert compute_file_sha256(target) == artifact.sha256
    assert verify_model_artifacts(tmp_path, artifacts=[artifact]) == [target]


def test_fetch_model_artifacts_verifies_hash_and_cleans_up_on_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"hello-weights"
    artifact = _make_artifact(tmp_path, payload)

    class _FakeResp(io.BytesIO):
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    # Bad bytes -> raises and removes temp file
    monkeypatch.setattr(
        "urllib.request.urlopen", lambda req, timeout=60: _FakeResp(b"tampered")
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        fetch_model_artifacts(tmp_path, artifacts=[artifact])
    assert not (tmp_path / artifact.relative_file).exists()
    assert not (tmp_path / f".{artifact.relative_file}.tmp").exists()

    # Good bytes -> writes target atomically
    calls = [0]

    def _good_open(req, timeout=60):
        calls[0] += 1
        return _FakeResp(payload)

    monkeypatch.setattr("urllib.request.urlopen", _good_open)
    fetched = fetch_model_artifacts(tmp_path, artifacts=[artifact])
    assert fetched == [tmp_path / artifact.relative_file]
    assert calls[0] == 1

    # Re-running reuses verified local file without refetching
    assert fetch_model_artifacts(tmp_path, artifacts=[artifact]) == fetched
    assert calls[0] == 1


def test_model_manifest_aligns_with_k8s_configmap_and_dockerfile() -> None:
    cm = yaml.safe_load((REPO_ROOT / "k8s" / "01-configmap.yaml").read_text("utf-8"))
    cm_data = cm["data"]
    dockerfile = (REPO_ROOT / "Dockerfile").read_text("utf-8")

    assert len(MODEL_ARTIFACTS) == 4
    for artifact in MODEL_ARTIFACTS:
        assert cm_data[artifact.env_var] == artifact.env_path
        assert f"{artifact.env_var}={artifact.env_path}" in dockerfile
        assert artifact.sha256 and len(artifact.sha256) == 64

    assert "model-fetcher" in dockerfile
    assert "ARG BAKE_ML_MODELS=true" in dockerfile
    assert "COPY --chown=proctoring:proctoring --from=model-fetcher /models /models" in dockerfile
    assert "YOLO_CONFIG_DIR=/tmp" in dockerfile
    assert "YOLO_CONFIG_DIR=/tmp/ultralytics" not in dockerfile


def test_minifasnet_manifest_matches_installed_uniface() -> None:
    uniface_const = pytest.importorskip("uniface.constants")
    entry = uniface_const.MODEL_REGISTRY[uniface_const.MiniFASNetWeights.V2]
    artifact = next(a for a in MODEL_ARTIFACTS if a.name == "minifasnet_v2")
    assert artifact.url == entry.url
    assert artifact.sha256 == entry.sha256
    # uniface looks up f"{model_name.value}.onnx" inside LIVENESS_MODEL_PATH.
    assert Path(artifact.relative_file).name == f"{uniface_const.MiniFASNetWeights.V2.value}.onnx"
    assert str(Path(artifact.env_path) / Path(artifact.relative_file).name).replace("\\", "/") == (
        f"/models/{artifact.relative_file}"
    )


def test_always_zero_backend_removed_and_dispatcher_skips_identity_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert not hasattr(fd_mod, "_AlwaysZeroBackend")

    def _missing_face_recognition():
        raise ImportError("No module named 'face_recognition'")

    monkeypatch.setattr(fd_mod, "FaceRecognitionBackend", _missing_face_recognition)

    policy = PolicySnapshot(
        terminate_on_second_face=True,
        second_face_confirmation_frames=3,
        gaze_min_duration_ms=800,
        gaze_window_seconds=300,
        gaze_warning_limit=3,
        gaze_termination_limit=8,
        medium_score_termination_threshold=10.0,
        medium_score_action="auto_terminate",
        liveness_check_enabled=False,
        liveness_check_action=None,
        liveness_score_threshold=0.5,
        liveness_confirmation_frames=3,
        identity_similarity_threshold=0.6,
        identity_confirmation_frames=3,
        audio_noise_floor_dbfs=-30.0,
        audio_speech_ratio_threshold=0.3,
    )
    ctx = SessionContext(
        exam_session_id=uuid.uuid4(),
        participant_id=uuid.uuid4(),
        exam_reference="exam-001",
        policy_config_id=uuid.uuid4(),
    )
    dispatcher = FrameDispatcher(
        config=FrameDispatcherConfig(
            policy_snapshot=policy,
            context=ctx,
            enrollment_embedding=None,
            head_pose_period=1,
            object_detection_period=999,
            identity_match_period=1,
            liveness_period=1,
        ),
        event_buffer=TelemetryEventBuffer(maxlen=64),
    )

    assert dispatcher._identity_backend is None
    assert dispatcher._ensure_identity_runner() is None

    # Stub landmarker + liveness runner with real typed results to confirm
    # heavy-frame dispatch skips identity matching (even when enrollment is
    # None and crop extraction returns None) without emitting a fabricated
    # identity_mismatch flag OR suppressing LIVENESS.
    fake_landmarker = MagicMock()
    fake_landmarker.run.return_value = HeadPoseGazeResult(
        modality="gaze",
        event_type="on_screen",
        confidence=ConfidenceInterval(lower=0.9, score=0.9, upper=0.9),
        off_screen=False,
    )
    dispatcher._face_landmarker = fake_landmarker
    fake_object_detector = MagicMock()
    fake_object_detector.run.return_value = []
    dispatcher._object_detector = fake_object_detector

    monkeypatch.setattr(
        fd_mod,
        "_extract_face_crop_for_identity",
        lambda frame, lr: None,
    )
    monkeypatch.setattr(
        fd_mod,
        "_extract_face_bbox_pixel_coords",
        lambda frame, lr: [0, 0, 32, 32],
    )
    fake_liveness = MagicMock()
    fake_liveness.run.return_value = LivenessResult(
        modality="liveness",
        is_real=True,
        event_type="liveness_real",
        confidence=ConfidenceInterval(lower=0.9, score=0.9, upper=0.9),
        raw_value={"model_name": "MiniFASNetV2"},
    )
    dispatcher._liveness_runner = fake_liveness

    import cv2

    ok, buf = cv2.imencode(".jpg", np.zeros((64, 64, 3), dtype=np.uint8))
    assert ok
    encoded = base64.b64encode(buf.tobytes()).decode("ascii")
    msg = TelemetryHeavyFrame(
        session_id=str(ctx.exam_session_id),
        captured_at=datetime.now(timezone.utc),
        payload={"frame": encoded, "resolution": [64, 64], "encoding": "jpeg"},
    )
    dispatcher._dispatch_heavy_frame(msg, uuid.uuid4())

    assert fake_liveness.run.called
    emitted = []
    while not dispatcher.flag_decisions.empty():
        emitted.append(dispatcher.flag_decisions.get_nowait())
    assert all(item.decision.rule_code != "identity_mismatch" for item in emitted)
