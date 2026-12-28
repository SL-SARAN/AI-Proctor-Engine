"""Pinned manifest, downloader, and verifier for server-side ML model artifacts.

This module intentionally uses **only the Python standard library** so it can
be executed directly inside the minimal ``python:3.11-slim`` Docker
``model-fetcher`` stage without installing application dependencies.

CLI usage::

    python -m proctoring_engine.inference.model_manifest fetch --dest /models
    python -m proctoring_engine.inference.model_manifest verify --dest /models
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Sequence


@dataclass(frozen=True, slots=True)
class ModelArtifact:
    """Single pinned ML model weight file expected at runtime."""

    name: str
    env_var: str
    env_path: str
    relative_file: str
    url: str
    sha256: str
    expected_bytes: int


# Single source of truth for the 4 model artifacts configured in Dockerfile
# and k8s/01-configmap.yaml.
#
# Note on MiniFASNetV2:
#   uniface.model_store.verify_model_weights() computes the local filename as
#   f"{MiniFASNetWeights.V2.value}{ext}" -> "minifasnet_v2.onnx" inside the
#   directory configured by LIVENESS_MODEL_PATH (NOT "MiniFASNetV2.onnx").
MODEL_ARTIFACTS: Final[tuple[ModelArtifact, ...]] = (
    ModelArtifact(
        name="mediapipe_face_detector",
        env_var="MP_FACE_DETECTOR_BUNDLE",
        env_path="/models/blaze_face_short_range.tflite",
        relative_file="blaze_face_short_range.tflite",
        url=(
            "https://storage.googleapis.com/mediapipe-models/face_detector/"
            "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
        ),
        sha256="b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f",
        expected_bytes=229746,
    ),
    ModelArtifact(
        name="mediapipe_face_landmarker",
        env_var="MP_FACE_LANDMARKER_BUNDLE",
        env_path="/models/face_landmarker.task",
        relative_file="face_landmarker.task",
        url=(
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
            "face_landmarker/float16/1/face_landmarker.task"
        ),
        sha256="64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
        expected_bytes=3758596,
    ),
    ModelArtifact(
        name="yolov8n",
        env_var="YOLO_WEIGHTS_PATH",
        env_path="/models/yolov8n.pt",
        relative_file="yolov8n.pt",
        url=(
            "https://github.com/ultralytics/assets/releases/download/"
            "v8.3.0/yolov8n.pt"
        ),
        sha256="f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36",
        expected_bytes=6549796,
    ),
    ModelArtifact(
        name="minifasnet_v2",
        env_var="LIVENESS_MODEL_PATH",
        env_path="/models/minifasnet",
        relative_file="minifasnet/minifasnet_v2.onnx",
        url=(
            "https://github.com/yakhyo/face-anti-spoofing/releases/download/"
            "weights/MiniFASNetV2.onnx"
        ),
        sha256="b32929adc2d9c34b9486f8c4c7bc97c1b69bc0ea9befefc380e4faae4e463907",
        expected_bytes=1743581,
    ),
)


def compute_file_sha256(path: Path) -> str:
    """Return lowercase hex SHA-256 digest of ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_model_artifacts(
    dest_dir: Path | str = "/models",
    *,
    artifacts: Sequence[ModelArtifact] = MODEL_ARTIFACTS,
    check_sha256: bool = True,
) -> list[Path]:
    """Verify every required model artifact exists (and matches SHA-256).

    Returns the list of verified file paths, or raises ``FileNotFoundError``
    / ``ValueError`` naming every missing or corrupted artifact.
    """
    base = Path(dest_dir)
    verified: list[Path] = []
    errors: list[str] = []

    for artifact in artifacts:
        target = base / artifact.relative_file
        if not target.is_file():
            errors.append(
                f"{artifact.name} ({artifact.env_var}): missing file {target}"
            )
            continue
        if check_sha256:
            actual_size = target.stat().st_size
            if actual_size != artifact.expected_bytes:
                errors.append(
                    f"{artifact.name} ({artifact.env_var}): size mismatch at "
                    f"{target} (expected {artifact.expected_bytes} bytes, got {actual_size})"
                )
                continue
            actual = compute_file_sha256(target)
            if actual != artifact.sha256:
                errors.append(
                    f"{artifact.name} ({artifact.env_var}): SHA-256 mismatch at "
                    f"{target} (expected {artifact.sha256}, got {actual})"
                )
                continue
        verified.append(target)

    if errors:
        raise ValueError("Model artifact verification failed:\n- " + "\n- ".join(errors))
    return verified


def fetch_model_artifacts(
    dest_dir: Path | str = "/models",
    *,
    artifacts: Sequence[ModelArtifact] = MODEL_ARTIFACTS,
    timeout_seconds: float = 60.0,
) -> list[Path]:
    """Download every model artifact into ``dest_dir`` and verify SHA-256.

    Reuses an existing file if its SHA-256 already matches; writes atomically
    via a temporary sibling file before renaming into place.
    """
    base = Path(dest_dir)
    base.mkdir(parents=True, exist_ok=True)
    fetched: list[Path] = []

    for artifact in artifacts:
        target = base / artifact.relative_file
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file() and compute_file_sha256(target) == artifact.sha256:
            fetched.append(target)
            continue

        tmp_path = target.with_name(f".{target.name}.tmp")
        try:
            req = urllib.request.Request(
                artifact.url,
                headers={"User-Agent": "ai-proctoring-engine-model-fetcher/1.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                if resp.status != 200:
                    raise RuntimeError(
                        f"HTTP {resp.status} downloading {artifact.url}"
                    )
                digest = hashlib.sha256()
                with tmp_path.open("wb") as out:
                    for chunk in iter(lambda: resp.read(1024 * 1024), b""):
                        out.write(chunk)
                        digest.update(chunk)
            actual = digest.hexdigest()
            if actual != artifact.sha256:
                raise ValueError(
                    f"SHA-256 mismatch for {artifact.name}: "
                    f"expected {artifact.sha256}, got {actual}"
                )
            os.chmod(tmp_path, 0o444)
            os.replace(tmp_path, target)
            fetched.append(target)
        except BaseException:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    return fetched


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch or verify pinned ML model artifacts."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for cmd in ("fetch", "verify"):
        sp = sub.add_parser(cmd)
        sp.add_argument(
            "--dest",
            default="/models",
            help="Target model directory (default: /models).",
        )
        if cmd == "verify":
            sp.add_argument(
                "--skip-sha256",
                action="store_true",
                help="Only verify files exist without hashing contents.",
            )

    args = parser.parse_args(argv)
    if args.command == "fetch":
        paths = fetch_model_artifacts(args.dest)
        for p in paths:
            print(f"FETCHED {p}")
        return 0

    paths = verify_model_artifacts(args.dest, check_sha256=not args.skip_sha256)
    for p in paths:
        print(f"VERIFIED {p}")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
