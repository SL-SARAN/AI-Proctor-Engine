"""Tests for KMS envelope encryption (AES-256-GCM + GenerateDataKey/Decrypt)."""

from __future__ import annotations

import io
import json
import struct
import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from proctoring_engine.api import app as fastapi_app
from proctoring_engine.evidence import (
    Boto3KmsProvider,
    ENVELOPE_MAGIC,
    ENVELOPE_VERSION,
    EvidenceStoreError,
    EvidenceStoreSettings,
    LocalDeterministicKmsProvider,
    S3EvidenceStore,
    SealEvidenceRequest,
    build_encryption_context,
    build_storage_key,
    compute_sha256,
    decrypt_envelope,
    encrypt_envelope,
    get_evidence_store_settings,
    is_encrypted_envelope,
    seal_evidence,
)
from proctoring_engine.lti import reset_lti_settings
from proctoring_engine.orchestration import reset_orchestration_settings


class _FakeS3Client:
    """In-memory stand-in for boto3 S3 client capturing raw bodies + Metadata."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], dict] = {}
        self.closed = False

    def head_bucket(self, Bucket: str) -> None:
        return None

    def put_object(
        self, *, Bucket: str, Key: str, Body: bytes, Metadata: dict[str, str] | None = None
    ) -> None:
        self.objects[(Bucket, Key)] = {
            "Body": bytes(Body),
            "Metadata": dict(Metadata or {}),
        }

    def get_object(self, *, Bucket: str, Key: str) -> dict:
        if (Bucket, Key) not in self.objects:
            from botocore.exceptions import ClientError

            raise ClientError(
                {"Error": {"Code": "NoSuchKey", "Message": "Not Found"}},
                "GetObject",
            )
        rec = self.objects[(Bucket, Key)]
        return {
            "Body": io.BytesIO(rec["Body"]),
            "Metadata": dict(rec["Metadata"]),
        }

    def delete_object(self, *, Bucket: str, Key: str) -> None:
        self.objects.pop((Bucket, Key), None)

    def close(self) -> None:
        self.closed = True


def _make_encrypted_store(
    *, kms: LocalDeterministicKmsProvider, key_id: str = "local-dev-kms-v1"
) -> tuple[S3EvidenceStore, _FakeS3Client]:
    fake_s3 = _FakeS3Client()
    settings = EvidenceStoreSettings(
        endpoint_url="http://localhost:9000",
        access_key="ak",
        secret_key="sk",
        bucket="test-bucket",
        region="auto",
        kms_key_id=key_id,
    )
    with patch("proctoring_engine.evidence._s3.boto3.client", return_value=fake_s3):
        store = S3EvidenceStore(settings, kms_provider=kms)
    return store, fake_s3


def test_envelope_round_trip_header_format_and_fresh_nonce() -> None:
    kms = LocalDeterministicKmsProvider(key_id="k1")
    plaintext = b"SUPER_SECRET_EXAM_VIDEO_BYTES_12345"
    ctx = {"exam_session_id": "sess-1", "artifact_id": "flag-1"}

    env1, key1 = encrypt_envelope(
        plaintext, kms=kms, key_id="k1", encryption_context=ctx
    )
    env2, _ = encrypt_envelope(
        plaintext, kms=kms, key_id="k1", encryption_context=ctx
    )

    assert key1 == "k1"
    assert is_encrypted_envelope(env1)
    assert plaintext not in env1
    assert env1 != env2  # fresh nonce + fresh DEK per call

    magic, version, hlen = struct.unpack(">4sBI", env1[:9])
    assert magic == ENVELOPE_MAGIC
    assert version == ENVELOPE_VERSION
    header = json.loads(env1[9 : 9 + hlen].decode("utf-8"))
    assert header["alg"] == "AES-256-GCM"
    assert header["key_id"] == "k1"
    assert header["ctx"] == ctx
    assert "edek" in header and "nonce" in header

    out, parsed_header = decrypt_envelope(env1, kms=kms, expected_context=ctx)
    assert out == plaintext
    assert parsed_header["key_id"] == "k1"


def test_envelope_rejects_aad_tampering_context_swap_and_bit_flip() -> None:
    kms = LocalDeterministicKmsProvider(key_id="k1")
    plaintext = b"exam-frame-payload"
    ctx_a = {"exam_session_id": "sess-A", "artifact_id": "flag-1"}
    ctx_b = {"exam_session_id": "sess-B", "artifact_id": "flag-1"}

    env, _ = encrypt_envelope(
        plaintext, kms=kms, key_id="k1", encryption_context=ctx_a
    )

    # Wrong expected_context
    with pytest.raises(EvidenceStoreError, match="context mismatch"):
        decrypt_envelope(env, kms=kms, expected_context=ctx_b)

    # Tamper with header ctx JSON (must fail KMS/GCM authentication)
    _magic, _ver, hlen = struct.unpack(">4sBI", env[:9])
    header = json.loads(env[9 : 9 + hlen].decode("utf-8"))
    header["ctx"] = ctx_b
    tampered_header = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    tampered_blob = (
        struct.pack(">4sBI", ENVELOPE_MAGIC, ENVELOPE_VERSION, len(tampered_header))
        + tampered_header
        + env[9 + hlen :]
    )
    with pytest.raises(EvidenceStoreError):
        decrypt_envelope(tampered_blob, kms=kms, expected_context=ctx_b)

    # Flip one bit in ciphertext
    corrupted = bytearray(env)
    corrupted[-1] ^= 0x01
    with pytest.raises(EvidenceStoreError, match="authentication failed"):
        decrypt_envelope(bytes(corrupted), kms=kms, expected_context=ctx_a)


def test_envelope_decrypts_historical_blobs_after_kms_key_rotation() -> None:
    kms = LocalDeterministicKmsProvider(key_id="key-v1")
    store, _fake_s3 = _make_encrypted_store(kms=kms, key_id="alias/evidence")
    sess_id, flag_id = uuid.uuid4(), uuid.uuid4()
    now = datetime.now(timezone.utc)

    # Seal under stable alias -> records concrete key-v1.
    res_v1 = seal_evidence(
        store,
        SealEvidenceRequest(
            flag_id=flag_id,
            exam_session_id=sess_id,
            artifact_type="clip",
            media_type="video/webm",
            blob=b"old-footage",
            capture_started_at=now,
            capture_ended_at=now + timedelta(seconds=5),
            retention_expires_at=now + timedelta(days=30),
        ),
    )
    assert res_v1.encryption_key_reference == "key-v1"

    # Rotate underlying key while keeping the SAME alias configured on the store.
    kms.rotate_key("key-v2")
    flag_id_2 = uuid.uuid4()
    res_v2 = seal_evidence(
        store,
        SealEvidenceRequest(
            flag_id=flag_id_2,
            exam_session_id=sess_id,
            artifact_type="clip",
            media_type="video/webm",
            blob=b"new-footage",
            capture_started_at=now,
            capture_ended_at=now + timedelta(seconds=5),
            retention_expires_at=now + timedelta(days=30),
        ),
    )
    assert res_v2.encryption_key_reference == "key-v2"

    # Historical blob still decrypts cleanly after rotation.
    assert store.download(res_v1.storage_key) == b"old-footage"
    assert store.download(res_v2.storage_key) == b"new-footage"


def test_envelope_edge_cases_empty_plaintext_bad_headers_and_bad_dek() -> None:
    kms = LocalDeterministicKmsProvider(key_id="k1")
    ctx = {"exam_session_id": "s1", "artifact_id": "f1", "artifact_type": "frame"}

    # Empty plaintext round-trip.
    env_empty, _ = encrypt_envelope(b"", kms=kms, key_id="k1", encryption_context=ctx)
    assert decrypt_envelope(env_empty, kms=kms, expected_context=ctx)[0] == b""

    # Non-standard storage key falls back cleanly to storage_key context.
    assert build_encryption_context("custom/path.bin") == {"storage_key": "custom/path.bin"}

    # Truncated, legacy plaintext, bad version, bad header len, duplicate JSON key.
    with pytest.raises(EvidenceStoreError, match="truncated"):
        decrypt_envelope(b"AIPE", kms=kms)
    with pytest.raises(EvidenceStoreError, match="missing AIPE"):
        decrypt_envelope(b"PLAINTEXT_NOT_ENCRYPTED", kms=kms)
    with pytest.raises(EvidenceStoreError, match="Unsupported evidence envelope version"):
        decrypt_envelope(struct.pack(">4sBI", ENVELOPE_MAGIC, 99, 2) + b"{}x", kms=kms)
    with pytest.raises(EvidenceStoreError, match="Invalid encrypted envelope header length"):
        decrypt_envelope(struct.pack(">4sBI", ENVELOPE_MAGIC, ENVELOPE_VERSION, 0) + b"x", kms=kms)
    dup_hdr = b'{"alg":"AES-256-GCM","alg":"AES-256-GCM"}'
    with pytest.raises(EvidenceStoreError, match="Duplicate JSON key"):
        decrypt_envelope(
            struct.pack(">4sBI", ENVELOPE_MAGIC, ENVELOPE_VERSION, len(dup_hdr))
            + dup_hdr
            + b"\x00" * 16,
            kms=kms,
        )

    # Wrong DEK length on encrypt and decrypt.
    bad_kms = MagicMock()
    bad_kms.generate_data_key.return_value = MagicMock(
        plaintext_key=b"short", ciphertext_blob=b"edek", key_id="k1"
    )
    with pytest.raises(EvidenceStoreError, match="invalid DEK length"):
        encrypt_envelope(b"abc", kms=bad_kms, key_id="k1", encryption_context=ctx)
    bad_kms.decrypt.return_value = b"short"
    with pytest.raises(EvidenceStoreError, match="invalid DEK length"):
        decrypt_envelope(env_empty, kms=bad_kms, expected_context=ctx)


def test_s3_store_seal_preserves_plaintext_sha256_and_blocks_cross_key_swap() -> None:
    kms = LocalDeterministicKmsProvider(key_id="local-dev-kms-v1")
    store, fake_s3 = _make_encrypted_store(kms=kms)
    sess_a, sess_b = uuid.uuid4(), uuid.uuid4()
    flag_a, flag_b = uuid.uuid4(), uuid.uuid4()
    plaintext = b"SENSITIVE_PROCTORING_CLIP_PAYLOAD"
    now = datetime.now(timezone.utc)

    req = SealEvidenceRequest(
        flag_id=flag_a,
        exam_session_id=sess_a,
        artifact_type="clip",
        media_type="video/webm",
        blob=plaintext,
        capture_started_at=now,
        capture_ended_at=now + timedelta(seconds=10),
        retention_expires_at=now + timedelta(days=30),
    )
    res = seal_evidence(store, req)
    assert res.content_sha256 == compute_sha256(plaintext)
    assert res.encryption_key_reference == "local-dev-kms-v1"

    raw_obj = fake_s3.objects[("test-bucket", res.storage_key)]
    assert plaintext not in raw_obj["Body"]
    assert is_encrypted_envelope(raw_obj["Body"])
    assert raw_obj["Metadata"]["aipe-enc-version"] == str(ENVELOPE_VERSION)
    assert raw_obj["Metadata"]["aipe-kms-key-id"] == "local-dev-kms-v1"
    assert raw_obj["Metadata"]["aipe-content-sha256"] == compute_sha256(plaintext)

    # Copy encrypted object to a different session/flag key -> decrypt must reject!
    swapped_key = build_storage_key(sess_b, flag_b, "clip")
    fake_s3.objects[("test-bucket", swapped_key)] = dict(raw_obj)
    with pytest.raises(EvidenceStoreError, match="context mismatch"):
        store.download(swapped_key)

    # Copy encrypted object to a different artifact_type on the SAME session/flag -> reject!
    swapped_type_key = build_storage_key(sess_a, flag_a, "frame")
    fake_s3.objects[("test-bucket", swapped_type_key)] = dict(raw_obj)
    with pytest.raises(EvidenceStoreError, match="context mismatch"):
        store.download(swapped_type_key)

    # Corrupt plaintext sha256 metadata -> download must reject!
    fake_s3.objects[("test-bucket", res.storage_key)]["Metadata"]["aipe-content-sha256"] = "0" * 64
    with pytest.raises(EvidenceStoreError, match="Integrity check failed"):
        store.download(res.storage_key)

    store.close()
    assert fake_s3.closed is True


def test_production_fails_closed_without_kms_or_with_local_kms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("S3_ENDPOINT_URL", "https://r2.example.invalid")
    monkeypatch.setenv("S3_ACCESS_KEY", "ak")
    monkeypatch.setenv("S3_SECRET_KEY", "sk")
    monkeypatch.setenv("S3_BUCKET", "prod-bucket")
    monkeypatch.delenv("KMS_KEY_ID", raising=False)

    for env_name in ("staging", "prod", "production"):
        monkeypatch.setenv("APP_ENV", env_name)
        monkeypatch.setenv("KMS_KEY_ID", "   ")
        with pytest.raises(ValueError, match="KMS_KEY_ID"):
            get_evidence_store_settings()

    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.delenv("KMS_KEY_ID", raising=False)
    monkeypatch.setattr("proctoring_engine.config.load_dotenv", lambda **_: False)
    monkeypatch.setattr("proctoring_engine.lti.config.load_dotenv", lambda **_: False)
    monkeypatch.setattr(
        "proctoring_engine.orchestration._settings.load_dotenv", lambda **_: False
    )
    for var in ("LTI_TOOL_CLIENT_ID", "LTI_LAUNCH_URL", "SESSION_TOKEN_SECRET", "INTERNAL_TERMINATE_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    reset_lti_settings()
    reset_orchestration_settings()

    no_kms_settings = EvidenceStoreSettings(
        endpoint_url="https://r2.example.invalid",
        access_key="ak",
        secret_key="sk",
        bucket="prod-bucket",
        kms_key_id=None,
    )
    with pytest.raises(EvidenceStoreError, match="KMS_KEY_ID"):
        S3EvidenceStore(no_kms_settings)
    with pytest.raises(EvidenceStoreError, match="KMS_KEY_ID"):
        S3EvidenceStore(no_kms_settings, kms_provider=LocalDeterministicKmsProvider())

    prod_kms_settings = EvidenceStoreSettings(
        endpoint_url="https://r2.example.invalid",
        access_key="ak",
        secret_key="sk",
        bucket="prod-bucket",
        kms_key_id="alias/prod",
    )
    with pytest.raises(EvidenceStoreError, match="LocalDeterministicKmsProvider"):
        S3EvidenceStore(prod_kms_settings, kms_provider=LocalDeterministicKmsProvider())

    # api.py lifespan must NOT silently fall back to InMemoryEvidenceStore in prod.
    monkeypatch.setenv("USE_HARDCODED_POLICY", "false")
    try:
        with pytest.raises(ValueError, match="KMS_KEY_ID"):
            with TestClient(fastapi_app):
                pass
    finally:
        reset_lti_settings()
        reset_orchestration_settings()


def test_api_lifespan_closes_owned_s3_evidence_store_on_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("USE_HARDCODED_POLICY", "true")
    monkeypatch.setenv("S3_ENDPOINT_URL", "http://localhost:9000")
    monkeypatch.setenv("S3_ACCESS_KEY", "ak")
    monkeypatch.setenv("S3_SECRET_KEY", "sk")
    monkeypatch.setenv("S3_BUCKET", "dev-bucket")
    monkeypatch.delenv("KMS_KEY_ID", raising=False)
    monkeypatch.setattr("proctoring_engine.config.load_dotenv", lambda **_: False)
    monkeypatch.setattr("proctoring_engine.lti.config.load_dotenv", lambda **_: False)
    monkeypatch.setattr(
        "proctoring_engine.orchestration._settings.load_dotenv", lambda **_: False
    )
    for var in ("LTI_TOOL_CLIENT_ID", "LTI_LAUNCH_URL", "SESSION_TOKEN_SECRET", "INTERNAL_TERMINATE_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    reset_lti_settings()
    reset_orchestration_settings()

    fake_store = MagicMock()
    try:
        with patch("proctoring_engine.api.S3EvidenceStore", return_value=fake_store):
            with TestClient(fastapi_app) as client:
                assert client.get("/healthz").status_code == 200
        fake_store.close.assert_called_once()
    finally:
        reset_lti_settings()
        reset_orchestration_settings()


def test_boto3_kms_provider_calls_generate_data_key_and_decrypt() -> None:
    fake_kms = MagicMock()
    dek = b"\x11" * 32
    fake_kms.generate_data_key.return_value = {
        "Plaintext": dek,
        "CiphertextBlob": b"wrapped-blob",
        "KeyId": "arn:aws:kms:us-east-1:123456789012:key/abc",
    }
    fake_kms.decrypt.return_value = {"Plaintext": dek}

    with patch("proctoring_engine.evidence._kms.boto3.client", return_value=fake_kms):
        provider = Boto3KmsProvider(
            region_name="us-east-1", endpoint_url="http://localhost:4566"
        )

    ctx = {"exam_session_id": "s1", "artifact_id": "a1"}
    generated = provider.generate_data_key(
        key_id="alias/proctoring", encryption_context=ctx
    )
    assert generated.plaintext_key == dek
    assert generated.ciphertext_blob == b"wrapped-blob"
    assert generated.key_id.endswith("key/abc")
    fake_kms.generate_data_key.assert_called_once_with(
        KeyId="alias/proctoring",
        KeySpec="AES_256",
        EncryptionContext=ctx,
    )

    unwrapped = provider.decrypt(
        ciphertext_blob=b"wrapped-blob",
        encryption_context=ctx,
        key_id=generated.key_id,
    )
    assert unwrapped == dek
    fake_kms.decrypt.assert_called_once_with(
        CiphertextBlob=b"wrapped-blob",
        EncryptionContext=ctx,
    )

    from botocore.exceptions import ClientError

    fake_kms.generate_data_key.side_effect = ClientError(
        {"Error": {"Code": "AccessDeniedException", "Message": "denied"}},
        "GenerateDataKey",
    )
    with pytest.raises(EvidenceStoreError, match="KMS GenerateDataKey failed"):
        provider.generate_data_key(key_id="alias/proctoring", encryption_context=ctx)

    fake_kms.decrypt.side_effect = ClientError(
        {"Error": {"Code": "InvalidCiphertextException", "Message": "bad"}},
        "Decrypt",
    )
    with pytest.raises(EvidenceStoreError, match="KMS Decrypt failed"):
        provider.decrypt(ciphertext_blob=b"bad", encryption_context=ctx)

    provider.close()
    fake_kms.close.assert_called_once()
