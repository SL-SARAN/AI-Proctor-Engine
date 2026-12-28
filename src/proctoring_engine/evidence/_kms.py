"""KMS envelope encryption helpers (AES-256-GCM + KMS GenerateDataKey / Decrypt).

Encrypted object format (self-contained binary prefix envelope)::

    [4B magic: b"AIPE"] [1B version: 0x01] [4B big-endian header_len]
    [header_len bytes compact UTF-8 JSON] [AES-256-GCM ciphertext + 16B tag]

Header JSON fields:
    - ``alg``: ``"AES-256-GCM"``
    - ``key_id``: concrete KMS key ID / ARN returned by ``GenerateDataKey``
    - ``edek``: base64-encoded KMS-wrapped Data Encryption Key
    - ``nonce``: base64-encoded 12-byte random GCM nonce
    - ``ctx``: ``EncryptionContext`` dict bound as AES-GCM AAD

Storing the full envelope inline makes every S3 object self-describing and
decryptable across KMS key rotations, even if S3 user metadata headers are
stripped during cross-bucket replication or local testing.
"""

from __future__ import annotations

import base64
import json
import os
import struct
from dataclasses import dataclass
from typing import Any, Final, Mapping, Protocol, runtime_checkable

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from proctoring_engine.evidence._protocol import EvidenceStoreError
from proctoring_engine.evidence._storage_key import parse_storage_key

ENVELOPE_MAGIC: Final[bytes] = b"AIPE"
ENVELOPE_VERSION: Final[int] = 1
_HEADER_PREFIX_FMT: Final[str] = ">4sBI"
_HEADER_PREFIX_LEN: Final[int] = struct.calcsize(_HEADER_PREFIX_FMT)
_DEK_LEN_BYTES: Final[int] = 32
_NONCE_LEN_BYTES: Final[int] = 12
_MAX_HEADER_BYTES: Final[int] = 64 * 1024
_ALG_NAME: Final[str] = "AES-256-GCM"


@dataclass(frozen=True, slots=True)
class GeneratedDataKey:
    """Result returned by :meth:`KmsProvider.generate_data_key`."""

    plaintext_key: bytes
    ciphertext_blob: bytes
    key_id: str


@runtime_checkable
class KmsProvider(Protocol):
    """Minimal KMS interface for envelope encryption and decryption."""

    def generate_data_key(
        self,
        *,
        key_id: str,
        encryption_context: dict[str, str],
    ) -> GeneratedDataKey: ...

    def decrypt(
        self,
        *,
        ciphertext_blob: bytes,
        encryption_context: dict[str, str],
        key_id: str | None = None,
    ) -> bytes: ...


def _zero_bytearray(buf: bytearray) -> None:
    """Best-effort in-place wipe of a mutable key buffer."""
    for i in range(len(buf)):
        buf[i] = 0


def canonical_aad(encryption_context: Mapping[str, str]) -> bytes:
    """Serialize ``encryption_context`` deterministically for AES-GCM AAD."""
    return json.dumps(
        dict(encryption_context),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key in envelope header: {k!r}")
        out[k] = v
    return out


def build_encryption_context(
    storage_key: str,
    explicit_context: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Derive KMS ``EncryptionContext`` bound to session, flag, and artifact type."""
    if explicit_context is not None:
        return {str(k): str(v) for k, v in explicit_context.items()}
    try:
        session_id, flag_id, artifact_type = parse_storage_key(storage_key)
    except ValueError:
        return {"storage_key": storage_key}
    return {
        "exam_session_id": str(session_id),
        "artifact_id": str(flag_id),
        "artifact_type": artifact_type,
    }


def is_encrypted_envelope(blob: bytes) -> bool:
    """Return ``True`` when ``blob`` starts with the versioned AIPE header."""
    return (
        len(blob) >= _HEADER_PREFIX_LEN
        and blob[:4] == ENVELOPE_MAGIC
        and blob[4] == ENVELOPE_VERSION
    )


def encrypt_envelope(
    plaintext: bytes,
    *,
    kms: KmsProvider,
    key_id: str,
    encryption_context: Mapping[str, str],
) -> tuple[bytes, str]:
    """Encrypt ``plaintext`` with a fresh KMS data key and return ``(envelope, resolved_key_id)``.

    Note: CPython ``bytes`` returned by KMS are immutable, so zeroing the
    copied ``bytearray`` buffer is best-effort hygiene.
    """
    ctx = {str(k): str(v) for k, v in encryption_context.items()}
    data_key = kms.generate_data_key(key_id=key_id, encryption_context=ctx)
    if len(data_key.plaintext_key) != _DEK_LEN_BYTES:
        raise EvidenceStoreError(
            f"KMS returned invalid DEK length {len(data_key.plaintext_key)}; expected {_DEK_LEN_BYTES}"
        )

    dek_buf = bytearray(data_key.plaintext_key)
    try:
        nonce = os.urandom(_NONCE_LEN_BYTES)
        aad = canonical_aad(ctx)
        ciphertext = AESGCM(bytes(dek_buf)).encrypt(nonce, plaintext, aad)
    finally:
        _zero_bytearray(dek_buf)

    header = {
        "alg": _ALG_NAME,
        "key_id": data_key.key_id,
        "edek": base64.b64encode(data_key.ciphertext_blob).decode("ascii"),
        "nonce": base64.b64encode(nonce).decode("ascii"),
        "ctx": ctx,
    }
    header_bytes = json.dumps(
        header,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    prefix = struct.pack(
        _HEADER_PREFIX_FMT, ENVELOPE_MAGIC, ENVELOPE_VERSION, len(header_bytes)
    )
    return prefix + header_bytes + ciphertext, data_key.key_id


def decrypt_envelope(
    blob: bytes,
    *,
    kms: KmsProvider,
    expected_context: Mapping[str, str] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Parse, authenticate, and decrypt a versioned AIPE envelope."""
    if len(blob) < _HEADER_PREFIX_LEN:
        raise EvidenceStoreError("Encrypted evidence envelope is truncated")
    magic, version, header_len = struct.unpack(
        _HEADER_PREFIX_FMT, blob[:_HEADER_PREFIX_LEN]
    )
    if magic != ENVELOPE_MAGIC:
        raise EvidenceStoreError("Evidence object is missing AIPE encryption envelope")
    if version != ENVELOPE_VERSION:
        raise EvidenceStoreError(
            f"Unsupported evidence envelope version: {version}"
        )
    if header_len <= 0 or header_len > _MAX_HEADER_BYTES:
        raise EvidenceStoreError(
            f"Invalid encrypted envelope header length: {header_len}"
        )
    header_end = _HEADER_PREFIX_LEN + header_len
    if header_end >= len(blob):
        raise EvidenceStoreError("Encrypted evidence envelope header exceeds blob length")

    try:
        header = json.loads(
            blob[_HEADER_PREFIX_LEN:header_end].decode("utf-8"),
            object_pairs_hook=_reject_duplicate_json_keys,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise EvidenceStoreError(f"Corrupt encrypted envelope header: {exc}") from exc

    if not isinstance(header, dict):
        raise EvidenceStoreError("Encrypted envelope header must be a JSON object")
    if header.get("alg") != _ALG_NAME:
        raise EvidenceStoreError(f"Unsupported envelope algorithm: {header.get('alg')!r}")

    ctx = header.get("ctx")
    if not isinstance(ctx, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in ctx.items()
    ):
        raise EvidenceStoreError("Encrypted envelope context must be a string mapping")

    if expected_context is not None:
        normalized_expected = {str(k): str(v) for k, v in expected_context.items()}
        if ctx != normalized_expected:
            raise EvidenceStoreError(
                "Encrypted envelope context mismatch; refusing cross-session/artifact decrypt"
            )

    raw_edek = header.get("edek")
    raw_nonce = header.get("nonce")
    raw_key_id = header.get("key_id")
    if not isinstance(raw_edek, str) or not raw_edek:
        raise EvidenceStoreError("Encrypted envelope header missing valid 'edek'")
    if not isinstance(raw_nonce, str) or not raw_nonce:
        raise EvidenceStoreError("Encrypted envelope header missing valid 'nonce'")
    if not isinstance(raw_key_id, str) or not raw_key_id:
        raise EvidenceStoreError("Encrypted envelope header missing valid 'key_id'")

    try:
        wrapped_dek = base64.b64decode(raw_edek, validate=True)
        nonce = base64.b64decode(raw_nonce, validate=True)
    except Exception as exc:
        raise EvidenceStoreError(f"Invalid base64 field in envelope header: {exc}") from exc

    if not wrapped_dek:
        raise EvidenceStoreError("Encrypted envelope 'edek' must be non-empty")
    if len(nonce) != _NONCE_LEN_BYTES:
        raise EvidenceStoreError(f"Invalid GCM nonce length: {len(nonce)}")

    plaintext_dek = kms.decrypt(
        ciphertext_blob=wrapped_dek,
        encryption_context=ctx,
        key_id=raw_key_id,
    )
    if len(plaintext_dek) != _DEK_LEN_BYTES:
        raise EvidenceStoreError(
            f"KMS returned invalid DEK length {len(plaintext_dek)}; expected {_DEK_LEN_BYTES}"
        )

    dek_buf = bytearray(plaintext_dek)
    try:
        aad = canonical_aad(ctx)
        ciphertext = blob[header_end:]
        plaintext = AESGCM(bytes(dek_buf)).decrypt(nonce, ciphertext, aad)
    except InvalidTag as exc:
        raise EvidenceStoreError(
            "Evidence ciphertext authentication failed (tampered blob or AAD mismatch)"
        ) from exc
    finally:
        _zero_bytearray(dek_buf)

    return plaintext, header


class Boto3KmsProvider:
    """AWS KMS / LocalStack-compatible KMS provider backed by ``boto3``."""

    def __init__(
        self,
        *,
        region_name: str | None = None,
        endpoint_url: str | None = None,
        connect_timeout_seconds: float = 5.0,
        read_timeout_seconds: float = 30.0,
    ) -> None:
        config = Config(
            connect_timeout=connect_timeout_seconds,
            read_timeout=read_timeout_seconds,
            retries={"max_attempts": 3, "mode": "standard"},
        )
        kwargs: dict[str, Any] = {"config": config}
        if region_name:
            kwargs["region_name"] = region_name
        if endpoint_url:
            kwargs["endpoint_url"] = endpoint_url
        self._client: Any = boto3.client("kms", **kwargs)

    def generate_data_key(
        self,
        *,
        key_id: str,
        encryption_context: dict[str, str],
    ) -> GeneratedDataKey:
        try:
            resp = self._client.generate_data_key(
                KeyId=key_id,
                KeySpec="AES_256",
                EncryptionContext=encryption_context,
            )
            return GeneratedDataKey(
                plaintext_key=bytes(resp["Plaintext"]),
                ciphertext_blob=bytes(resp["CiphertextBlob"]),
                key_id=str(resp.get("KeyId") or key_id),
            )
        except (ClientError, BotoCoreError, KeyError) as exc:
            raise EvidenceStoreError(f"KMS GenerateDataKey failed: {exc}") from exc

    def decrypt(
        self,
        *,
        ciphertext_blob: bytes,
        encryption_context: dict[str, str],
        key_id: str | None = None,
    ) -> bytes:
        # Omit KeyId on symmetric Decrypt so KMS resolves the exact key version
        # embedded inside CiphertextBlob across key/alias rotations.
        try:
            resp = self._client.decrypt(
                CiphertextBlob=ciphertext_blob,
                EncryptionContext=encryption_context,
            )
            return bytes(resp["Plaintext"])
        except (ClientError, BotoCoreError, KeyError) as exc:
            raise EvidenceStoreError(f"KMS Decrypt failed: {exc}") from exc

    def close(self) -> None:
        close = getattr(self._client, "close", None)
        if callable(close):
            close()


class LocalDeterministicKmsProvider:
    """In-memory KMS double for local development and unit tests ONLY.

    Supports multiple key versions (``keys`` mapping + ``active_key_id``) to
    test seamless decryption after KMS key rotation. Refused by
    ``S3EvidenceStore`` in ``staging`` / ``prod`` / ``production``.
    """

    def __init__(
        self,
        *,
        master_key: bytes | None = None,
        key_id: str = "local-dev-kms-v1",
    ) -> None:
        key = master_key if master_key is not None else os.urandom(_DEK_LEN_BYTES)
        if len(key) != _DEK_LEN_BYTES:
            raise ValueError(f"master_key must be {_DEK_LEN_BYTES} bytes")
        self._keys: dict[str, bytes] = {key_id: key}
        self._active_key_id: str = key_id

    @property
    def active_key_id(self) -> str:
        return self._active_key_id

    def rotate_key(self, new_key_id: str, new_master_key: bytes | None = None) -> None:
        """Add and activate a new master key while retaining old keys for decrypt."""
        key = new_master_key if new_master_key is not None else os.urandom(_DEK_LEN_BYTES)
        if len(key) != _DEK_LEN_BYTES:
            raise ValueError(f"new_master_key must be {_DEK_LEN_BYTES} bytes")
        self._keys[new_key_id] = key
        self._active_key_id = new_key_id

    def generate_data_key(
        self,
        *,
        key_id: str,
        encryption_context: dict[str, str],
    ) -> GeneratedDataKey:
        # Always encrypt with the currently active key version so rotating a
        # stable alias or default key ID immediately wraps new DEKs under the
        # rotated key while historical blobs retain their old key ID for decrypt.
        resolved_id = self._active_key_id
        kek = self._keys[resolved_id]
        plaintext_dek = os.urandom(_DEK_LEN_BYTES)
        nonce = os.urandom(_NONCE_LEN_BYTES)
        aad = canonical_aad(encryption_context)
        wrapped = AESGCM(kek).encrypt(nonce, plaintext_dek, aad)
        envelope = json.dumps(
            {
                "k": resolved_id,
                "n": base64.b64encode(nonce).decode("ascii"),
                "c": base64.b64encode(wrapped).decode("ascii"),
            },
            separators=(",", ":"),
        ).encode("utf-8")
        return GeneratedDataKey(
            plaintext_key=plaintext_dek,
            ciphertext_blob=envelope,
            key_id=resolved_id,
        )

    def decrypt(
        self,
        *,
        ciphertext_blob: bytes,
        encryption_context: dict[str, str],
        key_id: str | None = None,
    ) -> bytes:
        try:
            payload = json.loads(ciphertext_blob.decode("utf-8"))
            kek_id = payload["k"]
            kek = self._keys[kek_id]
            nonce = base64.b64decode(payload["n"], validate=True)
            wrapped = base64.b64decode(payload["c"], validate=True)
            return AESGCM(kek).decrypt(nonce, wrapped, canonical_aad(encryption_context))
        except Exception as exc:
            raise EvidenceStoreError(f"Local KMS decrypt failed: {exc}") from exc

    def close(self) -> None:
        return None
