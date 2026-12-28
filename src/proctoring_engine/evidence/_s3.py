"""S3-compatible evidence store implementation.

Uses ``boto3`` to talk to any S3-compatible backend:
- Cloudflare R2 in production (zero egress fees).
- MinIO in local development (docker-compose).

The implementation is deliberately simple: no multipart uploads,
no presigned URLs, no ACLs. Evidence blobs are small (10–15s video
clips), so a single PUT is sufficient. The bucket is created on
first use if it does not exist.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Mapping

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from proctoring_engine.config import is_non_dev_env
from proctoring_engine.evidence._checksum import compute_sha256
from proctoring_engine.evidence._kms import (
    Boto3KmsProvider,
    ENVELOPE_VERSION,
    KmsProvider,
    LocalDeterministicKmsProvider,
    build_encryption_context,
    decrypt_envelope,
    encrypt_envelope,
)
from proctoring_engine.evidence._protocol import (
    EvidenceNotFoundError,
    EvidenceStore,
    EvidenceStoreError,
)
from proctoring_engine.evidence._settings import EvidenceStoreSettings

logger = logging.getLogger(__name__)


class S3EvidenceStore:
    """S3-compatible evidence blob storage.

    This class is the production implementation of the :class:`EvidenceStore`
    protocol. It connects to the endpoint specified in ``settings``,
    creates the bucket if necessary, and provides upload/download/delete
    operations.

    The class is not thread-safe; create one instance per worker process.

    Attributes
    ----------
    settings:
        The evidence store configuration.
    bucket:
        The bucket name (from settings).
    """

    def __init__(
        self,
        settings: EvidenceStoreSettings,
        *,
        kms_provider: KmsProvider | None = None,
    ) -> None:
        self._settings = settings
        self._bucket = settings.bucket
        app_env = os.environ.get("APP_ENV", "development")

        if is_non_dev_env(app_env):
            if not settings.kms_key_id:
                raise EvidenceStoreError(
                    f"KMS_KEY_ID is required when APP_ENV={app_env!r}; "
                    "refusing unencrypted S3EvidenceStore."
                )
            if isinstance(kms_provider, LocalDeterministicKmsProvider):
                raise EvidenceStoreError(
                    f"LocalDeterministicKmsProvider is forbidden when APP_ENV={app_env!r}."
                )

        if kms_provider is not None:
            if not settings.kms_key_id:
                raise EvidenceStoreError(
                    "settings.kms_key_id must be set when kms_provider is supplied."
                )
            self._kms_provider: KmsProvider | None = kms_provider
        elif settings.kms_key_id:
            self._kms_provider = Boto3KmsProvider(
                region_name=settings.kms_region,
                endpoint_url=settings.kms_endpoint_url,
                connect_timeout_seconds=settings.connect_timeout_seconds,
                read_timeout_seconds=settings.read_timeout_seconds,
            )
        else:
            logger.warning(
                "KMS_KEY_ID is unset in APP_ENV=%r; S3EvidenceStore is running "
                "without envelope encryption (dev/test only).",
                app_env,
            )
            self._kms_provider = None

        # Build the boto3 client with the provided settings.
        # R2 and MinIO both use path-style addressing (not virtual-host style).
        config = Config(
            connect_timeout=settings.connect_timeout_seconds,
            read_timeout=settings.read_timeout_seconds,
            retries={"max_attempts": 3, "mode": "standard"},
        )

        self._client: Any = None
        try:
            self._client = boto3.client(
                "s3",
                endpoint_url=settings.endpoint_url,
                aws_access_key_id=settings.access_key,
                aws_secret_access_key=settings.secret_key,
                region_name=settings.region,
                config=config,
            )
            # Ensure the bucket exists (create-on-first-use).
            self._ensure_bucket_exists()
        except Exception:
            self.close()
            raise

    @property
    def settings(self) -> EvidenceStoreSettings:
        return self._settings

    @property
    def bucket(self) -> str:
        return self._bucket

    @property
    def encryption_key_reference(self) -> str | None:
        return self._settings.kms_key_id if self._kms_provider is not None else None

    def _ensure_bucket_exists(self) -> None:
        """Create the evidence bucket if it does not exist.

        Called once at construction. Safe to call multiple times —
        the ``HeadBucket`` check is cheap.

        Raises
        ------
        EvidenceStoreError
            If the bucket check or creation fails.
        """
        try:
            self._client.head_bucket(Bucket=self._bucket)
            logger.debug("Evidence bucket %s exists", self._bucket)
        except ClientError as exc:
            error_code = exc.response.get("Error", {}).get("Code", "")
            if error_code == "404":
                # Bucket does not exist; create it.
                try:
                    self._client.create_bucket(Bucket=self._bucket)
                    logger.info("Created evidence bucket %s", self._bucket)
                except (ClientError, BotoCoreError) as create_exc:
                    raise EvidenceStoreError(
                        f"Failed to create bucket {self._bucket}: {create_exc}"
                    ) from create_exc
            else:
                raise EvidenceStoreError(
                    f"Failed to check bucket {self._bucket}: {exc}"
                ) from exc
        except BotoCoreError as exc:
            raise EvidenceStoreError(
                f"Failed to check bucket {self._bucket}: {exc}"
            ) from exc

    def upload(
        self,
        key: str,
        data: bytes,
        *,
        encryption_context: Mapping[str, str] | None = None,
    ) -> None:
        """Upload a blob to S3 (envelope-encrypted via KMS when configured).

        The SHA-256 integrity metadata (``x-amz-meta-aipe-content-sha256``) is
        computed over the **unencrypted** payload bytes before encryption.
        """
        self.upload_with_key_id(key, data, encryption_context=encryption_context)

    def upload_with_key_id(
        self,
        key: str,
        data: bytes,
        *,
        encryption_context: Mapping[str, str] | None = None,
    ) -> str | None:
        """Upload ``data`` and return the concrete KMS key ID used (or ``None``)."""
        plaintext_sha256 = compute_sha256(data)
        metadata = {"aipe-content-sha256": plaintext_sha256}
        body = data
        resolved_key_id: str | None = None

        if self._kms_provider is not None:
            assert self._settings.kms_key_id is not None
            ctx = build_encryption_context(key, encryption_context)
            body, resolved_key_id = encrypt_envelope(
                data,
                kms=self._kms_provider,
                key_id=self._settings.kms_key_id,
                encryption_context=ctx,
            )
            metadata["aipe-enc-version"] = str(ENVELOPE_VERSION)
            metadata["aipe-kms-key-id"] = resolved_key_id

        try:
            self._client.put_object(
                Bucket=self._bucket,
                Key=key,
                Body=body,
                Metadata=metadata,
            )
            logger.debug("Uploaded %d bytes to %s", len(body), key)
        except (ClientError, BotoCoreError) as exc:
            raise EvidenceStoreError(f"Failed to upload {key}: {exc}") from exc
        return resolved_key_id

    def download(
        self,
        key: str,
        *,
        encryption_context: Mapping[str, str] | None = None,
    ) -> bytes:
        """Download and (when KMS is enabled) decrypt a blob from S3."""
        try:
            response = self._client.get_object(Bucket=self._bucket, Key=key)
            body = response["Body"].read()
            metadata = response.get("Metadata") or {}
            logger.debug("Downloaded %d bytes from %s", len(body), key)
        except ClientError as exc:
            error_code = exc.response.get("Error", {}).get("Code", "")
            if error_code in ("NoSuchKey", "404"):
                raise EvidenceNotFoundError(f"No object at key {key}") from exc
            raise EvidenceStoreError(f"Failed to download {key}: {exc}") from exc
        except BotoCoreError as exc:
            raise EvidenceStoreError(f"Failed to download {key}: {exc}") from exc

        if self._kms_provider is not None:
            expected_ctx = build_encryption_context(key, encryption_context)
            plaintext, _header = decrypt_envelope(
                body,
                kms=self._kms_provider,
                expected_context=expected_ctx,
            )
        else:
            plaintext = body

        expected_sha = metadata.get("aipe-content-sha256")
        if expected_sha:
            actual_sha = compute_sha256(plaintext)
            if actual_sha != expected_sha:
                raise EvidenceStoreError(
                    f"Integrity check failed for {key}: expected sha256 "
                    f"{expected_sha}, got {actual_sha}"
                )
        return plaintext

    def delete(self, key: str) -> None:
        """Delete a blob from S3.

        Idempotent: deleting a non-existent key succeeds silently.

        Parameters
        ----------
        key:
            The storage key.

        Raises
        ------
        EvidenceStoreError
            If the delete fails.
        """
        try:
            self._client.delete_object(Bucket=self._bucket, Key=key)
            logger.debug("Deleted %s", key)
        except (ClientError, BotoCoreError) as exc:
            raise EvidenceStoreError(f"Failed to delete {key}: {exc}") from exc

    def exists(self, key: str) -> bool:
        """Check whether a blob exists at the given key.

        Parameters
        ----------
        key:
            The storage key.

        Returns
        -------
        bool
            ``True`` if the object exists, ``False`` otherwise.
        """
        try:
            self._client.head_object(Bucket=self._bucket, Key=key)
            return True
        except ClientError as exc:
            error_code = exc.response.get("Error", {}).get("Code", "")
            if error_code == "404":
                return False
            raise EvidenceStoreError(f"Failed to check {key}: {exc}") from exc
        except BotoCoreError as exc:
            raise EvidenceStoreError(f"Failed to check {key}: {exc}") from exc

    def compute_checksum(self, key: str) -> str:
        """Compute the SHA-256 checksum of a blob.

        Downloads the blob and computes the checksum locally. This is
        the simplest approach and is acceptable for small blobs. For
        larger objects, S3 server-side checksums could be used instead.

        Parameters
        ----------
        key:
            The storage key.

        Returns
        -------
        str
            Lowercase hex-encoded SHA-256 digest.

        Raises
        ------
        EvidenceNotFoundError
            If the object does not exist.
        EvidenceStoreError
            If the checksum computation fails.
        """
        data = self.download(key)
        return compute_sha256(data)

    def close(self) -> None:
        """Close underlying boto3 S3 and KMS client HTTP connections."""
        close_s3 = getattr(self._client, "close", None)
        if callable(close_s3):
            try:
                close_s3()
            except Exception:
                logger.exception("Failed closing S3 client.")
        kms = getattr(self, "_kms_provider", None)
        close_kms = getattr(kms, "close", None)
        if callable(close_kms):
            try:
                close_kms()
            except Exception:
                logger.exception("Failed closing KMS client.")


class InMemoryEvidenceStore:
    """In-memory evidence store for unit testing.

    Implements the :class:`EvidenceStore` protocol without any external
    dependencies. Stores blobs in a plain ``dict``. Not suitable for
    production use — data is lost when the process exits.

    Thread-safe via a ``threading.Lock``.
    """

    def __init__(self) -> None:
        import threading

        self._lock = threading.Lock()
        self._blobs: dict[str, bytes] = {}

    def upload(self, key: str, data: bytes) -> None:
        with self._lock:
            self._blobs[key] = data

    def download(self, key: str) -> bytes:
        with self._lock:
            if key not in self._blobs:
                raise EvidenceNotFoundError(f"No object at key {key}")
            return self._blobs[key]

    def delete(self, key: str) -> None:
        with self._lock:
            self._blobs.pop(key, None)

    def exists(self, key: str) -> bool:
        with self._lock:
            return key in self._blobs

    def compute_checksum(self, key: str) -> str:
        data = self.download(key)
        return compute_sha256(data)

    def list_keys(self) -> list[str]:
        """List all stored keys (test helper)."""
        with self._lock:
            return list(self._blobs.keys())

    def get_blob_count(self) -> int:
        """Return the number of stored blobs (test helper)."""
        with self._lock:
            return len(self._blobs)
