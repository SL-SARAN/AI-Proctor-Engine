"""Consistency tests for Kubernetes manifests under ``k8s/``."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pytest
import yaml

from proctoring_engine.config import assert_policy_config_safe, get_settings
from proctoring_engine.evidence import get_evidence_store_settings
from proctoring_engine.inference import (
    LIVENESS_MODEL_PATH_ENV,
    MP_FACE_DETECTOR_BUNDLE_ENV,
    MP_FACE_LANDMARKER_BUNDLE_ENV,
    YOLO_WEIGHTS_PATH_ENV,
)
from proctoring_engine.lti import get_lti_settings, reset_lti_settings
from proctoring_engine.orchestration import (
    get_orchestration_settings,
    reset_orchestration_settings,
)
from proctoring_engine.worker import WorkerConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
K8S_DIR = REPO_ROOT / "k8s"

EXPECTED_RUNTIME_ENV_VARS = frozenset(
    {
        # config.py
        "DATABASE_URL",
        "APP_ENV",
        "USE_HARDCODED_POLICY",
        "RUN_EMBEDDED_WORKERS",
        "WORKER_HEALTH_HOST",
        "WORKER_HEALTH_PORT",
        "WORKER_DRAIN_TIMEOUT_SECONDS",
        "WORKER_HEARTBEAT_STALE_SECONDS",
        "REDIS_URL",
        # lti/config.py
        "LTI_TOOL_CLIENT_ID",
        "LTI_LAUNCH_URL",
        "LTI_OIDC_DISCOVERY_URL",
        "LTI_OIDC_JWKS_URL",
        "LTI_AUDIENCE_OVERRIDE",
        "LTI_STATE_STORE_TTL_SECONDS",
        "LTI_STATE_STORE_BACKEND",
        "OIDC_HTTP_TIMEOUT_SECONDS",
        "SESSION_TOKEN_SECRET",
        "SESSION_TOKEN_TTL_SECONDS",
        "SESSION_TOKEN_ISSUER",
        "SESSION_TOKEN_AUDIENCE",
        "EXAM_CLIENT_URL",
        "ADMIN_SURFACE_URL",
        # evidence/_settings.py
        "S3_ENDPOINT_URL",
        "S3_ACCESS_KEY",
        "S3_SECRET_KEY",
        "S3_BUCKET",
        "S3_REGION",
        "S3_CONNECT_TIMEOUT_SECONDS",
        "S3_READ_TIMEOUT_SECONDS",
        "KMS_KEY_ID",
        "KMS_REGION",
        "KMS_ENDPOINT_URL",
        # orchestration/_settings.py & _state_machine.py
        "INTERNAL_TERMINATE_TOKEN",
        "ORCHESTRATION_RETENTION_DEFAULT_SECONDS",
        "LMS_CALLBACK_URL",
        "LMS_CALLBACK_BEARER_TOKEN",
        "LMS_DELIVERY_MAX_ATTEMPTS",
        # inference/*.py
        MP_FACE_DETECTOR_BUNDLE_ENV,
        MP_FACE_LANDMARKER_BUNDLE_ENV,
        YOLO_WEIGHTS_PATH_ENV,
        LIVENESS_MODEL_PATH_ENV,
    }
)


def _load_all_manifests() -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = []
    for path in sorted(K8S_DIR.glob("*.yaml")):
        for doc in yaml.safe_load_all(path.read_text(encoding="utf-8")):
            if doc is not None:
                assert isinstance(doc, dict), f"Non-mapping YAML doc in {path}"
                docs.append(doc)
    return docs


def _index_resources(
    docs: list[dict[str, Any]],
) -> dict[tuple[str, str], dict[str, Any]]:
    indexed: dict[tuple[str, str], dict[str, Any]] = {}
    for doc in docs:
        key = (doc["kind"], doc["metadata"]["name"])
        assert key not in indexed, f"Duplicate Kubernetes resource {key}"
        indexed[key] = doc
    return indexed


def _labels_match(
    selector: dict[str, Any], labels: dict[str, str]
) -> bool:
    match_labels = selector.get("matchLabels", {})
    return all(labels.get(k) == v for k, v in match_labels.items())


def _merged_config_and_secret() -> tuple[dict[str, str], dict[str, str]]:
    indexed = _index_resources(_load_all_manifests())
    cm_raw = indexed[("ConfigMap", "proctoring-engine-config")]["data"]
    secret_raw = indexed[("Secret", "proctoring-engine-secret")]["stringData"]
    for k, v in cm_raw.items():
        assert isinstance(v, str), (
            f"ConfigMap key {k!r} must be a YAML string, got {type(v).__name__}: {v!r}"
        )
    for k, v in secret_raw.items():
        assert isinstance(v, str), (
            f"Secret stringData key {k!r} must be a YAML string, got {type(v).__name__}: {v!r}"
        )
    return dict(cm_raw), dict(secret_raw)


def test_all_k8s_manifests_parse_and_share_namespace() -> None:
    docs = _load_all_manifests()
    assert docs, "No YAML manifests found in k8s/"
    for doc in docs:
        assert "apiVersion" in doc
        assert "kind" in doc
        meta = doc["metadata"]
        assert meta["name"]
        if doc["kind"] != "Namespace":
            assert meta["namespace"] == "proctoring-engine", (
                f"{doc['kind']}/{meta['name']} must be in namespace proctoring-engine"
            )


def test_deployment_env_refs_resolve_to_configmap_and_secret() -> None:
    indexed = _index_resources(_load_all_manifests())
    configmaps = {
        name: set(doc.get("data", {}).keys())
        for (kind, name), doc in indexed.items()
        if kind == "ConfigMap"
    }
    secrets = {
        name: set(doc.get("stringData", {}).keys()) | set(doc.get("data", {}).keys())
        for (kind, name), doc in indexed.items()
        if kind == "Secret"
    }

    for dep_file in ("03-deployment-api.yaml", "04-deployment-worker.yaml"):
        dep = yaml.safe_load((K8S_DIR / dep_file).read_text(encoding="utf-8"))
        for container in dep["spec"]["template"]["spec"]["containers"]:
            for ref in container.get("envFrom", []):
                if "configMapRef" in ref:
                    name = ref["configMapRef"]["name"]
                    assert name in configmaps, (
                        f"{dep_file} references missing ConfigMap {name!r}"
                    )
                if "secretRef" in ref:
                    name = ref["secretRef"]["name"]
                    assert name in secrets, (
                        f"{dep_file} references missing Secret {name!r}"
                    )
            for env_entry in container.get("env", []):
                value_from = env_entry.get("valueFrom", {})
                if "configMapKeyRef" in value_from:
                    cm_ref = value_from["configMapKeyRef"]
                    assert cm_ref["name"] in configmaps, (
                        f"{dep_file} env {env_entry['name']} references missing "
                        f"ConfigMap {cm_ref['name']!r}"
                    )
                    assert cm_ref["key"] in configmaps[cm_ref["name"]], (
                        f"{dep_file} env {env_entry['name']} references missing "
                        f"key {cm_ref['key']!r} in ConfigMap {cm_ref['name']!r}"
                    )
                if "secretKeyRef" in value_from:
                    sec_ref = value_from["secretKeyRef"]
                    assert sec_ref["name"] in secrets, (
                        f"{dep_file} env {env_entry['name']} references missing "
                        f"Secret {sec_ref['name']!r}"
                    )
                    assert sec_ref["key"] in secrets[sec_ref["name"]], (
                        f"{dep_file} env {env_entry['name']} references missing "
                        f"key {sec_ref['key']!r} in Secret {sec_ref['name']!r}"
                    )


def test_configmap_and_secret_have_no_overlapping_keys_and_cover_runtime_env() -> None:
    cm_data, secret_data = _merged_config_and_secret()
    overlap = set(cm_data) & set(secret_data)
    assert not overlap, f"Keys duplicated in ConfigMap and Secret: {sorted(overlap)}"

    indexed = _index_resources(_load_all_manifests())
    api_env = {
        e["name"]: str(e["value"])
        for e in indexed[("Deployment", "proctoring-engine-api")]["spec"]["template"][
            "spec"
        ]["containers"][0].get("env", [])
        if "value" in e
    }
    provided = set(cm_data) | set(secret_data) | set(api_env)
    missing = EXPECTED_RUNTIME_ENV_VARS - provided
    assert not missing, f"Runtime env vars missing from k8s manifests: {sorted(missing)}"

    # Ensure we use the real env var name read by lti/config.py.
    assert "STATE_STORE_BACKEND" not in cm_data
    assert "STATE_STORE_BACKEND" not in secret_data
    assert cm_data["LTI_STATE_STORE_BACKEND"] == "redis"
    assert cm_data["USE_HARDCODED_POLICY"] == "false"
    assert cm_data["APP_ENV"] == "production"
    assert cm_data["REDIS_URL"] == "redis://proctoring-redis:6379/0"
    assert secret_data["INTERNAL_TERMINATE_TOKEN"] != secret_data["SESSION_TOKEN_SECRET"]

    for ml_key in (
        MP_FACE_DETECTOR_BUNDLE_ENV,
        MP_FACE_LANDMARKER_BUNDLE_ENV,
        YOLO_WEIGHTS_PATH_ENV,
        LIVENESS_MODEL_PATH_ENV,
    ):
        assert cm_data[ml_key].startswith("/"), (
            f"{ml_key} should be an absolute container path, got {cm_data[ml_key]!r}"
        )


def test_k8s_config_and_secret_pass_all_runtime_settings_loaders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cm_data, secret_data = _merged_config_and_secret()
    indexed = _index_resources(_load_all_manifests())

    def _container_env(dep_name: str) -> dict[str, str]:
        return {
            e["name"]: e["value"]
            for e in indexed[("Deployment", dep_name)]["spec"]["template"][
                "spec"
            ]["containers"][0].get("env", [])
            if "value" in e
        }

    # Prevent a developer's local .env from masking a missing k8s key.
    monkeypatch.setattr("proctoring_engine.config.load_dotenv", lambda **_: False)
    monkeypatch.setattr("proctoring_engine.lti.config.load_dotenv", lambda **_: False)
    monkeypatch.setattr(
        "proctoring_engine.orchestration._settings.load_dotenv", lambda **_: False
    )

    api_env = _container_env("proctoring-engine-api")
    worker_env = _container_env("proctoring-engine-worker")

    for key in EXPECTED_RUNTIME_ENV_VARS:
        monkeypatch.delenv(key, raising=False)
    for key, val in {**cm_data, **secret_data, **api_env}.items():
        monkeypatch.setenv(key, val)

    reset_lti_settings()
    reset_orchestration_settings()
    try:
        app_settings = get_settings()
        assert_policy_config_safe(app_settings)
        assert app_settings.app_env == "production"
        assert app_settings.use_hardcoded_policy is False
        assert app_settings.run_embedded_workers is False
        assert app_settings.redis_url == "redis://proctoring-redis:6379/0"

        lti_settings = get_lti_settings()
        assert lti_settings.state_store_backend == "redis"
        assert lti_settings.redis_url == "redis://proctoring-redis:6379/0"

        orch_settings = get_orchestration_settings()
        assert orch_settings.lms_callback_url
        assert orch_settings.lms_callback_bearer_token
        assert orch_settings.lms_delivery_max_attempts == 5
        assert orch_settings.retention_default_seconds == 2592000

        evidence_settings = get_evidence_store_settings()
        assert evidence_settings.bucket == "proctoring-evidence"
        assert evidence_settings.region == "auto"
        assert evidence_settings.kms_key_id == "alias/proctoring-evidence-prod"
        assert evidence_settings.kms_region == "us-east-1"

        # Validate worker pod env independently (no API-only env overrides).
        for key in EXPECTED_RUNTIME_ENV_VARS | set(api_env) | set(worker_env):
            monkeypatch.delenv(key, raising=False)
        for key, val in {**cm_data, **secret_data, **worker_env}.items():
            monkeypatch.setenv(key, val)

        worker_settings = get_settings()
        assert_policy_config_safe(worker_settings)
        worker_cfg = WorkerConfig.from_settings(worker_settings)
        worker_dep = indexed[("Deployment", "proctoring-engine-worker")]
        worker_ports = {
            p["name"]: p["containerPort"]
            for p in worker_dep["spec"]["template"]["spec"]["containers"][0]["ports"]
        }
        assert worker_cfg.health_port == worker_ports["health"]
        assert worker_cfg.lms_callback_url == cm_data["LMS_CALLBACK_URL"]
        assert worker_cfg.lms_callback_bearer_token == secret_data["LMS_CALLBACK_BEARER_TOKEN"]
    finally:
        reset_lti_settings()
        reset_orchestration_settings()


def test_redis_manifest_and_network_policies_are_wired_consistently() -> None:
    indexed = _index_resources(_load_all_manifests())
    cm_data, _ = _merged_config_and_secret()

    redis_dep = indexed[("Deployment", "proctoring-redis")]
    redis_svc = indexed[("Service", "proctoring-redis")]
    redis_pod_spec = redis_dep["spec"]["template"]["spec"]
    redis_labels = redis_dep["spec"]["template"]["metadata"]["labels"]
    redis_container = redis_pod_spec["containers"][0]

    assert redis_dep["spec"]["replicas"] == 1
    assert redis_dep["spec"]["strategy"]["type"] == "Recreate"
    assert _labels_match(redis_dep["spec"]["selector"], redis_labels)
    assert redis_container["image"].startswith("redis:7")
    args = redis_container["args"]
    assert "--maxmemory" in args
    assert "--maxmemory-policy" in args
    assert args[args.index("--maxmemory-policy") + 1] == "noeviction"
    assert redis_container["resources"]["requests"]
    assert redis_container["resources"]["limits"]
    assert redis_container["livenessProbe"]["exec"]["command"] == ["redis-cli", "ping"]
    assert redis_container["readinessProbe"]["exec"]["command"] == ["redis-cli", "ping"]
    sec_ctx = redis_container["securityContext"]
    assert sec_ctx["runAsNonRoot"] is True
    assert sec_ctx["runAsUser"] == 999
    assert sec_ctx["runAsGroup"] == 1000
    assert sec_ctx["readOnlyRootFilesystem"] is True
    assert sec_ctx["allowPrivilegeEscalation"] is False
    assert redis_pod_spec["securityContext"]["fsGroup"] == 1000

    # Service selector matches Deployment pod labels and REDIS_URL hostname/port.
    for k, v in redis_svc["spec"]["selector"].items():
        assert redis_labels.get(k) == v
    parsed_redis = urlparse(cm_data["REDIS_URL"])
    svc_port = redis_svc["spec"]["ports"][0]
    container_ports = {
        p["name"]: p["containerPort"] for p in redis_container["ports"]
    }
    assert parsed_redis.hostname == redis_svc["metadata"]["name"]
    assert parsed_redis.port == svc_port["port"] == 6379
    assert container_ports[svc_port["targetPort"]] == 6379

    # NetworkPolicies allow API + worker -> Redis TCP 6379 strictly by pod labels.
    api_labels = indexed[("Deployment", "proctoring-engine-api")]["spec"]["template"][
        "metadata"
    ]["labels"]
    worker_labels = indexed[("Deployment", "proctoring-engine-worker")]["spec"][
        "template"
    ]["metadata"]["labels"]

    for np_name in ("proctoring-engine-api", "proctoring-engine-worker"):
        np = indexed[("NetworkPolicy", np_name)]
        assert set(np["spec"]["policyTypes"]) == {"Ingress", "Egress"}
        redis_egress = [
            rule
            for rule in np["spec"]["egress"]
            if any(
                p.get("port") == 6379 and p.get("protocol") == "TCP"
                for p in rule.get("ports", [])
            )
        ]
        assert redis_egress, f"{np_name} missing TCP 6379 egress rule for Redis"
        assert any(
            "podSelector" in target
            and _labels_match(target["podSelector"], redis_labels)
            for rule in redis_egress
            for target in rule.get("to", [])
        ), f"{np_name} TCP 6379 egress does not target proctoring-redis pod labels"

    redis_np = indexed[("NetworkPolicy", "proctoring-redis")]
    assert set(redis_np["spec"]["policyTypes"]) == {"Ingress", "Egress"}
    ingress_rules = redis_np["spec"]["ingress"]
    assert len(ingress_rules) == 1
    assert {"port": 6379, "protocol": "TCP"} in ingress_rules[0]["ports"]
    sources = ingress_rules[0]["from"]
    assert any(
        "podSelector" in s and _labels_match(s["podSelector"], api_labels)
        for s in sources
    )
    assert any(
        "podSelector" in s and _labels_match(s["podSelector"], worker_labels)
        for s in sources
    )
    assert redis_np["spec"]["egress"] == []


def test_retention_cronjob_manifest_hardening_and_network_policy() -> None:
    indexed = _index_resources(_load_all_manifests())
    configmaps = {
        name for kind, name in indexed if kind == "ConfigMap"
    }
    secrets = {
        name for kind, name in indexed if kind == "Secret"
    }

    cron = indexed[("CronJob", "proctoring-engine-retention")]
    spec = cron["spec"]
    assert spec["schedule"] == "0 2 * * *"
    assert spec["concurrencyPolicy"] == "Forbid"

    pod_spec = spec["jobTemplate"]["spec"]["template"]["spec"]
    pod_labels = spec["jobTemplate"]["spec"]["template"]["metadata"]["labels"]
    assert pod_spec["restartPolicy"] == "OnFailure"
    container = pod_spec["containers"][0]
    assert container["command"][:3] == ["python", "-m", "proctoring_engine.retention"]

    # envFrom references resolve to existing ConfigMap and Secret.
    cm_refs = [r["configMapRef"]["name"] for r in container.get("envFrom", []) if "configMapRef" in r]
    sec_refs = [r["secretRef"]["name"] for r in container.get("envFrom", []) if "secretRef" in r]
    assert "proctoring-engine-config" in cm_refs
    assert "proctoring-engine-secret" in sec_refs
    assert all(name in configmaps for name in cm_refs)
    assert all(name in secrets for name in sec_refs)

    # Hardened security context matches 04-deployment-worker.yaml.
    assert spec["startingDeadlineSeconds"] == 600
    assert spec["jobTemplate"]["spec"]["backoffLimit"] == 2
    assert spec["jobTemplate"]["spec"]["activeDeadlineSeconds"] == 1800
    assert container["resources"]["requests"]
    assert container["resources"]["limits"]
    sec_ctx = container["securityContext"]
    assert sec_ctx["runAsNonRoot"] is True
    assert sec_ctx["runAsUser"] == 1000
    assert sec_ctx["runAsGroup"] == 1000
    assert sec_ctx["readOnlyRootFilesystem"] is True
    assert sec_ctx["allowPrivilegeEscalation"] is False
    assert sec_ctx["capabilities"]["drop"] == ["ALL"]
    assert pod_spec["securityContext"]["fsGroup"] == 1000
    assert any(m["mountPath"] == "/tmp" for m in container["volumeMounts"])
    tmp_vol = next(v for v in pod_spec["volumes"] if v["name"] == "tmp")
    assert tmp_vol["emptyDir"]["medium"] == "Memory"
    assert tmp_vol["emptyDir"]["sizeLimit"]

    # CronJob pods must NOT be selected by the worker Service.
    worker_svc = indexed[("Service", "proctoring-engine-worker")]
    assert not all(
        pod_labels.get(k) == v for k, v in worker_svc["spec"]["selector"].items()
    )

    # Dedicated NetworkPolicy grants DNS, Postgres 5432, external HTTPS 443, and zero ingress.
    ret_np = indexed[("NetworkPolicy", "proctoring-engine-retention")]
    assert _labels_match(ret_np["spec"]["podSelector"], pod_labels)
    assert set(ret_np["spec"]["policyTypes"]) == {"Ingress", "Egress"}
    assert ret_np["spec"]["ingress"] == []
    egress_ports = {
        (p.get("port"), p.get("protocol"))
        for rule in ret_np["spec"]["egress"]
        for p in rule.get("ports", [])
    }
    assert {(53, "UDP"), (53, "TCP"), (5432, "TCP"), (443, "TCP")} <= egress_ports
    https_rule = next(
        rule
        for rule in ret_np["spec"]["egress"]
        if any(p.get("port") == 443 and p.get("protocol") == "TCP" for p in rule.get("ports", []))
    )
    assert any("ipBlock" in target for target in https_rule.get("to", []))


def test_prometheus_scrape_annotations_and_network_policy() -> None:
    indexed = _index_resources(_load_all_manifests())
    expected = (
        ("proctoring-engine-api", "8000", 8000),
        ("proctoring-engine-worker", "8081", 8081),
    )
    for name, port_str, port_int in expected:
        dep = indexed[("Deployment", name)]
        ann = dep["spec"]["template"]["metadata"]["annotations"]
        assert ann["prometheus.io/scrape"] == "true"
        assert ann["prometheus.io/path"] == "/metrics"
        assert ann["prometheus.io/port"] == port_str
        declared_ports = {
            p["containerPort"]
            for p in dep["spec"]["template"]["spec"]["containers"][0]["ports"]
        }
        assert port_int in declared_ports

        np = indexed[("NetworkPolicy", name)]
        assert any(
            any(
                "namespaceSelector" in src
                and src["namespaceSelector"].get("matchLabels", {}).get(
                    "kubernetes.io/metadata.name"
                )
                == "monitoring"
                for src in rule.get("from", [])
            )
            and any(
                p.get("port") == port_int and p.get("protocol") == "TCP"
                for p in rule.get("ports", [])
            )
            for rule in np["spec"]["ingress"]
        ), f"{name} NetworkPolicy missing monitoring scrape ingress on TCP {port_int}"
