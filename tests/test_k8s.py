"""Static checks for the Kubernetes manifests (k8s/). No cluster needed."""
from pathlib import Path

import yaml

from src.utils.config import PROJECT_ROOT

K8S = Path(PROJECT_ROOT) / "k8s"
DEPLOY = yaml.safe_load((K8S / "api-deployment.yaml").read_text())
SERVICE = yaml.safe_load((K8S / "api-service.yaml").read_text())
KIND = yaml.safe_load((K8S / "kind-config.yaml").read_text())
POD = DEPLOY["spec"]["template"]["spec"]
(C,) = POD["containers"]


def test_at_least_two_replicas_and_safe_rolling_updates():
    assert DEPLOY["spec"]["replicas"] >= 2
    assert DEPLOY["spec"]["strategy"]["rollingUpdate"]["maxUnavailable"] == 0


def test_selectors_match():
    labels = DEPLOY["spec"]["template"]["metadata"]["labels"]
    assert DEPLOY["spec"]["selector"]["matchLabels"].items() <= labels.items()
    assert SERVICE["spec"]["selector"].items() <= labels.items()


def test_probes():
    assert C["readinessProbe"]["httpGet"]["path"] == "/health"   # model loaded
    assert "tcpSocket" in C["livenessProbe"]                      # server answering
    assert C["livenessProbe"]["initialDelaySeconds"] > C["readinessProbe"]["initialDelaySeconds"]


def test_resources_are_bounded():
    for kind in ("requests", "limits"):
        assert {"cpu", "memory"} <= set(C["resources"][kind])


def test_hardened_pod():
    assert POD["securityContext"]["runAsNonRoot"] is True
    assert POD["automountServiceAccountToken"] is False
    sc = C["securityContext"]
    assert sc["readOnlyRootFilesystem"] is True and sc["allowPrivilegeEscalation"] is False
    assert sc["capabilities"]["drop"] == ["ALL"]
    assert {m["mountPath"] for m in C["volumeMounts"]} == {"/tmp"}


def test_api_key_comes_from_a_secret_and_no_secret_is_committed():
    (key,) = [e for e in C["env"] if e["name"] == "API_KEY"]
    assert "secretKeyRef" in key["valueFrom"]
    for f in K8S.glob("*.yaml"):
        assert "kind: Secret" not in f.read_text(), f


def test_image_is_the_local_build():
    assert C["image"] == "gridpulse-api:local" and C["imagePullPolicy"] == "Never"
    assert C["ports"][0]["containerPort"] == 8000


def test_service_port_is_mapped_to_localhost_only():
    node_port = SERVICE["spec"]["ports"][0]["nodePort"]
    (mapping,) = KIND["nodes"][0]["extraPortMappings"]
    assert mapping["containerPort"] == node_port
    assert mapping["listenAddress"] == "127.0.0.1"
