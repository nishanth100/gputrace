"""Tests for gputrace.core - diagnostic logic and explanation engine."""

from unittest.mock import MagicMock, patch
import pytest

from kubernetes.client.exceptions import ApiException

from gputrace.core import (
    _analyze_gate_name,
    check_fragmentation,
    check_node_selector,
    check_runtime_issues,
    check_scheduler_events,
    check_scheduling_gates,
    check_taint_mismatch,
    compute_node_gpu_availability,
    explain_pod,
    get_gpu_nodes,
    get_pending_gpu_pods,
    get_pod,
    parse_failed_scheduling_message,
)


# ---------------------------------------------------------------------------
# Helpers - build lightweight mock K8s objects
# ---------------------------------------------------------------------------

def make_pod(
    name="test-pod",
    namespace="default",
    phase="Pending",
    scheduling_gates=None,
    conditions=None,
    node_selector=None,
    tolerations=None,
    container_statuses=None,
    init_container_statuses=None,
    volumes=None,
    owner_references=None,
):
    pod = MagicMock()
    pod.metadata.name = name
    pod.metadata.namespace = namespace
    pod.metadata.owner_references = owner_references or []
    pod.status.phase = phase
    pod.status.conditions = conditions or []
    pod.status.container_statuses = container_statuses or []
    pod.status.init_container_statuses = init_container_statuses or []
    pod.spec.scheduling_gates = scheduling_gates
    pod.spec.node_selector = node_selector
    pod.spec.tolerations = tolerations or []
    pod.spec.volumes = volumes or []
    pod.spec.containers = []
    return pod


def make_node(name="gpu-node-1", labels=None, taints=None, gpu_count=8):
    node = MagicMock()
    node.metadata.name = name
    node.metadata.labels = labels or {}
    node.spec.taints = taints or []
    node.status.capacity = {"nvidia.com/gpu": str(gpu_count)}
    return node


def make_taint(key, value, effect):
    t = MagicMock()
    t.key = key
    t.value = value
    t.effect = effect
    return t


def make_toleration(key, effect=None):
    tol = MagicMock()
    tol.key = key
    tol.effect = effect
    return tol


def make_condition(type_, status, reason="", message=""):
    c = MagicMock()
    c.type = type_
    c.status = status
    c.reason = reason
    c.message = message
    return c


def make_event(kind="Pod", name="test-pod", reason="FailedScheduling", message=""):
    e = MagicMock()
    e.involved_object.kind = kind
    e.involved_object.name = name
    e.reason = reason
    e.message = message
    return e


def make_container_status(name="app", waiting_reason=None, waiting_message="", image="myimage:latest"):
    cs = MagicMock()
    cs.name = name
    cs.image = image
    if waiting_reason:
        cs.state.waiting.reason = waiting_reason
        cs.state.waiting.message = waiting_message
    else:
        cs.state.waiting = None
    return cs


# ---------------------------------------------------------------------------
# K8s helper error handling
# ---------------------------------------------------------------------------

class TestGetPendingGpuPodsErrors:
    def test_api_exception_raises_runtime_error(self):
        v1 = MagicMock()
        v1.list_pod_for_all_namespaces.side_effect = ApiException(status=403, reason="Forbidden")
        with pytest.raises(RuntimeError, match="403"):
            get_pending_gpu_pods(v1)

    def test_connection_error_raises_runtime_error(self):
        v1 = MagicMock()
        v1.list_pod_for_all_namespaces.side_effect = Exception("connection refused")
        with pytest.raises(RuntimeError, match="Failed to list pods"):
            get_pending_gpu_pods(v1)


class TestGetGpuNodesErrors:
    def test_api_exception_raises_runtime_error(self):
        v1 = MagicMock()
        v1.list_node.side_effect = ApiException(status=403, reason="Forbidden")
        with pytest.raises(RuntimeError, match="403"):
            get_gpu_nodes(v1)

    def test_connection_error_raises_runtime_error(self):
        v1 = MagicMock()
        v1.list_node.side_effect = Exception("timeout")
        with pytest.raises(RuntimeError, match="Failed to list nodes"):
            get_gpu_nodes(v1)


class TestGetPodErrors:
    def test_404_api_exception_raises_runtime_error_with_not_found(self):
        v1 = MagicMock()
        v1.read_namespaced_pod.side_effect = ApiException(status=404, reason="Not Found")
        with pytest.raises(RuntimeError, match="not found"):
            get_pod(v1, "default", "missing-pod")

    def test_403_api_exception_raises_runtime_error(self):
        v1 = MagicMock()
        v1.read_namespaced_pod.side_effect = ApiException(status=403, reason="Forbidden")
        with pytest.raises(RuntimeError, match="403"):
            get_pod(v1, "default", "my-pod")

    def test_connection_error_raises_runtime_error(self):
        v1 = MagicMock()
        v1.read_namespaced_pod.side_effect = Exception("network error")
        with pytest.raises(RuntimeError, match="Failed to fetch pod"):
            get_pod(v1, "default", "my-pod")


# ---------------------------------------------------------------------------
# parse_failed_scheduling_message
# ---------------------------------------------------------------------------

class TestParseFailedSchedulingMessage:
    def test_empty_string_returns_empty(self):
        assert parse_failed_scheduling_message("") == []

    def test_none_returns_empty(self):
        assert parse_failed_scheduling_message(None) == []

    def test_insufficient_gpu(self):
        msg = "0/10 nodes are available: 10 Insufficient nvidia.com/gpu"
        results = parse_failed_scheduling_message(msg)
        assert len(results) == 1
        assert results[0]["reason"] == "InsufficientGPUs"
        assert results[0]["count"] == 10

    def test_insufficient_memory(self):
        msg = "0/5 nodes are available: 5 Insufficient memory"
        results = parse_failed_scheduling_message(msg)
        assert any(r["reason"] == "InsufficientMemory" for r in results)

    def test_insufficient_hugepages(self):
        msg = "0/4 nodes are available: 4 Insufficient hugepages-2Mi"
        results = parse_failed_scheduling_message(msg)
        assert any(r["reason"] == "InsufficientHugePages" for r in results)

    def test_insufficient_efa(self):
        msg = "0/3 nodes are available: 3 Insufficient vpc.amazonaws.com/efa"
        results = parse_failed_scheduling_message(msg)
        assert any(r["reason"] == "InsufficientEFA" for r in results)

    def test_insufficient_generic_resource(self):
        msg = "0/2 nodes are available: 2 Insufficient custom.resource/foo"
        results = parse_failed_scheduling_message(msg)
        assert any(r["reason"] == "InsufficientResource" for r in results)

    def test_taint_mismatch(self):
        msg = "0/10 nodes are available: 3 node(s) had untolerated taint {healthy: false}"
        results = parse_failed_scheduling_message(msg)
        assert any(r["reason"] == "TaintMismatch" for r in results)
        taint_result = next(r for r in results if r["reason"] == "TaintMismatch")
        assert taint_result["count"] == 3

    def test_node_affinity_mismatch(self):
        msg = "0/10 nodes are available: 7 node(s) didn't match Pod's node affinity/selector"
        results = parse_failed_scheduling_message(msg)
        assert any(r["reason"] == "NodeAffinityMismatch" for r in results)
        affinity_result = next(r for r in results if r["reason"] == "NodeAffinityMismatch")
        assert affinity_result["count"] == 7

    def test_preemption_info(self):
        msg = "0/5 nodes are available: preemption: 0/5 nodes are available"
        results = parse_failed_scheduling_message(msg)
        assert any(r["reason"] == "PreemptionInfo" for r in results)

    def test_unknown_clause_becomes_scheduler_clause(self):
        msg = "0/2 nodes are available: 2 some unknown scheduler reason"
        results = parse_failed_scheduling_message(msg)
        assert any(r["reason"] == "SchedulerClause" for r in results)

    def test_mixed_reasons(self):
        msg = (
            "0/710 nodes are available: 250 Insufficient vpc.amazonaws.com/efa, "
            "3 node(s) had untolerated taint {healthy: false}, "
            "307 node(s) didn't match Pod's node affinity/selector, "
            "150 Insufficient memory"
        )
        results = parse_failed_scheduling_message(msg)
        reasons = {r["reason"] for r in results}
        assert "InsufficientEFA" in reasons
        assert "TaintMismatch" in reasons
        assert "NodeAffinityMismatch" in reasons
        assert "InsufficientMemory" in reasons


# ---------------------------------------------------------------------------
# check_scheduling_gates
# ---------------------------------------------------------------------------

class TestCheckSchedulingGates:
    def _make_v1(self, pod_events=None):
        """Return a v1 mock with an empty (or supplied) event list."""
        v1 = MagicMock()
        el = MagicMock()
        el.items = pod_events or []
        v1.list_namespaced_event.return_value = el
        return v1

    def test_no_gates_no_condition_returns_none(self):
        pod = make_pod()
        assert check_scheduling_gates(self._make_v1(), pod) is None

    def test_gate_with_scheduling_gated_condition(self):
        gate = MagicMock()
        gate.name = "example.com/my-gate"
        condition = make_condition(
            type_="PodScheduled",
            status="False",
            reason="SchedulingGated",
            message="blocked by scheduling gate"
        )
        pod = make_pod(scheduling_gates=[gate], conditions=[condition])
        result = check_scheduling_gates(self._make_v1(), pod)
        assert result is not None
        assert result["reason"] == "SchedulingGated"
        assert result["confidence"] == "high"
        assert "example.com/my-gate" in result["evidence"]["scheduling_gates"]

    def test_gate_detected_via_message_keyword(self):
        condition = make_condition(
            type_="PodScheduled",
            status="False",
            reason="Unschedulable",
            message="pod has scheduling gates"
        )
        pod = make_pod(conditions=[condition])
        result = check_scheduling_gates(self._make_v1(), pod)
        assert result is not None
        assert result["reason"] == "SchedulingGated"

    def test_pod_scheduled_true_returns_none(self):
        condition = make_condition(type_="PodScheduled", status="True")
        pod = make_pod(conditions=[condition])
        assert check_scheduling_gates(self._make_v1(), pod) is None

    def test_owner_reference_captured(self):
        gate = MagicMock()
        gate.name = "some-gate"
        condition = make_condition(
            type_="PodScheduled", status="False",
            reason="SchedulingGated", message=""
        )
        owner = MagicMock()
        owner.kind = "Job"
        owner.name = "training-job"
        pod = make_pod(scheduling_gates=[gate], conditions=[condition], owner_references=[owner])
        result = check_scheduling_gates(self._make_v1(), pod)
        # owner is now a dict, not a string
        assert result["evidence"]["owner"] == {"kind": "Job", "name": "training-job"}

    # --- controller identification ---

    def test_gate_controllers_in_evidence(self):
        gate = MagicMock()
        gate.name = "example.com/gate"
        condition = make_condition(type_="PodScheduled", status="False",
                                   reason="SchedulingGated", message="")
        pod = make_pod(scheduling_gates=[gate], conditions=[condition])
        result = check_scheduling_gates(self._make_v1(), pod)
        assert "gate_controllers" in result["evidence"]
        assert len(result["evidence"]["gate_controllers"]) == 1

    def test_karpenter_gate_controller_identified(self):
        gate = MagicMock()
        gate.name = "karpenter.sh/do-not-disrupt"
        condition = make_condition(type_="PodScheduled", status="False",
                                   reason="SchedulingGated", message="")
        pod = make_pod(scheduling_gates=[gate], conditions=[condition])
        result = check_scheduling_gates(self._make_v1(), pod)
        ctrl = result["evidence"]["gate_controllers"][0]
        assert ctrl["controller"] == "Karpenter"
        assert "karpenter.sh/do-not-disrupt" == ctrl["gate"]

    def test_karpenter_recommendation_in_result(self):
        gate = MagicMock()
        gate.name = "karpenter.sh/do-not-disrupt"
        condition = make_condition(type_="PodScheduled", status="False",
                                   reason="SchedulingGated", message="")
        pod = make_pod(scheduling_gates=[gate], conditions=[condition])
        result = check_scheduling_gates(self._make_v1(), pod)
        assert "Karpenter" in result["recommendation"]

    def test_multiple_gates_recommendation_mentions_all_controllers(self):
        g1, g2 = MagicMock(), MagicMock()
        g1.name = "karpenter.sh/do-not-disrupt"
        g2.name = "volcano.sh/ready"
        condition = make_condition(type_="PodScheduled", status="False",
                                   reason="SchedulingGated", message="")
        pod = make_pod(scheduling_gates=[g1, g2], conditions=[condition])
        result = check_scheduling_gates(self._make_v1(), pod)
        assert "Karpenter" in result["recommendation"]
        assert "Volcano" in result["recommendation"]

    def test_pod_events_included_in_evidence(self):
        gate = MagicMock()
        gate.name = "karpenter.sh/do-not-disrupt"
        condition = make_condition(type_="PodScheduled", status="False",
                                   reason="SchedulingGated", message="")
        pod = make_pod(name="my-pod", scheduling_gates=[gate], conditions=[condition])
        # Build a mock event for this pod
        event = MagicMock()
        event.involved_object.kind = "Pod"
        event.involved_object.name = "my-pod"
        event.message = "Waiting for Karpenter to provision node"
        result = check_scheduling_gates(self._make_v1(pod_events=[event]), pod)
        assert "recent_pod_events" in result["evidence"]
        assert "Waiting for Karpenter" in result["evidence"]["recent_pod_events"][0]

    def test_pod_events_absent_when_api_fails(self):
        gate = MagicMock()
        gate.name = "karpenter.sh/do-not-disrupt"
        condition = make_condition(type_="PodScheduled", status="False",
                                   reason="SchedulingGated", message="")
        pod = make_pod(scheduling_gates=[gate], conditions=[condition])
        v1 = MagicMock()
        v1.list_namespaced_event.side_effect = Exception("connection refused")
        result = check_scheduling_gates(v1, pod)
        assert result is not None
        assert "recent_pod_events" not in result["evidence"]

    def test_owner_dict_format(self):
        gate = MagicMock()
        gate.name = "example.com/gate"
        condition = make_condition(type_="PodScheduled", status="False",
                                   reason="SchedulingGated", message="")
        owner = MagicMock()
        owner.kind = "StatefulSet"
        owner.name = "gpu-sts"
        pod = make_pod(scheduling_gates=[gate], conditions=[condition], owner_references=[owner])
        result = check_scheduling_gates(self._make_v1(), pod)
        assert result["evidence"]["owner"] == {"kind": "StatefulSet", "name": "gpu-sts"}

    def test_no_owner_reference_owner_is_none(self):
        gate = MagicMock()
        gate.name = "example.com/gate"
        condition = make_condition(type_="PodScheduled", status="False",
                                   reason="SchedulingGated", message="")
        pod = make_pod(scheduling_gates=[gate], conditions=[condition], owner_references=[])
        result = check_scheduling_gates(self._make_v1(), pod)
        assert result["evidence"]["owner"] is None


# ---------------------------------------------------------------------------
# _analyze_gate_name
# ---------------------------------------------------------------------------

class TestAnalyzeGateName:
    def test_karpenter_gate_identified(self):
        result = _analyze_gate_name("karpenter.sh/do-not-disrupt")
        assert result["controller"] == "Karpenter"
        assert result["gate"] == "karpenter.sh/do-not-disrupt"

    def test_volcano_gate_identified(self):
        result = _analyze_gate_name("volcano.sh/ready")
        assert "Volcano" in result["controller"]

    def test_coscheduler_gate_identified(self):
        result = _analyze_gate_name("scheduling.sigs.k8s.io/pod-group-name")
        assert "Coscheduler" in result["controller"]

    def test_batch_gate_identified(self):
        result = _analyze_gate_name("batch.kubernetes.io/job-completion-index")
        assert "Batch" in result["controller"]

    def test_jobset_gate_identified(self):
        result = _analyze_gate_name("alpha.jobset.sigs.k8s.io/exclusive-placement")
        assert "JobSet" in result["controller"]

    def test_unknown_domain_returns_generic(self):
        result = _analyze_gate_name("internal.corp.io/my-gate")
        assert result["controller"].startswith("Custom controller")

    def test_gate_without_slash(self):
        result = _analyze_gate_name("nodomain")
        assert result["controller"].startswith("Custom controller")

    def test_subdomain_of_karpenter_matches(self):
        result = _analyze_gate_name("internal.karpenter.sh/gate")
        assert result["controller"] == "Karpenter"

    def test_gate_name_preserved_in_result(self):
        gate = "karpenter.sh/do-not-disrupt"
        result = _analyze_gate_name(gate)
        assert result["gate"] == gate

    def test_recommendation_is_non_empty(self):
        result = _analyze_gate_name("karpenter.sh/do-not-disrupt")
        assert result["recommendation"] and len(result["recommendation"]) > 10

    def test_likely_reason_present(self):
        result = _analyze_gate_name("volcano.sh/ready")
        assert "likely_reason" in result and result["likely_reason"]


# ---------------------------------------------------------------------------
# check_taint_mismatch
# ---------------------------------------------------------------------------

class TestCheckTaintMismatch:
    def test_no_taints_returns_none(self):
        pod = make_pod()
        node = make_node(taints=[])
        assert check_taint_mismatch(pod, [node]) is None

    def test_noschedule_taint_without_toleration(self):
        taint = make_taint("gpu-node", "true", "NoSchedule")
        node = make_node(taints=[taint])
        pod = make_pod(tolerations=[])
        result = check_taint_mismatch(pod, [node])
        assert result is not None
        assert result["reason"] == "TaintMismatch"
        assert result["confidence"] == "high"
        assert result["evidence"]["blocked_nodes_count"] >= 1

    def test_noexecute_taint_without_toleration(self):
        taint = make_taint("critical", "true", "NoExecute")
        node = make_node(taints=[taint])
        pod = make_pod(tolerations=[])
        result = check_taint_mismatch(pod, [node])
        assert result is not None
        assert result["reason"] == "TaintMismatch"

    def test_prefer_no_schedule_taint_ignored(self):
        # PreferNoSchedule should NOT block scheduling
        taint = make_taint("spot", "true", "PreferNoSchedule")
        node = make_node(taints=[taint])
        pod = make_pod(tolerations=[])
        assert check_taint_mismatch(pod, [node]) is None

    def test_taint_with_matching_toleration(self):
        taint = make_taint("gpu-node", "true", "NoSchedule")
        node = make_node(taints=[taint])
        toleration = make_toleration("gpu-node", effect="NoSchedule")
        pod = make_pod(tolerations=[toleration])
        assert check_taint_mismatch(pod, [node]) is None

    def test_toleration_with_no_effect_matches_any(self):
        taint = make_taint("gpu-node", "true", "NoSchedule")
        node = make_node(taints=[taint])
        toleration = make_toleration("gpu-node", effect=None)
        pod = make_pod(tolerations=[toleration])
        assert check_taint_mismatch(pod, [node]) is None

    def test_no_gpu_nodes_returns_none(self):
        pod = make_pod()
        assert check_taint_mismatch(pod, []) is None


# ---------------------------------------------------------------------------
# check_node_selector
# ---------------------------------------------------------------------------

class TestCheckNodeSelector:
    def test_no_selector_returns_none(self):
        pod = make_pod(node_selector=None)
        node = make_node()
        assert check_node_selector(pod, [node]) is None

    def test_selector_matches_node(self):
        pod = make_pod(node_selector={"gpu-type": "a100"})
        node = make_node(labels={"gpu-type": "a100", "region": "us-east-1"})
        assert check_node_selector(pod, [node]) is None

    def test_selector_matches_one_of_multiple_nodes(self):
        pod = make_pod(node_selector={"gpu-type": "a100"})
        node1 = make_node(name="node-1", labels={"gpu-type": "v100"})
        node2 = make_node(name="node-2", labels={"gpu-type": "a100"})
        assert check_node_selector(pod, [node1, node2]) is None

    def test_selector_no_matching_nodes(self):
        pod = make_pod(node_selector={"gpu-type": "h100"})
        node = make_node(labels={"gpu-type": "a100"})
        result = check_node_selector(pod, [node])
        assert result is not None
        assert result["reason"] == "NodeSelectorMismatch"
        assert result["evidence"]["matching_gpu_nodes"] == 0

    def test_selector_partial_label_mismatch(self):
        pod = make_pod(node_selector={"gpu-type": "a100", "zone": "us-east-1a"})
        node = make_node(labels={"gpu-type": "a100"})  # missing "zone"
        result = check_node_selector(pod, [node])
        assert result is not None
        assert result["reason"] == "NodeSelectorMismatch"

    def test_empty_gpu_nodes_with_selector(self):
        pod = make_pod(node_selector={"gpu-type": "a100"})
        result = check_node_selector(pod, [])
        assert result is not None
        assert result["reason"] == "NodeSelectorMismatch"


# ---------------------------------------------------------------------------
# check_runtime_issues
# ---------------------------------------------------------------------------

class TestCheckRuntimeIssues:
    def test_no_container_statuses_returns_empty(self):
        v1 = MagicMock()
        pod = make_pod()
        assert check_runtime_issues(v1, pod) == []

    def test_image_pull_backoff(self):
        cs = make_container_status(
            waiting_reason="ImagePullBackOff",
            waiting_message="Back-off pulling image"
        )
        v1 = MagicMock()
        pod = make_pod(container_statuses=[cs])
        results = check_runtime_issues(v1, pod)
        assert len(results) == 1
        assert results[0]["reason"] == "ImagePullBackOff"
        assert results[0]["confidence"] == "high"

    def test_err_image_pull(self):
        cs = make_container_status(waiting_reason="ErrImagePull")
        v1 = MagicMock()
        pod = make_pod(container_statuses=[cs])
        results = check_runtime_issues(v1, pod)
        assert any(r["reason"] == "ImagePullBackOff" for r in results)

    def test_create_container_config_error_configmap(self):
        cs = make_container_status(
            waiting_reason="CreateContainerConfigError",
            waiting_message="configmap not found"
        )
        v1 = MagicMock()
        pod = make_pod(container_statuses=[cs])
        results = check_runtime_issues(v1, pod)
        assert any(r["reason"] == "ConfigMapNotFound" for r in results)

    def test_create_container_config_error_secret(self):
        cs = make_container_status(
            waiting_reason="CreateContainerConfigError",
            waiting_message="secret does not exist"
        )
        v1 = MagicMock()
        pod = make_pod(container_statuses=[cs])
        results = check_runtime_issues(v1, pod)
        assert any(r["reason"] == "SecretNotFound" for r in results)

    def test_init_container_image_pull_backoff(self):
        cs = make_container_status(name="init-c", waiting_reason="ImagePullBackOff")
        v1 = MagicMock()
        pod = make_pod(init_container_statuses=[cs])
        results = check_runtime_issues(v1, pod)
        assert any(r["reason"] == "ImagePullBackOff" for r in results)

    def test_pvc_not_bound(self):
        pvc_vol = MagicMock()
        pvc_vol.persistent_volume_claim.claim_name = "my-pvc"
        pvc_status = MagicMock()
        pvc_status.status.phase = "Pending"
        v1 = MagicMock()
        v1.read_namespaced_persistent_volume_claim.return_value = pvc_status
        pod = make_pod(volumes=[pvc_vol])
        results = check_runtime_issues(v1, pod)
        assert any(r["reason"] == "PVCNotBound" for r in results)

    def test_pvc_bound_no_issue(self):
        pvc_vol = MagicMock()
        pvc_vol.persistent_volume_claim.claim_name = "my-pvc"
        pvc_status = MagicMock()
        pvc_status.status.phase = "Bound"
        v1 = MagicMock()
        v1.read_namespaced_persistent_volume_claim.return_value = pvc_status
        pod = make_pod(volumes=[pvc_vol])
        results = check_runtime_issues(v1, pod)
        assert not any(r["reason"] == "PVCNotBound" for r in results)

    def test_volume_without_pvc_skipped(self):
        vol = MagicMock()
        vol.persistent_volume_claim = None
        v1 = MagicMock()
        pod = make_pod(volumes=[vol])
        results = check_runtime_issues(v1, pod)
        assert results == []


# ---------------------------------------------------------------------------
# check_scheduler_events
# ---------------------------------------------------------------------------

class TestCheckSchedulerEvents:
    def _make_v1(self, events):
        v1 = MagicMock()
        event_list = MagicMock()
        event_list.items = events
        v1.list_namespaced_event.return_value = event_list
        return v1

    def test_no_events_returns_empty(self):
        v1 = self._make_v1([])
        pod = make_pod()
        assert check_scheduler_events(v1, pod) == []

    def test_events_for_other_pods_ignored(self):
        event = make_event(name="other-pod", reason="FailedScheduling",
                           message="0/5 nodes are available: 5 Insufficient nvidia.com/gpu")
        v1 = self._make_v1([event])
        pod = make_pod(name="test-pod")
        assert check_scheduler_events(v1, pod) == []

    def test_insufficient_gpu_event(self):
        event = make_event(
            name="test-pod",
            reason="FailedScheduling",
            message="0/10 nodes are available: 10 Insufficient nvidia.com/gpu"
        )
        v1 = self._make_v1([event])
        pod = make_pod(name="test-pod")
        results = check_scheduler_events(v1, pod)
        assert any(r["reason"] == "InsufficientGPUs" for r in results)

    def test_taint_event(self):
        event = make_event(
            name="test-pod",
            reason="FailedScheduling",
            message="0/5 nodes are available: 5 node(s) had untolerated taint {gpu: required}"
        )
        v1 = self._make_v1([event])
        pod = make_pod(name="test-pod")
        results = check_scheduler_events(v1, pod)
        assert any(r["reason"] == "TaintMismatch" for r in results)

    def test_unparseable_message_returns_scheduler_blocked(self):
        event = make_event(
            name="test-pod",
            reason="FailedScheduling",
            message="0/5 nodes are available: something totally unrecognized"
        )
        v1 = self._make_v1([event])
        pod = make_pod(name="test-pod")
        results = check_scheduler_events(v1, pod)
        assert any(r["reason"] == "SchedulerClause" for r in results)

    def test_non_scheduling_event_also_parsed_if_contains_node_count(self):
        event = make_event(
            name="test-pod",
            reason="SomeOtherReason",
            message="0/5 nodes are available: 5 Insufficient memory"
        )
        v1 = self._make_v1([event])
        pod = make_pod(name="test-pod")
        results = check_scheduler_events(v1, pod)
        assert any(r["reason"] == "InsufficientMemory" for r in results)

    def test_k8s_api_error_returns_empty(self):
        v1 = MagicMock()
        v1.list_namespaced_event.side_effect = ApiException(status=403, reason="Forbidden")
        pod = make_pod(name="test-pod")
        assert check_scheduler_events(v1, pod) == []

    def test_connection_error_returns_empty(self):
        v1 = MagicMock()
        v1.list_namespaced_event.side_effect = Exception("connection refused")
        pod = make_pod(name="test-pod")
        assert check_scheduler_events(v1, pod) == []

    def test_results_sorted_by_priority(self):
        # TaintMismatch (priority 10) should appear before InsufficientGPUs (30)
        event = make_event(
            name="test-pod",
            reason="FailedScheduling",
            message=(
                "0/10 nodes are available: 8 Insufficient nvidia.com/gpu, "
                "2 node(s) had untolerated taint {healthy: false}"
            )
        )
        v1 = self._make_v1([event])
        pod = make_pod(name="test-pod")
        results = check_scheduler_events(v1, pod)
        reasons = [r["reason"] for r in results]
        assert reasons.index("TaintMismatch") < reasons.index("InsufficientGPUs")


# ---------------------------------------------------------------------------
# explain_pod (integration)
# ---------------------------------------------------------------------------

class TestExplainPod:
    def _make_v1_no_events(self):
        v1 = MagicMock()
        event_list = MagicMock()
        event_list.items = []
        v1.list_namespaced_event.return_value = event_list
        return v1

    def test_scheduling_gated_returns_only_gate_reason(self):
        gate = MagicMock()
        gate.name = "example.com/gate"
        condition = make_condition(
            type_="PodScheduled", status="False",
            reason="SchedulingGated", message="blocked"
        )
        pod = make_pod(scheduling_gates=[gate], conditions=[condition])
        v1 = self._make_v1_no_events()
        results = explain_pod(v1, pod, gpu_request=8, gpu_nodes=[])
        assert len(results) == 1
        assert results[0]["reason"] == "SchedulingGated"

    def test_no_issues_returns_unknown(self):
        pod = make_pod()
        v1 = self._make_v1_no_events()
        results = explain_pod(v1, pod, gpu_request=8, gpu_nodes=[])
        assert len(results) == 1
        assert results[0]["reason"] == "Unknown"

    def test_returns_at_most_three_results(self):
        # ImagePullBackOff + taint + node selector mismatch -> max 3
        cs = make_container_status(waiting_reason="ImagePullBackOff")
        taint = make_taint("reserved", "true", "NoSchedule")
        node = make_node(taints=[taint], labels={"gpu-type": "a100"})
        event = make_event(
            name="test-pod",
            reason="FailedScheduling",
            message=(
                "0/1 nodes are available: 1 node(s) had untolerated taint {reserved: true}, "
                "1 Insufficient nvidia.com/gpu, "
                "1 Insufficient memory"
            )
        )
        v1 = MagicMock()
        event_list = MagicMock()
        event_list.items = [event]
        v1.list_namespaced_event.return_value = event_list

        pod = make_pod(
            name="test-pod",
            container_statuses=[cs],
            node_selector={"gpu-type": "h100"},
        )
        results = explain_pod(v1, pod, gpu_request=8, gpu_nodes=[node])
        assert len(results) <= 3

    def test_deduplicates_same_reason(self):
        # Both taint check and scheduler event report TaintMismatch — should appear once
        taint = make_taint("reserved", "true", "NoSchedule")
        node = make_node(taints=[taint])
        event = make_event(
            name="test-pod",
            reason="FailedScheduling",
            message="0/1 nodes are available: 1 node(s) had untolerated taint {reserved: true}"
        )
        v1 = MagicMock()
        event_list = MagicMock()
        event_list.items = [event]
        v1.list_namespaced_event.return_value = event_list

        pod = make_pod(name="test-pod", tolerations=[])
        results = explain_pod(v1, pod, gpu_request=8, gpu_nodes=[node])
        reasons = [r["reason"] for r in results]
        assert reasons.count("TaintMismatch") == 1


# ---------------------------------------------------------------------------
# compute_node_gpu_availability
# ---------------------------------------------------------------------------

class TestComputeNodeGpuAvailability:
    def _make_running_pod(self, node_name, gpu_requests):
        pod = MagicMock()
        pod.status.phase = "Running"
        pod.spec.node_name = node_name
        container = MagicMock()
        container.resources.requests = {"nvidia.com/gpu": str(gpu_requests)}
        pod.spec.containers = [container]
        return pod

    def _make_v1_with_pods(self, pods):
        v1 = MagicMock()
        pod_list = MagicMock()
        pod_list.items = pods
        v1.list_pod_for_all_namespaces.return_value = pod_list
        return v1

    def test_no_pods_returns_full_capacity(self):
        node = make_node("n1", gpu_count=8)
        v1 = self._make_v1_with_pods([])
        result = compute_node_gpu_availability(v1, [node])
        assert result == {"n1": 8}

    def test_running_pods_reduce_availability(self):
        node = make_node("n1", gpu_count=8)
        pod = self._make_running_pod("n1", 4)
        v1 = self._make_v1_with_pods([pod])
        result = compute_node_gpu_availability(v1, [node])
        assert result == {"n1": 4}

    def test_fully_allocated_node_shows_zero(self):
        node = make_node("n1", gpu_count=8)
        pod = self._make_running_pod("n1", 8)
        v1 = self._make_v1_with_pods([pod])
        result = compute_node_gpu_availability(v1, [node])
        assert result["n1"] == 0

    def test_overcommit_clamped_to_zero(self):
        node = make_node("n1", gpu_count=4)
        pod = self._make_running_pod("n1", 8)
        v1 = self._make_v1_with_pods([pod])
        result = compute_node_gpu_availability(v1, [node])
        assert result["n1"] == 0

    def test_non_gpu_nodes_excluded_from_map(self):
        gpu_node = make_node("gpu", gpu_count=8)
        # Only gpu_nodes passed — non-GPU nodes won't appear
        pod = self._make_running_pod("gpu", 2)
        v1 = self._make_v1_with_pods([pod])
        result = compute_node_gpu_availability(v1, [gpu_node])
        assert "gpu" in result
        assert result["gpu"] == 6

    def test_pods_on_unknown_node_ignored(self):
        node = make_node("n1", gpu_count=8)
        pod = self._make_running_pod("other-node", 8)
        v1 = self._make_v1_with_pods([pod])
        result = compute_node_gpu_availability(v1, [node])
        assert result["n1"] == 8  # pod on other-node doesn't affect n1

    def test_pending_pods_not_counted(self):
        node = make_node("n1", gpu_count=8)
        pod = self._make_running_pod("n1", 4)
        pod.status.phase = "Pending"  # override to Pending
        v1 = self._make_v1_with_pods([pod])
        result = compute_node_gpu_availability(v1, [node])
        assert result["n1"] == 8

    def test_api_failure_falls_back_to_full_capacity(self):
        node = make_node("n1", gpu_count=8)
        v1 = MagicMock()
        v1.list_pod_for_all_namespaces.side_effect = Exception("connection refused")
        result = compute_node_gpu_availability(v1, [node])
        assert result == {"n1": 8}

    def test_multiple_nodes_tracked_independently(self):
        n1 = make_node("n1", gpu_count=8)
        n2 = make_node("n2", gpu_count=8)
        pod1 = self._make_running_pod("n1", 4)
        pod2 = self._make_running_pod("n2", 6)
        v1 = self._make_v1_with_pods([pod1, pod2])
        result = compute_node_gpu_availability(v1, [n1, n2])
        assert result["n1"] == 4
        assert result["n2"] == 2


# ---------------------------------------------------------------------------
# check_fragmentation
# ---------------------------------------------------------------------------

class TestCheckFragmentation:
    def _make_pod(self):
        return make_pod()

    def test_fragmentation_detected(self):
        # 2 nodes with 4 GPUs each; pod requests 8 — no single node fits
        nodes = [make_node("n1", gpu_count=8), make_node("n2", gpu_count=8)]
        node_gpu_available = {"n1": 4, "n2": 4}  # total=8, max=4
        pod = self._make_pod()
        result = check_fragmentation(pod, gpu_request=8, gpu_nodes=nodes, node_gpu_available=node_gpu_available)
        assert result is not None
        assert result["reason"] == "GPUFragmentation"
        assert result["confidence"] == "high"

    def test_not_fragmentation_when_single_node_fits(self):
        nodes = [make_node("n1", gpu_count=8)]
        node_gpu_available = {"n1": 8}  # a single node fits the request
        pod = self._make_pod()
        result = check_fragmentation(pod, gpu_request=8, gpu_nodes=nodes, node_gpu_available=node_gpu_available)
        assert result is None

    def test_not_fragmentation_when_total_insufficient(self):
        # total=4, request=8 — just insufficient GPUs, not fragmentation
        nodes = [make_node("n1", gpu_count=8), make_node("n2", gpu_count=8)]
        node_gpu_available = {"n1": 2, "n2": 2}
        pod = self._make_pod()
        result = check_fragmentation(pod, gpu_request=8, gpu_nodes=nodes, node_gpu_available=node_gpu_available)
        assert result is None

    def test_zero_gpu_request_returns_none(self):
        nodes = [make_node("n1", gpu_count=8)]
        node_gpu_available = {"n1": 8}
        pod = self._make_pod()
        result = check_fragmentation(pod, gpu_request=0, gpu_nodes=nodes, node_gpu_available=node_gpu_available)
        assert result is None

    def test_empty_gpu_nodes_returns_none(self):
        pod = self._make_pod()
        result = check_fragmentation(pod, gpu_request=8, gpu_nodes=[], node_gpu_available={})
        assert result is None

    def test_evidence_contains_expected_keys(self):
        nodes = [make_node("n1", gpu_count=8), make_node("n2", gpu_count=8)]
        node_gpu_available = {"n1": 3, "n2": 5}  # total=8, max=5, request=8
        pod = self._make_pod()
        result = check_fragmentation(pod, gpu_request=8, gpu_nodes=nodes, node_gpu_available=node_gpu_available)
        assert result is not None
        ev = result["evidence"]
        assert ev["gpu_request"] == 8
        assert ev["total_available_gpus"] == 8
        assert ev["max_available_on_single_node"] == 5
        assert isinstance(ev["partial_nodes"], list)

    def test_partial_nodes_sorted_descending(self):
        nodes = [make_node(f"n{i}", gpu_count=8) for i in range(3)]
        node_gpu_available = {"n0": 1, "n1": 5, "n2": 3}  # total=9, max=5, request=8
        pod = self._make_pod()
        result = check_fragmentation(pod, gpu_request=8, gpu_nodes=nodes, node_gpu_available=node_gpu_available)
        assert result is not None
        partial = result["evidence"]["partial_nodes"]
        avails = [p["available_gpus"] for p in partial]
        assert avails == sorted(avails, reverse=True)

    def test_partial_nodes_capped_at_five(self):
        nodes = [make_node(f"n{i}", gpu_count=8) for i in range(10)]
        # Each node has 2 GPUs free, total=20, request=8, max=2 → fragmentation
        node_gpu_available = {f"n{i}": 2 for i in range(10)}
        pod = self._make_pod()
        result = check_fragmentation(pod, gpu_request=8, gpu_nodes=nodes, node_gpu_available=node_gpu_available)
        assert result is not None
        assert len(result["evidence"]["partial_nodes"]) <= 5

    def test_recommendation_mentions_totals(self):
        nodes = [make_node("n1", gpu_count=8), make_node("n2", gpu_count=8)]
        node_gpu_available = {"n1": 4, "n2": 4}
        pod = self._make_pod()
        result = check_fragmentation(pod, gpu_request=8, gpu_nodes=nodes, node_gpu_available=node_gpu_available)
        assert "8" in result["recommendation"]  # mentions the gpu_request or total


# ---------------------------------------------------------------------------
# explain_pod with fragmentation
# ---------------------------------------------------------------------------

class TestExplainPodFragmentation:
    """Integration tests verifying fragmentation surfaces through explain_pod."""

    def _make_v1_fragmented(self, nodes):
        """v1 that returns no events and running pods that partially fill each node."""
        v1 = MagicMock()
        # No scheduler events
        event_list = MagicMock()
        event_list.items = []
        v1.list_namespaced_event.return_value = event_list
        # No PVCs
        # Running pods: 4 GPUs per node so no single node has 8 free
        running_pods = []
        for node in nodes:
            p = MagicMock()
            p.status.phase = "Running"
            p.spec.node_name = node.metadata.name
            c = MagicMock()
            c.resources.requests = {"nvidia.com/gpu": "4"}
            p.spec.containers = [c]
            running_pods.append(p)
        pod_list = MagicMock()
        pod_list.items = running_pods
        v1.list_pod_for_all_namespaces.return_value = pod_list
        return v1

    def test_fragmentation_surfaces_in_explain_pod(self):
        nodes = [make_node("n1", gpu_count=8), make_node("n2", gpu_count=8)]
        v1 = self._make_v1_fragmented(nodes)
        pod = make_pod()  # no gates, no taints, no selector
        results = explain_pod(v1, pod, gpu_request=8, gpu_nodes=nodes)
        reasons = [r["reason"] for r in results]
        assert "GPUFragmentation" in reasons

    def test_fragmentation_not_surfaced_when_node_fits(self):
        # One node has all 8 GPUs free — not fragmentation
        nodes = [make_node("n1", gpu_count=8)]
        v1 = MagicMock()
        event_list = MagicMock()
        event_list.items = []
        v1.list_namespaced_event.return_value = event_list
        # No running pods → n1 has 8 free
        pod_list = MagicMock()
        pod_list.items = []
        v1.list_pod_for_all_namespaces.return_value = pod_list
        pod = make_pod()
        results = explain_pod(v1, pod, gpu_request=8, gpu_nodes=nodes)
        reasons = [r["reason"] for r in results]
        assert "GPUFragmentation" not in reasons
