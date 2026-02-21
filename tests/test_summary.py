"""Tests for gputrace.summary - cluster-wide GPU state analysis."""

from collections import Counter
from unittest.mock import MagicMock

import pytest
from kubernetes.client.exceptions import ApiException

from gputrace.summary import (
    analyze_blocking_reasons_fast,
    get_cluster_summary,
    get_pod_blocking_reasons,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_pod(
    name="pod-1",
    namespace="default",
    phase="Pending",
    gpu_requests=8,
    scheduling_gates=None,
    container_statuses=None,
    init_container_statuses=None,
):
    pod = MagicMock()
    pod.metadata.name = name
    pod.metadata.namespace = namespace
    pod.status.phase = phase
    pod.status.container_statuses = container_statuses or []
    pod.status.init_container_statuses = init_container_statuses or []
    pod.spec.scheduling_gates = scheduling_gates

    container = MagicMock()
    container.resources.requests = {"nvidia.com/gpu": str(gpu_requests)}
    pod.spec.containers = [container]
    return pod


def make_node(name="gpu-node-1", labels=None, gpu_count=8):
    node = MagicMock()
    node.metadata.name = name
    node.metadata.labels = labels or {}
    node.status.capacity = {"nvidia.com/gpu": str(gpu_count)}
    return node


def make_cs(waiting_reason=None, waiting_message=""):
    cs = MagicMock()
    if waiting_reason:
        cs.state.waiting.reason = waiting_reason
        cs.state.waiting.message = waiting_message
    else:
        cs.state.waiting = None
    return cs


def make_event(pod_name, reason="FailedScheduling", message=""):
    e = MagicMock()
    e.involved_object.kind = "Pod"
    e.involved_object.name = pod_name
    e.reason = reason
    e.message = message
    return e


def make_v1(nodes=None, pods=None, events_by_ns=None):
    v1 = MagicMock()

    node_list = MagicMock()
    node_list.items = nodes or []
    v1.list_node.return_value = node_list

    pod_list = MagicMock()
    pod_list.items = pods or []
    v1.list_pod_for_all_namespaces.return_value = pod_list

    # list_namespaced_event returns empty by default
    event_list = MagicMock()
    event_list.items = []
    v1.list_namespaced_event.return_value = event_list

    return v1


# ---------------------------------------------------------------------------
# analyze_blocking_reasons_fast
# ---------------------------------------------------------------------------

class TestAnalyzeBlockingReasonsFast:
    def test_empty_pods_returns_empty(self):
        assert analyze_blocking_reasons_fast([]) == []

    def test_scheduling_gated_pods(self):
        gate = MagicMock()
        gate.name = "example.com/gate"
        pod = make_pod(scheduling_gates=[gate])
        results = analyze_blocking_reasons_fast([pod])
        assert len(results) == 1
        assert results[0]["reason"] == "SchedulingGated"
        assert results[0]["affected_pods"] == 1

    def test_multiple_gated_pods_counted(self):
        gate = MagicMock()
        pods = [make_pod(name=f"pod-{i}", scheduling_gates=[gate]) for i in range(5)]
        results = analyze_blocking_reasons_fast(pods)
        gated = next(r for r in results if r["reason"] == "SchedulingGated")
        assert gated["affected_pods"] == 5

    def test_image_pull_backoff_detected(self):
        cs = make_cs(waiting_reason="ImagePullBackOff")
        pod = make_pod(container_statuses=[cs])
        results = analyze_blocking_reasons_fast([pod])
        assert any(r["reason"] == "ImagePullBackOff" for r in results)

    def test_unknown_for_pod_without_statuses(self):
        pod = make_pod()  # no container statuses, no scheduling gates
        results = analyze_blocking_reasons_fast([pod])
        assert any(r["reason"] == "Unknown" for r in results)

    def test_example_pod_recorded(self):
        gate = MagicMock()
        pod = make_pod(name="my-pod", namespace="kube-system", scheduling_gates=[gate])
        results = analyze_blocking_reasons_fast([pod])
        gated = next(r for r in results if r["reason"] == "SchedulingGated")
        assert gated["example"]["pod"] == "my-pod"
        assert gated["example"]["namespace"] == "kube-system"

    def test_returns_at_most_five_reasons(self):
        # Create 6 distinct "Unknown" pods and 1 gated pod — still max 5 unique reasons returned
        gate = MagicMock()
        pods = [make_pod(name=f"pod-{i}") for i in range(6)]  # all Unknown
        pods.append(make_pod(name="gated", scheduling_gates=[gate]))
        results = analyze_blocking_reasons_fast(pods)
        assert len(results) <= 5


# ---------------------------------------------------------------------------
# get_pod_blocking_reasons
# ---------------------------------------------------------------------------

class TestGetPodBlockingReasons:
    def test_scheduling_gated_returns_early(self):
        gate = MagicMock()
        pod = make_pod(scheduling_gates=[gate])
        reasons = get_pod_blocking_reasons(MagicMock(), pod, events_cache={})
        assert reasons == ["SchedulingGated"]

    def test_image_pull_backoff_from_container_status(self):
        cs = make_cs(waiting_reason="ImagePullBackOff")
        pod = make_pod(container_statuses=[cs])
        reasons = get_pod_blocking_reasons(MagicMock(), pod, events_cache={})
        assert "ImagePullBackOff" in reasons

    def test_err_image_pull_from_container_status(self):
        cs = make_cs(waiting_reason="ErrImagePull")
        pod = make_pod(container_statuses=[cs])
        reasons = get_pod_blocking_reasons(MagicMock(), pod, events_cache={})
        assert "ImagePullBackOff" in reasons

    def test_config_map_error(self):
        cs = make_cs(waiting_reason="CreateContainerConfigError", waiting_message="configmap 'my-config' not found")
        pod = make_pod(container_statuses=[cs])
        reasons = get_pod_blocking_reasons(MagicMock(), pod, events_cache={})
        assert "ConfigMapNotFound" in reasons

    def test_secret_error(self):
        cs = make_cs(waiting_reason="CreateContainerConfigError", waiting_message="secret 'my-secret' not found")
        pod = make_pod(container_statuses=[cs])
        reasons = get_pod_blocking_reasons(MagicMock(), pod, events_cache={})
        assert "SecretNotFound" in reasons

    def test_taint_from_event_cache(self):
        event = make_event(
            pod_name="test-pod",
            reason="FailedScheduling",
            message="0/3 nodes available: 3 node(s) had untolerated taint {gpu: true}"
        )
        pod = make_pod(name="test-pod")
        cache = {"test-pod": [event]}
        reasons = get_pod_blocking_reasons(MagicMock(), pod, events_cache=cache)
        assert "TaintMismatch" in reasons

    def test_affinity_mismatch_from_event_cache(self):
        event = make_event(
            pod_name="test-pod",
            reason="FailedScheduling",
            message="0/5 nodes available: 5 node(s) didn't match Pod's node affinity/selector"
        )
        pod = make_pod(name="test-pod")
        cache = {"test-pod": [event]}
        reasons = get_pod_blocking_reasons(MagicMock(), pod, events_cache=cache)
        assert "NodeAffinityMismatch" in reasons

    def test_insufficient_gpus_from_event_cache(self):
        event = make_event(
            pod_name="test-pod",
            reason="FailedScheduling",
            message="0/10 nodes available: 10 Insufficient nvidia.com/gpu"
        )
        pod = make_pod(name="test-pod")
        cache = {"test-pod": [event]}
        reasons = get_pod_blocking_reasons(MagicMock(), pod, events_cache=cache)
        assert "InsufficientGPUs" in reasons

    def test_insufficient_memory_from_event_cache(self):
        event = make_event(
            pod_name="test-pod",
            reason="FailedScheduling",
            message="0/4 nodes available: 4 Insufficient memory"
        )
        pod = make_pod(name="test-pod")
        cache = {"test-pod": [event]}
        reasons = get_pod_blocking_reasons(MagicMock(), pod, events_cache=cache)
        assert "InsufficientMemory" in reasons

    def test_no_event_cache_hit_falls_back_to_api(self):
        v1 = MagicMock()
        event_list = MagicMock()
        event = make_event(
            pod_name="test-pod",
            reason="FailedScheduling",
            message="0/1 nodes available: 1 Insufficient nvidia.com/gpu"
        )
        event_list.items = [event]
        v1.list_namespaced_event.return_value = event_list

        pod = make_pod(name="test-pod")
        # Empty cache - should call v1 API
        reasons = get_pod_blocking_reasons(v1, pod, events_cache={})
        assert "InsufficientGPUs" in reasons

    def test_fallback_to_unknown(self):
        pod = make_pod(name="test-pod")
        reasons = get_pod_blocking_reasons(MagicMock(), pod, events_cache={"test-pod": []})
        assert "Unknown" in reasons


# ---------------------------------------------------------------------------
# get_cluster_summary
# ---------------------------------------------------------------------------

class TestGetClusterSummary:
    def test_empty_cluster(self):
        v1 = make_v1(nodes=[], pods=[])
        summary = get_cluster_summary(v1, skip_events=True)
        assert summary["total_gpus"] == 0
        assert summary["gpu_nodes"] == 0
        assert summary["pending_gpu_jobs"] == 0
        assert summary["utilization_percent"] == 0

    def test_total_gpus_counted(self):
        nodes = [
            make_node("node-1", gpu_count=8),
            make_node("node-2", gpu_count=8),
        ]
        v1 = make_v1(nodes=nodes, pods=[])
        summary = get_cluster_summary(v1, skip_events=True)
        assert summary["total_gpus"] == 16
        assert summary["gpu_nodes"] == 2

    def test_non_gpu_nodes_excluded(self):
        gpu_node = make_node("gpu-1", gpu_count=8)
        cpu_node = make_node("cpu-1", gpu_count=0)
        v1 = make_v1(nodes=[gpu_node, cpu_node], pods=[])
        summary = get_cluster_summary(v1, skip_events=True)
        assert summary["total_gpus"] == 8
        assert summary["gpu_nodes"] == 1

    def test_running_pods_counted_in_requests(self):
        node = make_node(gpu_count=8)
        pod = make_pod(phase="Running", gpu_requests=8)
        v1 = make_v1(nodes=[node], pods=[pod])
        summary = get_cluster_summary(v1, skip_events=True)
        assert summary["gpus_requested_by_running"] == 8
        assert summary["gpus_requested_by_pending"] == 0

    def test_pending_pods_counted(self):
        node = make_node(gpu_count=8)
        pod = make_pod(phase="Pending", gpu_requests=8)
        v1 = make_v1(nodes=[node], pods=[pod])
        summary = get_cluster_summary(v1, skip_events=True)
        assert summary["pending_gpu_jobs"] == 1
        assert summary["gpus_requested_by_pending"] == 8

    def test_utilization_percent_calculated(self):
        node = make_node(gpu_count=10)
        running_pod = make_pod(name="run", phase="Running", gpu_requests=7)
        v1 = make_v1(nodes=[node], pods=[running_pod])
        summary = get_cluster_summary(v1, skip_events=True)
        assert summary["utilization_percent"] == 70.0

    def test_estimated_available_gpus(self):
        node = make_node(gpu_count=10)
        running_pod = make_pod(name="run", phase="Running", gpu_requests=6)
        v1 = make_v1(nodes=[node], pods=[running_pod])
        summary = get_cluster_summary(v1, skip_events=True)
        assert summary["estimated_available_gpus"] == 4

    def test_estimated_available_never_negative(self):
        # More GPUs requested than total (overcommit scenario)
        node = make_node(gpu_count=4)
        running_pod = make_pod(name="run", phase="Running", gpu_requests=8)
        v1 = make_v1(nodes=[node], pods=[running_pod])
        summary = get_cluster_summary(v1, skip_events=True)
        assert summary["estimated_available_gpus"] == 0

    def test_instance_types_breakdown(self):
        node1 = make_node("n1", labels={"node.kubernetes.io/instance-type": "p4d.24xlarge"}, gpu_count=8)
        node2 = make_node("n2", labels={"node.kubernetes.io/instance-type": "p4d.24xlarge"}, gpu_count=8)
        node3 = make_node("n3", labels={"node.kubernetes.io/instance-type": "g5.48xlarge"}, gpu_count=8)
        v1 = make_v1(nodes=[node1, node2, node3], pods=[])
        summary = get_cluster_summary(v1, skip_events=True)
        instance_map = {it["instance_type"]: it["node_count"] for it in summary["instance_types"]}
        assert instance_map["p4d.24xlarge"] == 2
        assert instance_map["g5.48xlarge"] == 1

    def test_skip_events_returns_fast_blocking_reasons(self):
        gate = MagicMock()
        pod = make_pod(scheduling_gates=[gate])
        v1 = make_v1(pods=[pod])
        summary = get_cluster_summary(v1, skip_events=True)
        # Should still return blocking reasons via fast path
        assert isinstance(summary["top_blocking_reasons"], list)

    def test_list_node_api_exception_raises_runtime_error(self):
        v1 = MagicMock()
        v1.list_node.side_effect = ApiException(status=403, reason="Forbidden")
        with pytest.raises(RuntimeError, match="403"):
            get_cluster_summary(v1, skip_events=True)

    def test_list_node_connection_error_raises_runtime_error(self):
        v1 = MagicMock()
        v1.list_node.side_effect = Exception("connection refused")
        with pytest.raises(RuntimeError, match="Failed to list nodes"):
            get_cluster_summary(v1, skip_events=True)

    def test_list_pods_api_exception_raises_runtime_error(self):
        node = make_node(gpu_count=8)
        v1 = make_v1(nodes=[node])
        v1.list_pod_for_all_namespaces.side_effect = ApiException(status=403, reason="Forbidden")
        with pytest.raises(RuntimeError, match="403"):
            get_cluster_summary(v1, skip_events=True)

    def test_list_pods_connection_error_raises_runtime_error(self):
        node = make_node(gpu_count=8)
        v1 = make_v1(nodes=[node])
        v1.list_pod_for_all_namespaces.side_effect = Exception("timeout")
        with pytest.raises(RuntimeError, match="Failed to list pods"):
            get_cluster_summary(v1, skip_events=True)

    def test_returned_keys_present(self):
        v1 = make_v1()
        summary = get_cluster_summary(v1, skip_events=True)
        expected_keys = {
            "total_gpus", "gpu_nodes", "instance_types",
            "gpus_requested_by_running", "gpus_requested_by_pending",
            "estimated_available_gpus", "utilization_percent",
            "pending_gpu_jobs", "top_blocking_reasons",
        }
        assert expected_keys.issubset(summary.keys())
