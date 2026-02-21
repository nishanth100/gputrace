"""GPUTrace Summary - Cluster-wide GPU state analysis."""

from collections import Counter
from typing import Dict, List

from kubernetes import client
from kubernetes.client.exceptions import ApiException

from gputrace.core import GPU_RESOURCE_KEY

# Fraction of pending pods that must be SchedulingGated to skip expensive event fetching
_SCHEDULING_GATED_FAST_PATH_THRESHOLD = 0.7

# Maximum number of namespaces to fetch events from in a single summary call
_MAX_NAMESPACES_FOR_EVENT_FETCH = 3


def get_cluster_summary(v1: client.CoreV1Api, skip_events: bool = False) -> Dict:
    """Generate cluster-wide GPU summary.
    
    Args:
        v1: Kubernetes API client
        skip_events: If True, skip expensive event analysis (faster but less detailed)
    """
    
    # Get all nodes
    try:
        nodes = v1.list_node().items
    except ApiException as e:
        raise RuntimeError(f"Kubernetes API error listing nodes (status {e.status}): {e.reason}") from e
    except Exception as e:
        raise RuntimeError(f"Failed to list nodes: {e}") from e
    
    # Calculate total GPU capacity and track instance types
    total_gpus = 0
    gpu_nodes_count = 0
    instance_types = Counter()
    
    for node in nodes:
        cap = node.status.capacity or {}
        node_gpus = int(cap.get(GPU_RESOURCE_KEY, 0))
        if node_gpus > 0:
            total_gpus += node_gpus
            gpu_nodes_count += 1
            
            # Extract instance type from node labels
            labels = node.metadata.labels or {}
            instance_type = (
                labels.get("node.kubernetes.io/instance-type") or
                labels.get("beta.kubernetes.io/instance-type") or
                labels.get("karpenter.sh/capacity-type") or
                "unknown"
            )
            instance_types[instance_type] += 1
    
    # Get all pods
    try:
        pods = v1.list_pod_for_all_namespaces().items
    except ApiException as e:
        raise RuntimeError(f"Kubernetes API error listing pods (status {e.status}): {e.reason}") from e
    except Exception as e:
        raise RuntimeError(f"Failed to list pods: {e}") from e
    
    # Calculate GPU requests by running pods
    running_gpu_requests = 0
    pending_gpu_pods = []
    pending_gpu_requests = 0
    
    for pod in pods:
        gpu_req = 0
        for c in pod.spec.containers:
            if c.resources and c.resources.requests:
                gpu_req += int(c.resources.requests.get(GPU_RESOURCE_KEY, 0))
        
        if gpu_req > 0:
            if pod.status.phase == "Running":
                running_gpu_requests += gpu_req
            elif pod.status.phase == "Pending":
                pending_gpu_pods.append(pod)
                pending_gpu_requests += gpu_req
    
    # Estimate available GPUs (simple calculation)
    estimated_available = max(0, total_gpus - running_gpu_requests)
    
    # Calculate utilization percentage
    utilization_pct = round((running_gpu_requests / total_gpus * 100), 1) if total_gpus > 0 else 0
    
    # Analyze top blocking reasons (skip if requested for performance)
    if skip_events:
        blocking_reasons = analyze_blocking_reasons_fast(pending_gpu_pods)
    else:
        blocking_reasons = analyze_blocking_reasons(v1, pending_gpu_pods)
    
    # Format instance types for output
    instance_type_breakdown = [
        {"instance_type": itype, "node_count": count}
        for itype, count in instance_types.most_common()
    ]
    
    return {
        "total_gpus": total_gpus,
        "gpu_nodes": gpu_nodes_count,
        "instance_types": instance_type_breakdown,
        "gpus_requested_by_running": running_gpu_requests,
        "gpus_requested_by_pending": pending_gpu_requests,
        "estimated_available_gpus": estimated_available,
        "utilization_percent": utilization_pct,
        "pending_gpu_jobs": len(pending_gpu_pods),
        "top_blocking_reasons": blocking_reasons,
    }


def analyze_blocking_reasons_fast(pending_pods: List) -> List[Dict]:
    """Fast analysis without K8s API calls - only checks pod spec.
    
    This is much faster but less detailed than full analysis.
    """
    reason_counts = Counter()
    reason_examples = {}
    
    for pod in pending_pods:
        # Check scheduling gates (no API call needed)
        if getattr(pod.spec, "scheduling_gates", None):
            reason = "SchedulingGated"
        # Check container statuses
        elif pod.status.container_statuses or pod.status.init_container_statuses:
            container_statuses = (pod.status.container_statuses or []) + (pod.status.init_container_statuses or [])
            reason = "Unknown"
            for cs in container_statuses:
                if cs.state and cs.state.waiting:
                    wait_reason = cs.state.waiting.reason
                    if wait_reason in ["ImagePullBackOff", "ErrImagePull"]:
                        reason = "ImagePullBackOff"
                        break
        else:
            reason = "Unknown"
        
        reason_counts[reason] += 1
        if reason not in reason_examples:
            reason_examples[reason] = {
                "pod": pod.metadata.name,
                "namespace": pod.metadata.namespace,
            }
    
    # Return top 5 reasons
    top_reasons = []
    for reason, count in reason_counts.most_common(5):
        top_reasons.append({
            "reason": reason,
            "affected_pods": count,
            "example": reason_examples[reason],
        })
    
    return top_reasons


def analyze_blocking_reasons(v1: client.CoreV1Api, pending_pods: List) -> List[Dict]:
    """Analyze pending pods and return top blocking reasons.
    
    Performance optimized: Fetches all events once instead of per-pod.
    """
    reason_counts = Counter()
    reason_examples = {}
    
    # Fast path: Check scheduling gates first (no API calls needed)
    for pod in pending_pods:
        if getattr(pod.spec, "scheduling_gates", None):
            reason = "SchedulingGated"
            reason_counts[reason] += 1
            if reason not in reason_examples:
                reason_examples[reason] = {
                    "pod": pod.metadata.name,
                    "namespace": pod.metadata.namespace,
                }
    
    # If most pods are SchedulingGated, skip expensive event fetching
    if reason_counts.get("SchedulingGated", 0) > len(pending_pods) * _SCHEDULING_GATED_FAST_PATH_THRESHOLD:
        # More than 70% are gated, return early
        top_reasons = []
        for reason, count in reason_counts.most_common(5):
            top_reasons.append({
                "reason": reason,
                "affected_pods": count,
                "example": reason_examples[reason],
            })
        return top_reasons
    
    # Batch fetch events for remaining pods (only if needed)
    events_cache = {}
    try:
        # Get unique namespaces (limit to avoid timeout)
        namespaces = set(pod.metadata.namespace for pod in pending_pods)
        # Only fetch events for a limited number of namespaces to avoid timeout
        for ns in list(namespaces)[:_MAX_NAMESPACES_FOR_EVENT_FETCH]:
            events = v1.list_namespaced_event(namespace=ns).items
            # Group events by pod name
            for event in events:
                if event.involved_object and event.involved_object.kind == "Pod":
                    pod_name = event.involved_object.name
                    if pod_name not in events_cache:
                        events_cache[pod_name] = []
                    events_cache[pod_name].append(event)
    except Exception:
        # If batch fetch fails, skip event analysis
        events_cache = None
    
    # Analyze remaining pods
    for pod in pending_pods:
        # Skip if already counted as SchedulingGated
        if getattr(pod.spec, "scheduling_gates", None):
            continue
            
        reasons = get_pod_blocking_reasons(v1, pod, events_cache)
        
        for reason in reasons:
            reason_counts[reason] += 1
            if reason not in reason_examples:
                reason_examples[reason] = {
                    "pod": pod.metadata.name,
                    "namespace": pod.metadata.namespace,
                }
    
    # Return top 5 reasons
    top_reasons = []
    for reason, count in reason_counts.most_common(5):
        top_reasons.append({
            "reason": reason,
            "affected_pods": count,
            "example": reason_examples[reason],
        })
    
    return top_reasons


def get_pod_blocking_reasons(v1: client.CoreV1Api, pod, events_cache: Dict = None) -> List[str]:
    """Quick heuristic to identify blocking reasons without full analysis.
    
    Args:
        v1: Kubernetes API client
        pod: Pod object
        events_cache: Optional dict of {pod_name: [events]} to avoid repeated API calls
    """
    reasons = []
    
    # Check scheduling gates
    if getattr(pod.spec, "scheduling_gates", None):
        reasons.append("SchedulingGated")
        return reasons
    
    # Check container statuses for runtime issues
    container_statuses = (pod.status.container_statuses or []) + (pod.status.init_container_statuses or [])
    for cs in container_statuses:
        if cs.state and cs.state.waiting:
            wait_reason = cs.state.waiting.reason
            if wait_reason in ["ImagePullBackOff", "ErrImagePull"]:
                reasons.append("ImagePullBackOff")
            elif wait_reason == "CreateContainerConfigError":
                wait_msg = (cs.state.waiting.message or "").lower()
                reasons.append("ConfigMapNotFound" if "configmap" in wait_msg else "SecretNotFound")
    
    # Check scheduler events (use cache if provided)
    try:
        if events_cache and pod.metadata.name in events_cache:
            pod_events = events_cache[pod.metadata.name]
        else:
            events = v1.list_namespaced_event(
                namespace=pod.metadata.namespace,
                field_selector=f"involvedObject.name={pod.metadata.name}"
            ).items
            pod_events = events
        
        for e in pod_events:
            if e.reason == "FailedScheduling" and e.message:
                msg = e.message.lower()
                if "taint" in msg:
                    reasons.append("TaintMismatch")
                if "didn't match" in msg or "didnt match" in msg:
                    reasons.append("NodeAffinityMismatch")
                if "insufficient nvidia.com/gpu" in msg or "insufficient gpu" in msg:
                    reasons.append("InsufficientGPUs")
                if "insufficient memory" in msg:
                    reasons.append("InsufficientMemory")
                break
    except Exception:
        pass
    
    # Fallback if no specific reason found
    if not reasons:
        reasons.append("Unknown")
    
    return reasons
