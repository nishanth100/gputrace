#!/usr/bin/env python3
"""GPUTrace Job Explainer - Diagnose why GPU pods are pending or failing."""

import re
from typing import Dict, List, Optional, Tuple

from kubernetes import client, config
from kubernetes.client.exceptions import ApiException


# -----------------------------
# Recommendation templates
# -----------------------------

RECOMMENDATIONS = {
    "TaintMismatch": "Add the required toleration(s) for the taint shown, or target a compatible node pool.",
    "NodeAffinityMismatch": "Relax or correct node affinity/selector constraints.",
    "NodeSelectorMismatch": "Relax or correct nodeSelector constraints.",
    "InsufficientGPUs": "Reduce GPU request or wait for GPUs to free. If GPUs exist but no single node fits, this may be fragmentation.",
    "GPUFragmentation": "The cluster has enough free GPUs in aggregate but no single node can satisfy the request. Consolidate workloads to free up full nodes, or reduce the GPU request.",
    "InsufficientMemory": "Reduce memory request/limit or use nodes with more memory.",
    "InsufficientHugePages": "Reduce hugepages request or schedule onto nodes configured with required hugepages.",
    "InsufficientEFA": "Schedule onto nodes with EFA available or reduce EFA requirements.",
    "InsufficientResource": "Reduce resource requests or use nodes with more capacity.",
    "SchedulerClause": "Check scheduler clause details; constraints or capacity are preventing scheduling.",
}


# -----------------------------
# Models
# -----------------------------

def explanation(reason: str, confidence: str, evidence: Dict, recommendation: str) -> Dict:
    return {
        "reason": reason,
        "confidence": confidence,
        "evidence": evidence,
        "recommendation": recommendation,
    }


# -----------------------------
# Constants
# -----------------------------

GPU_RESOURCE_KEY = "nvidia.com/gpu"

REASON_PRIORITY = {
    # Pre-scheduler / hard blocks
    "SchedulingGated": 0,
    # Runtime issues (prevent pod from starting even if scheduled)
    "ImagePullBackOff": 5,
    "PVCNotBound": 6,
    "ConfigMapNotFound": 7,
    "SecretNotFound": 8,
    # Most actionable common blocks
    "TaintMismatch": 10,
    "NodeAffinityMismatch": 20,
    "NodeSelectorMismatch": 25,
    # Capacity constraints
    "InsufficientGPUs": 30,
    "GPUFragmentation": 32,
    "InsufficientMemory": 35,
    "InsufficientHugePages": 40,
    "InsufficientEFA": 45,
    "InsufficientResource": 50,
    # Info / fallback
    "SchedulerBlocked": 70,
    "SchedulerClause": 80,
    "PreemptionInfo": 90,
    "Unknown": 100,
}


# -----------------------------
# Scheduler message parser
# -----------------------------

def parse_failed_scheduling_message(msg: str):
    """
    Parse kube-scheduler FailedScheduling style messages like:
    '0/710 nodes are available: 250 Insufficient vpc.amazonaws.com/efa,
     3 node(s) had untolerated taint {healthy: false},
     307 node(s) didn't match Pod's node affinity/selector,
     321 Insufficient memory, 399 Insufficient hugepages-2Mi, ...'
    Returns list of dicts: [{reason, count, detail}, ...]
    """
    if not msg:
        return []
    # Try to isolate the part after ':' so we only parse the reasons list
    parts = msg.split(":", 1)
    reasons_blob = parts[1] if len(parts) == 2 else msg
    reasons_blob = reasons_blob.strip()
    # Split on commas, but keep each clause
    clauses = [c.strip().rstrip(".") for c in reasons_blob.split(",") if c.strip()]
    results = []
    # Helpers
    def add(reason, count=None, detail=None):
        results.append({
            "reason": reason,
            "count": count,
            "detail": detail
        })
    for c in clauses:
        low = c.lower()
        # Common: "<num> Insufficient <resource>"
        m = re.match(r"(?P<count>\d+)\s+Insufficient\s+(?P<res>.+)$", c, flags=re.IGNORECASE)
        if m:
            count = int(m.group("count"))
            res = m.group("res").strip()
            # Map resource to reason
            if res in ["nvidia.com/gpu", "gpu"]:
                add("InsufficientGPUs", count=count, detail=f"Insufficient {res}")
            elif res == "memory":
                add("InsufficientMemory", count=count, detail="Insufficient memory")
            elif res.startswith("hugepages"):
                add("InsufficientHugePages", count=count, detail=f"Insufficient {res}")
            elif "efa" in res:
                add("InsufficientEFA", count=count, detail=f"Insufficient {res}")
            else:
                add("InsufficientResource", count=count, detail=f"Insufficient {res}")
            continue
        # Taints: "<num> node(s) had untolerated taint {key: value}"
        if "had untolerated taint" in low:
            m = re.match(r"(?P<count>\d+)\s+node\(s\)\s+had\s+untolerated\s+taint\s+\{(?P<taint>.+)\}$", c, flags=re.IGNORECASE)
            if m:
                add("TaintMismatch", count=int(m.group("count")), detail=f"untolerated taint {{{m.group('taint')}}}")
            else:
                add("TaintMismatch", count=None, detail=c)
            continue
        # Selector / affinity mismatch
        if "didn't match pod's node affinity/selector" in low or "didnt match pod's node affinity/selector" in low:
            m = re.match(r"(?P<count>\d+)\s+node\(s\)\s+didn'?t\s+match\s+Pod's\s+node\s+affinity/selector$", c, flags=re.IGNORECASE)
            if m:
                add("NodeAffinityMismatch", count=int(m.group("count")), detail="didn't match node affinity/selector")
            else:
                add("NodeAffinityMismatch", count=None, detail=c)
            continue
        if "didn't match node selector" in low:
            # some clusters use this wording
            add("NodeSelectorMismatch", count=None, detail=c)
            continue
        # Preemption info (not a blocker reason, but useful metadata)
        if low.startswith("preemption:"):
            add("PreemptionInfo", count=None, detail=c)
            continue
        # Fallback: keep as unknown scheduler clause (for future mapping)
        add("SchedulerClause", count=None, detail=c)
    return results


# -----------------------------
# Kubernetes helpers
# -----------------------------

def load_k8s() -> None:
    """Load Kubernetes configuration from kubeconfig or in-cluster."""
    try:
        config.load_kube_config()
    except Exception:
        config.load_incluster_config()


def get_pending_gpu_pods(v1: client.CoreV1Api) -> List[Tuple]:
    """Get all pending pods that request GPUs."""
    try:
        pods = v1.list_pod_for_all_namespaces().items
    except ApiException as e:
        raise RuntimeError(f"Kubernetes API error listing pods (status {e.status}): {e.reason}") from e
    except Exception as e:
        raise RuntimeError(f"Failed to list pods: {e}") from e
    result = []

    for pod in pods:
        if pod.status.phase != "Pending":
            continue

        gpu_req = 0
        for c in pod.spec.containers:
            if c.resources and c.resources.requests:
                gpu_req += int(c.resources.requests.get(GPU_RESOURCE_KEY, 0))

        if gpu_req > 0:
            result.append((pod, gpu_req))

    return result


def get_gpu_nodes(v1: client.CoreV1Api) -> List:
    """Get all nodes with GPU capacity."""
    try:
        nodes = v1.list_node().items
    except ApiException as e:
        raise RuntimeError(f"Kubernetes API error listing nodes (status {e.status}): {e.reason}") from e
    except Exception as e:
        raise RuntimeError(f"Failed to list nodes: {e}") from e
    gpu_nodes = []

    for node in nodes:
        cap = node.status.capacity or {}
        if int(cap.get(GPU_RESOURCE_KEY, 0)) > 0:
            gpu_nodes.append(node)

    return gpu_nodes


def get_pod(v1: client.CoreV1Api, namespace: str, name: str):
    try:
        return v1.read_namespaced_pod(name=name, namespace=namespace)
    except ApiException as e:
        if e.status == 404:
            raise RuntimeError(f"Pod '{name}' not found in namespace '{namespace}'") from e
        raise RuntimeError(f"Kubernetes API error fetching pod (status {e.status}): {e.reason}") from e
    except Exception as e:
        raise RuntimeError(f"Failed to fetch pod '{name}': {e}") from e


# -----------------------------
# Diagnostic checks
# -----------------------------

def check_taint_mismatch(pod, gpu_nodes) -> Optional[Dict]:
    pod_tolerations = pod.spec.tolerations or []

    blocking_taints = []

    for node in gpu_nodes:
        taints = node.spec.taints or []
        for taint in taints:
            if taint.effect not in ["NoSchedule", "NoExecute"]:
                continue

            tolerated = False
            for tol in pod_tolerations:
                if tol.key == taint.key and (tol.effect is None or tol.effect == taint.effect):
                    tolerated = True
                    break

            if not tolerated:
                blocking_taints.append({
                    "node": node.metadata.name,
                    "taint": f"{taint.key}={taint.value}:{taint.effect}"
                })

    if blocking_taints:
        return explanation(
            reason="TaintMismatch",
            confidence="high",
            evidence={
                "blocking_taints": blocking_taints[:5],
                "blocked_nodes_count": len(blocking_taints),
            },
            recommendation="Add required tolerations or submit to an untainted GPU pool."
        )

    return None


# -----------------------------
# Check 2: Fragmentation / oversized request
# -----------------------------

def compute_node_gpu_availability(v1: client.CoreV1Api, gpu_nodes: List) -> Dict[str, int]:
    """
    Compute per-node available GPU count = capacity minus GPUs allocated by running pods.
    Returns {node_name: available_gpus}.
    """
    node_capacity: Dict[str, int] = {}
    for node in gpu_nodes:
        cap = int((node.status.capacity or {}).get(GPU_RESOURCE_KEY, 0))
        node_capacity[node.metadata.name] = cap

    node_used: Dict[str, int] = {name: 0 for name in node_capacity}

    try:
        pods = v1.list_pod_for_all_namespaces().items
    except Exception:
        # Best-effort: if we can't list pods treat all capacity as available
        return node_capacity.copy()

    for pod in pods:
        if pod.status.phase != "Running":
            continue
        node_name = pod.spec.node_name
        if node_name not in node_used:
            continue
        for c in pod.spec.containers:
            if c.resources and c.resources.requests:
                node_used[node_name] += int(c.resources.requests.get(GPU_RESOURCE_KEY, 0))

    return {name: max(0, node_capacity[name] - node_used[name]) for name in node_capacity}


def check_fragmentation(
    pod,
    gpu_request: int,
    gpu_nodes: List,
    node_gpu_available: Dict[str, int],
) -> Optional[Dict]:
    """
    Detect GPU fragmentation: enough GPUs exist in aggregate, but no single node
    has enough free GPUs to satisfy the request.
    """
    if not gpu_nodes or gpu_request <= 0 or not node_gpu_available:
        return None

    total_available = sum(node_gpu_available.values())
    max_available = max(node_gpu_available.values())

    if total_available < gpu_request:
        # Not fragmentation - just genuinely insufficient GPUs cluster-wide
        return None

    if max_available >= gpu_request:
        # At least one node can satisfy the full request - not fragmentation
        return None

    # Fragmentation confirmed: enough in aggregate but scattered across nodes
    partial_nodes = [
        {"node": name, "available_gpus": avail}
        for name, avail in sorted(node_gpu_available.items(), key=lambda x: -x[1])
        if avail > 0
    ]
    return explanation(
        reason="GPUFragmentation",
        confidence="high",
        evidence={
            "gpu_request": gpu_request,
            "total_available_gpus": total_available,
            "max_available_on_single_node": max_available,
            "partial_nodes": partial_nodes[:5],
        },
        recommendation=(
            f"The cluster has {total_available} free GPUs in aggregate, but no single node "
            f"has {gpu_request} available (max on any node: {max_available}). "
            "Consolidate workloads to free up full nodes, or reduce the GPU request."
        ),
    )


# -----------------------------
# Check 3: NodeSelector mismatch
# -----------------------------

def check_node_selector(pod, gpu_nodes) -> Optional[Dict]:
    selector = pod.spec.node_selector
    if not selector:
        return None

    matching = 0
    for node in gpu_nodes:
        labels = node.metadata.labels or {}
        if all(labels.get(k) == v for k, v in selector.items()):
            matching += 1

    if matching == 0:
        return explanation(
            reason="NodeSelectorMismatch",
            confidence="high",
            evidence={
                "nodeSelector": selector,
                "matching_gpu_nodes": 0,
            },
            recommendation="Relax or correct nodeSelector constraints."
        )

    return None


# -----------------------------
# Check: Runtime issues
# -----------------------------

def check_runtime_issues(v1: client.CoreV1Api, pod) -> List[Dict]:
    """
    Check for runtime issues that prevent pod from starting:
    - ImagePullBackOff / ErrImagePull
    - Pending PVCs
    - Missing ConfigMaps/Secrets
    """
    issues = []

    # Check container statuses
    container_statuses = (pod.status.container_statuses or []) + (pod.status.init_container_statuses or [])
    for cs in container_statuses:
        if cs.state and cs.state.waiting:
            reason = cs.state.waiting.reason
            msg = cs.state.waiting.message or ""

            if reason in ["ImagePullBackOff", "ErrImagePull"]:
                issues.append(explanation(
                    reason="ImagePullBackOff",
                    confidence="high",
                    evidence={
                        "container": cs.name,
                        "image": cs.image,
                        "message": msg,
                    },
                    recommendation="Check image name, registry credentials, and network connectivity. Verify the image exists and is accessible."
                ))
            elif reason == "CreateContainerConfigError":
                issues.append(explanation(
                    reason="ConfigMapNotFound" if "configmap" in msg.lower() else "SecretNotFound",
                    confidence="high",
                    evidence={
                        "container": cs.name,
                        "message": msg,
                    },
                    recommendation="Ensure referenced ConfigMaps and Secrets exist in the pod's namespace."
                ))

    # Check PVC status
    if pod.spec.volumes:
        for vol in pod.spec.volumes:
            if vol.persistent_volume_claim:
                pvc_name = vol.persistent_volume_claim.claim_name
                try:
                    pvc = v1.read_namespaced_persistent_volume_claim(name=pvc_name, namespace=pod.metadata.namespace)
                    if pvc.status.phase != "Bound":
                        issues.append(explanation(
                            reason="PVCNotBound",
                            confidence="high",
                            evidence={
                                "pvc_name": pvc_name,
                                "pvc_status": pvc.status.phase,
                            },
                            recommendation="Check PVC status and StorageClass. Ensure sufficient storage capacity and proper provisioner configuration."
                        ))
                except Exception:
                    pass

    return issues


def check_scheduler_events(v1: client.CoreV1Api, pod) -> List[Dict]:
    """Parse scheduler events and extract blocking reasons."""
    try:
        events = v1.list_namespaced_event(namespace=pod.metadata.namespace).items
    except Exception:
        return []
    pod_events = []
    for e in events:
        obj = e.involved_object
        if obj and obj.kind == "Pod" and obj.name == pod.metadata.name:
            pod_events.append(e)
    # Collect messages that look scheduling related
    sched_msgs = []
    for e in pod_events:
        if e.reason and "schedul" in e.reason.lower():
            if e.message:
                sched_msgs.append(e.message)
        elif e.message and ("0/" in e.message or "node(s)" in e.message.lower()):
            sched_msgs.append(e.message)
    if not sched_msgs:
        return []
    msg = sched_msgs[-1]
    parsed = parse_failed_scheduling_message(msg)
    if not parsed:
        return [explanation(
            reason="SchedulerBlocked",
            confidence="medium",
            evidence={"scheduler_message": msg},
            recommendation="Check scheduling constraints and resource availability."
        )]
    explanations = []
    for item in parsed:
        r = item["reason"]
        if r == "PreemptionInfo":
            # keep it as metadata (or skip). We'll include as low-priority info.
            explanations.append(explanation(
                reason="PreemptionInfo",
                confidence="medium",
                evidence={"detail": item["detail"]},
                recommendation="Informational: preemption notes from scheduler."
            ))
            continue
        # build a nice evidence block
        evidence = {
            "scheduler_message": msg,
            "clause": item["detail"],
        }
        if item["count"] is not None:
            evidence["affected_nodes_count"] = item["count"]
        # recommendation per reason
        rec = RECOMMENDATIONS.get(r, "Check scheduler message for details.")
        explanations.append(explanation(
            reason=r,
            confidence="high" if r not in ["SchedulerClause"] else "medium",
            evidence=evidence,
            recommendation=rec
        ))
    # Sort by priority (lower is better), then by affected node count (higher first)
    def sort_key(expl):
        pr = REASON_PRIORITY.get(expl["reason"], 999)
        cnt = expl.get("evidence", {}).get("affected_nodes_count")
        cnt = cnt if isinstance(cnt, int) else -1
        return (pr, -cnt)
    explanations.sort(key=sort_key)
    return explanations


# -----------------------------
# Known scheduling gate controllers (indexed by domain)
# -----------------------------

_KNOWN_GATE_CONTROLLERS: Dict[str, Dict] = {
    "karpenter.sh": {
        "controller": "Karpenter",
        "likely_reason": "Karpenter is provisioning a node that satisfies this pod's resource and selector requirements.",
        "recommendation": (
            "Check Karpenter NodePool/EC2NodeClass resources and Karpenter controller logs. "
            "Verify the pod's resource requests and node selectors match an available NodePool. "
            "Run: kubectl get nodepools && kubectl logs -n kube-system -l app.kubernetes.io/name=karpenter"
        ),
    },
    "volcano.sh": {
        "controller": "Volcano Gang Scheduler",
        "likely_reason": "Waiting for the Volcano PodGroup to reach its minMember threshold before scheduling the gang.",
        "recommendation": (
            "Check the Volcano PodGroup status in this namespace. "
            "Ensure all pods in the group are created and the minMember count is reachable. "
            "Run: kubectl get podgroups -n <namespace> && kubectl describe podgroup <name> -n <namespace>"
        ),
    },
    "scheduling.sigs.k8s.io": {
        "controller": "Coscheduler (Gang Scheduler)",
        "likely_reason": "Waiting for the PodGroup to reach minMember before all pods in the group are scheduled together.",
        "recommendation": (
            "Check the PodGroup status. Ensure all co-scheduled pods exist and minMember is satisfied. "
            "Run: kubectl get podgroups -n <namespace> && kubectl describe podgroup <name> -n <namespace>"
        ),
    },
    "batch.kubernetes.io": {
        "controller": "Kubernetes Batch / JobSet",
        "likely_reason": "Waiting for the batch controller to validate job readiness and clear the gate.",
        "recommendation": (
            "Check the owning Job or JobSet status and ensure it is not suspended. "
            "Run: kubectl describe job <job-name> -n <namespace>"
        ),
    },
    "alpha.jobset.sigs.k8s.io": {
        "controller": "JobSet Controller",
        "likely_reason": "Waiting for the JobSet controller to clear the gate after validating all replicated jobs.",
        "recommendation": (
            "Check the JobSet status and ensure it is not suspended and all child jobs are active. "
            "Run: kubectl describe jobset -n <namespace>"
        ),
    },
}


def _analyze_gate_name(gate_name: str) -> Dict:
    """
    Parse a scheduling gate name and return controller metadata.
    Gate names follow the convention: <domain>/<name> (e.g., karpenter.sh/do-not-disrupt).
    """
    domain = gate_name.split("/")[0] if "/" in gate_name else gate_name

    # Exact domain match
    if domain in _KNOWN_GATE_CONTROLLERS:
        info = _KNOWN_GATE_CONTROLLERS[domain]
        return {"gate": gate_name, "controller": info["controller"],
                "likely_reason": info["likely_reason"], "recommendation": info["recommendation"]}

    # Suffix match for subdomains (e.g., internal.karpenter.sh matches karpenter.sh)
    for known_domain, info in _KNOWN_GATE_CONTROLLERS.items():
        if domain.endswith("." + known_domain):
            return {"gate": gate_name, "controller": info["controller"],
                    "likely_reason": info["likely_reason"], "recommendation": info["recommendation"]}

    # Unknown / custom controller
    return {
        "gate": gate_name,
        "controller": f"Custom controller ({domain})",
        "likely_reason": (
            f"A controller managing domain '{domain}' set this gate and must clear it before scheduling proceeds."
        ),
        "recommendation": (
            f"Identify the controller responsible for gate '{gate_name}'. "
            f"Search for CRDs, controllers, or admission webhooks registered under '{domain}'. "
            "Check its pod logs and CRD status."
        ),
    }


def check_scheduling_gates(v1: client.CoreV1Api, pod) -> Optional[Dict]:
    """
    Detect scheduling gates and identify the responsible controller(s).
    Returns a SchedulingGated explanation with per-gate controller analysis,
    owner reference, and recent pod events for context.
    """
    gates = []
    if getattr(pod.spec, "scheduling_gates", None):
        gates = [g.name for g in pod.spec.scheduling_gates if getattr(g, "name", None)]

    conds = pod.status.conditions or []
    for c in conds:
        if c.type == "PodScheduled" and str(c.status).lower() == "false":
            reason = (c.reason or "").strip()
            msg = (c.message or "").strip()
            if reason == "SchedulingGated" or "scheduling gate" in msg.lower() or "scheduling gates" in msg.lower():
                # Identify the controller(s) behind each gate
                gate_analysis = [_analyze_gate_name(g) for g in gates]

                # Owner reference (no extra K8s call — data is in the pod object)
                owner = None
                if pod.metadata.owner_references:
                    ref = pod.metadata.owner_references[0]
                    owner = {"kind": ref.kind, "name": ref.name}

                # Fetch recent pod events for live context
                recent_events: List[str] = []
                try:
                    events = v1.list_namespaced_event(namespace=pod.metadata.namespace).items
                    recent_events = [
                        e.message for e in events
                        if e.involved_object.kind == "Pod"
                        and e.involved_object.name == pod.metadata.name
                        and e.message
                    ][-5:]
                except Exception:
                    pass

                # Build a targeted recommendation based on the gate(s) found
                if len(gate_analysis) == 1:
                    recommendation = gate_analysis[0]["recommendation"]
                elif gate_analysis:
                    controllers = ", ".join(a["controller"] for a in gate_analysis)
                    recommendation = (
                        f"Multiple gates are blocking scheduling (controllers: {controllers}). "
                        "Each gate must be independently cleared by its responsible controller."
                    )
                else:
                    recommendation = (
                        "Scheduling is blocked by one or more gates. "
                        "Identify the controller that set each gate and check why it has not cleared it."
                    )

                evidence: Dict = {
                    "scheduling_gates": gates,
                    "gate_controllers": gate_analysis,
                    "owner": owner,
                    "pod_condition_message": msg,
                }
                if recent_events:
                    evidence["recent_pod_events"] = recent_events

                return explanation(
                    reason="SchedulingGated",
                    confidence="high",
                    evidence=evidence,
                    recommendation=recommendation,
                )
    return None


# -----------------------------
# Main explain function
# -----------------------------

def explain_pod(v1: client.CoreV1Api, pod, gpu_request: int, gpu_nodes: List) -> List[Dict]:
    """Main diagnostic function - returns top 3 ranked explanations."""
    explanations = []

    # Check scheduling gates first (hard block)
    gate_result = check_scheduling_gates(v1, pod)
    if gate_result:
        return [gate_result]

    # Check runtime issues (ImagePullBackOff, PVC, etc.)
    explanations.extend(check_runtime_issues(v1, pod))

    # Scheduler events can return multiple explanations now
    explanations.extend(check_scheduler_events(v1, pod))

    # Structural checks (taints/selectors) as additional corroboration
    t = check_taint_mismatch(pod, gpu_nodes)
    if t:
        explanations.append(t)
    s = check_node_selector(pod, gpu_nodes)
    if s:
        explanations.append(s)

    # Fragmentation check: enough GPUs in aggregate but no single node fits the request
    node_gpu_available = compute_node_gpu_availability(v1, gpu_nodes)
    frag = check_fragmentation(pod, gpu_request, gpu_nodes, node_gpu_available)
    if frag:
        explanations.append(frag)

    # Deduplicate by reason (keep highest confidence/priority)
    seen = set()
    deduped = []
    for e in sorted(explanations, key=lambda x: REASON_PRIORITY.get(x["reason"], 999)):
        if e["reason"] in seen:
            continue
        seen.add(e["reason"])
        deduped.append(e)

    if not deduped:
        deduped = [{
            "reason": "Unknown",
            "confidence": "low",
            "evidence": {},
            "recommendation": "Insufficient data to determine blocking cause."
        }]

    # Return top 3 for readability
    return deduped[:3]
