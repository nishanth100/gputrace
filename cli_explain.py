#!/usr/bin/env python3
"""GPUTrace CLI - Explain why GPU pods are pending or failing."""

import argparse
import json
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from kubernetes import client
from gputrace.core import (
    GPU_RESOURCE_KEY,
    explain_pod,
    get_gpu_nodes,
    get_pending_gpu_pods,
    get_pod,
    load_k8s,
)


def main():
    parser = argparse.ArgumentParser(description="Explain why a GPU pod is waiting/failing.")
    parser.add_argument("--namespace", "-n", default=None, help="Pod namespace (default: auto)")
    parser.add_argument("--pod", "-p", default=None, help="Pod name to explain (default: auto-pick pending GPU pod)")
    parser.add_argument("--all", action="store_true", help="Explain all pending GPU pods (prints list)")
    parser.add_argument("--jsonl", action="store_true", help="Output as JSON Lines (one object per line)")
    args = parser.parse_args()

    load_k8s()
    v1 = client.CoreV1Api()
    gpu_nodes = get_gpu_nodes(v1)

    # Case 1: user gave pod explicitly
    if args.pod:
        if not args.namespace:
            print("Error: --namespace is required when --pod is provided.", file=sys.stderr)
            sys.exit(1)
        pod = get_pod(v1, args.namespace, args.pod)

        gpu_request = 0
        for c in pod.spec.containers:
            if c.resources and c.resources.requests:
                gpu_request += int(c.resources.requests.get(GPU_RESOURCE_KEY, 0))

        result = {
            "pod": pod.metadata.name,
            "namespace": pod.metadata.namespace,
            "gpu_request": gpu_request,
            "status": pod.status.phase,
            "explanations": explain_pod(v1, pod, gpu_request, gpu_nodes),
        }
        print(json.dumps(result, indent=2))
        return

    # Case 2: auto mode - get pending GPU pods
    pending_gpu_pods = get_pending_gpu_pods(v1)
    if not pending_gpu_pods:
        print("No pending GPU pods found.")
        return

    # Explain all pending pods if requested
    if args.all:
        outputs = []
        for pod, gpu_request in pending_gpu_pods:
            outputs.append({
                "pod": pod.metadata.name,
                "namespace": pod.metadata.namespace,
                "gpu_request": gpu_request,
                "status": pod.status.phase,
                "explanations": explain_pod(v1, pod, gpu_request, gpu_nodes),
            })
        if args.jsonl:
            for o in outputs:
                print(json.dumps(o))
        else:
            print(json.dumps(outputs, indent=2))
        return

    # Default: explain the first pending GPU pod
    pod, gpu_request = pending_gpu_pods[0]
    result = {
        "pod": pod.metadata.name,
        "namespace": pod.metadata.namespace,
        "gpu_request": gpu_request,
        "status": pod.status.phase,
        "explanations": explain_pod(v1, pod, gpu_request, gpu_nodes),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
