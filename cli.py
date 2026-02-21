#!/usr/bin/env python3
"""GPUTrace CLI - Unified command-line interface."""

import argparse
import json
import sys

from kubernetes import client

from gputrace.core import (
    GPU_RESOURCE_KEY,
    explain_pod,
    get_gpu_nodes,
    get_pending_gpu_pods,
    get_pod,
    load_k8s,
)
from gputrace.summary import get_cluster_summary


def extract_instance_type(pod):
    """Extract instance type from pod's node selector or affinity."""
    # Check nodeSelector first
    if pod.spec.node_selector:
        # Common labels: node.kubernetes.io/instance-type, beta.kubernetes.io/instance-type
        for key in ["node.kubernetes.io/instance-type", "beta.kubernetes.io/instance-type", "karpenter.sh/capacity-type"]:
            if key in pod.spec.node_selector:
                return pod.spec.node_selector[key]
    
    # Check node affinity
    if pod.spec.affinity and pod.spec.affinity.node_affinity:
        required = pod.spec.affinity.node_affinity.required_during_scheduling_ignored_during_execution
        if required and required.node_selector_terms:
            for term in required.node_selector_terms:
                if term.match_expressions:
                    for expr in term.match_expressions:
                        if "instance-type" in expr.key and expr.values:
                            return ", ".join(expr.values) if len(expr.values) > 1 else expr.values[0]
    
    return None


def cmd_summary(args):
    """Handle 'gputrace summary' command."""
    try:
        load_k8s()
    except Exception as e:
        raise SystemExit(f"Error: Could not connect to Kubernetes cluster: {e}")

    v1 = client.CoreV1Api()

    try:
        summary = get_cluster_summary(v1)
    except RuntimeError as e:
        raise SystemExit(f"Error: {e}")

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        # Human-readable output
        print("=" * 60)
        print("GPU CLUSTER SUMMARY")
        print("=" * 60)
        print(f"Total GPUs:                {summary['total_gpus']}")
        print(f"GPU Nodes:                 {summary['gpu_nodes']}")
        
        if summary.get('instance_types'):
            print(f"\nInstance Types:")
            for it in summary['instance_types'][:5]:  # Show top 5
                print(f"  - {it['instance_type']}: {it['node_count']} nodes")
        
        print(f"\nGPUs Requested (Running):  {summary['gpus_requested_by_running']}")
        print(f"GPUs Requested (Pending):  {summary['gpus_requested_by_pending']}")
        print(f"Estimated Available GPUs:  {summary['estimated_available_gpus']}")
        print(f"Utilization:               {summary['utilization_percent']}%")
        print(f"Pending GPU Jobs:          {summary['pending_gpu_jobs']}")
        print()
        
        if summary['top_blocking_reasons']:
            print("TOP BLOCKING REASONS:")
            print("-" * 60)
            for i, reason in enumerate(summary['top_blocking_reasons'], 1):
                print(f"{i}. {reason['reason']}")
                print(f"   Affected Pods: {reason['affected_pods']}")
                print(f"   Example: {reason['example']['namespace']}/{reason['example']['pod']}")
                print()
        else:
            print("No blocking reasons identified.")


def cmd_explain(args):
    """Handle 'gputrace explain' command."""
    try:
        load_k8s()
    except Exception as e:
        raise SystemExit(f"Error: Could not connect to Kubernetes cluster: {e}")

    v1 = client.CoreV1Api()

    try:
        gpu_nodes = get_gpu_nodes(v1)
    except RuntimeError as e:
        raise SystemExit(f"Error: {e}")

    # Case 1: user gave pod explicitly
    if args.pod:
        if not args.namespace:
            print("Error: --namespace is required when --pod is provided.", file=sys.stderr)
            sys.exit(1)
        try:
            pod = get_pod(v1, args.namespace, args.pod)
        except RuntimeError as e:
            raise SystemExit(f"Error: {e}")

        gpu_request = 0
        for c in pod.spec.containers:
            if c.resources and c.resources.requests:
                gpu_request += int(c.resources.requests.get(GPU_RESOURCE_KEY, 0))

        # Extract instance type from node selector or affinity
        instance_type = extract_instance_type(pod)

        result = {
            "pod": pod.metadata.name,
            "namespace": pod.metadata.namespace,
            "gpu_request": gpu_request,
            "instance_type": instance_type,
            "status": pod.status.phase,
            "explanations": explain_pod(v1, pod, gpu_request, gpu_nodes),
        }
        print(json.dumps(result, indent=2))
        return

    # Case 2: auto mode - get pending GPU pods
    try:
        pending_gpu_pods = get_pending_gpu_pods(v1)
    except RuntimeError as e:
        raise SystemExit(f"Error: {e}")

    if not pending_gpu_pods:
        print("No pending GPU pods found.")
        return

    # Apply limit if specified
    if args.limit:
        pending_gpu_pods = pending_gpu_pods[:args.limit]

    # Explain all pending pods if requested
    if args.all:
        outputs = []
        for pod, gpu_request in pending_gpu_pods:
            instance_type = extract_instance_type(pod)
            outputs.append({
                "pod": pod.metadata.name,
                "namespace": pod.metadata.namespace,
                "gpu_request": gpu_request,
                "instance_type": instance_type,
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
    instance_type = extract_instance_type(pod)
    result = {
        "pod": pod.metadata.name,
        "namespace": pod.metadata.namespace,
        "gpu_request": gpu_request,
        "instance_type": instance_type,
        "status": pod.status.phase,
        "explanations": explain_pod(v1, pod, gpu_request, gpu_nodes),
    }
    print(json.dumps(result, indent=2))


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="gputrace",
        description="Kubernetes GPU job diagnostic toolkit"
    )
    parser.add_argument("--version", action="version", version="gputrace 0.1.0")
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Summary command
    summary_parser = subparsers.add_parser(
        "summary",
        help="Show GPU cluster summary"
    )
    summary_parser.add_argument("--json", action="store_true", help="Output as JSON")
    summary_parser.set_defaults(func=cmd_summary)
    
    # Explain command
    explain_parser = subparsers.add_parser(
        "explain",
        help="Explain why GPU pods are pending or failing"
    )
    explain_parser.add_argument("--namespace", "-n", help="Pod namespace")
    explain_parser.add_argument("--pod", "-p", help="Pod name to explain")
    explain_parser.add_argument("--all", action="store_true", help="Explain all pending GPU pods")
    explain_parser.add_argument("--jsonl", action="store_true", help="Output as JSON Lines (one per line)")
    explain_parser.add_argument("--limit", type=int, help="Limit number of pods to analyze")
    explain_parser.set_defaults(func=cmd_explain)
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    args.func(args)


if __name__ == "__main__":
    main()
