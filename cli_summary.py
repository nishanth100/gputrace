#!/usr/bin/env python3
"""GPUTrace CLI - Show GPU cluster summary."""

import argparse
import json
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from kubernetes import client
from gputrace.core import load_k8s
from gputrace.summary import get_cluster_summary


def main():
    parser = argparse.ArgumentParser(description="Show GPU cluster summary.")
    parser.add_argument("--json", action="store_true", help="Output as JSON")
    args = parser.parse_args()
    
    load_k8s()
    v1 = client.CoreV1Api()
    
    summary = get_cluster_summary(v1)
    
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        # Human-readable output
        print("=" * 60)
        print("GPU CLUSTER SUMMARY")
        print("=" * 60)
        print(f"Total GPUs:                {summary['total_gpus']}")
        print(f"GPU Nodes:                 {summary['gpu_nodes']}")
        print(f"GPUs Requested (Running):  {summary['gpus_requested_by_running']}")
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


if __name__ == "__main__":
    main()
