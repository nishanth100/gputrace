"""GPUTrace - Kubernetes GPU job diagnostic toolkit."""

__version__ = "0.1.0"

# Re-export main functions for easy imports
from gputrace.core import (
    explain_pod,
    get_gpu_nodes,
    get_pending_gpu_pods,
    load_k8s,
)
from gputrace.summary import get_cluster_summary

__all__ = [
    "explain_pod",
    "get_cluster_summary",
    "get_gpu_nodes",
    "get_pending_gpu_pods",
    "load_k8s",
]
