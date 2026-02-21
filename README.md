# GPUTrace

Kubernetes GPU job diagnostic toolkit — explains why GPU pods are pending or failing.

## Features

- **Cluster Summary**: High-level GPU utilization and top blocking reasons
- **Pod Diagnostics**: Detailed explanations for why specific pods can't schedule
- **GPU Fragmentation Detection**: Identifies when GPUs exist in aggregate but no single node satisfies the request
- **Smart Analysis**: Detects taints, affinity, resource constraints, runtime issues, scheduling gates, and more
- **REST API**: FastAPI server with caching and Prometheus integration
- **Production Ready**: Read-only, safe for production clusters

## Installation

```bash
# From the gputrace directory
pip install -e .

# Verify
gputrace --version
```

This installs the `gputrace` command and all dependencies.

## CLI Usage

### Cluster Summary

```bash
# Human-readable summary
gputrace summary

# JSON output
gputrace summary --json
```

**Example output:**
```
============================================================
GPU CLUSTER SUMMARY
============================================================
Total GPUs:                3912
GPU Nodes:                 489

Instance Types:
  - p4d.24xlarge: 300 nodes
  - g5.48xlarge: 189 nodes

GPUs Requested (Running):  3792
GPUs Requested (Pending):  1544
Estimated Available GPUs:  120
Utilization:               96.9%
Pending GPU Jobs:          209

TOP BLOCKING REASONS:
------------------------------------------------------------
1. SchedulingGated
   Affected Pods: 195
   Example: default/my-training-job-abc
```

### Explain Pending Pods

```bash
# Explain the first pending GPU pod (auto-detected)
gputrace explain

# Explain a specific pod
gputrace explain -n <namespace> -p <pod-name>

# Explain all pending GPU pods
gputrace explain --all

# Explain all, limit to first 50 pods
gputrace explain --all --limit 50

# JSON Lines format (one object per line, good for piping/streaming)
gputrace explain --all --jsonl

# Combine flags
gputrace explain --all --jsonl --limit 10
```

**Example output:**
```json
{
  "pod": "my-training-job-abc",
  "namespace": "default",
  "gpu_request": 8,
  "instance_type": "p4d.24xlarge",
  "status": "Pending",
  "explanations": [
    {
      "reason": "GPUFragmentation",
      "confidence": "high",
      "evidence": {
        "gpu_request": 8,
        "total_available_gpus": 24,
        "max_available_on_single_node": 4,
        "partial_nodes": [
          {"node": "gpu-node-1", "available_gpus": 4},
          {"node": "gpu-node-2", "available_gpus": 4}
        ]
      },
      "recommendation": "The cluster has 24 free GPUs in aggregate, but no single node has 8 available (max on any node: 4). Consolidate workloads to free up full nodes, or reduce the GPU request."
    }
  ]
}
```

## API Server

```bash
# Start the API server
uvicorn gputrace.api:app --host 0.0.0.0 --port 8000

# Or directly
python -m gputrace.api
```

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Health check |
| GET | `/api/summary` | Cluster GPU summary (cached, 60s TTL) |
| GET | `/api/pending-pods` | List pending GPU pods |
| GET | `/api/pending-pods?limit=10` | List with limit |
| GET | `/api/explain?namespace=X&pod=Y` | Explain a specific pod |
| GET | `/api/stats` | Cache status and API stats |

## Running Tests

```bash
# All tests
pytest

# Specific module
pytest tests/test_core.py
pytest tests/test_summary.py
pytest tests/test_api.py
pytest tests/test_prometheus_client.py

# Verbose
pytest -v
```

## Architecture

| File | Purpose |
|------|---------|
| `core.py` | Core diagnostic engine: taint/affinity/selector checks, GPU fragmentation detection, scheduler event parsing, `explain_pod()` |
| `summary.py` | Cluster-wide GPU state analysis: `get_cluster_summary()`, blocking reason aggregation |
| `api.py` | FastAPI REST server with 60s cache and background refresh |
| `prometheus_client.py` | Prometheus/DCGM integration for fast cluster metrics |
| `cli.py` | `gputrace` command-line interface |
| `tests/` | pytest test suite (179 tests, all modules) |

## Diagnostic Reasons

| Reason | Description |
|--------|-------------|
| `SchedulingGated` | Pod held by a scheduling gate; identifies the responsible controller (Karpenter, Volcano, Coscheduler, etc.) |
| `ImagePullBackOff` | Container image cannot be pulled |
| `PVCNotBound` | Persistent volume claim is not bound |
| `ConfigMapNotFound` | A referenced ConfigMap is missing from the pod's namespace |
| `SecretNotFound` | A referenced Secret is missing from the pod's namespace |
| `TaintMismatch` | No GPU node tolerates the pod's missing tolerations |
| `NodeAffinityMismatch` | Pod's node affinity/selector matches no GPU nodes |
| `NodeSelectorMismatch` | `nodeSelector` labels match no GPU nodes |
| `InsufficientGPUs` | Not enough GPUs available cluster-wide |
| `GPUFragmentation` | Enough GPUs in aggregate, but no single node can satisfy the full request |
| `InsufficientMemory` | Not enough memory on any GPU node |
| `InsufficientHugePages` | Not enough hugepages capacity on any GPU node |
| `InsufficientEFA` | Not enough EFA (network) capacity |

## Requirements

- Python 3.12
- Kubernetes cluster access (kubeconfig or in-cluster)
- Prometheus (optional, for faster cluster metrics)

## License

Apache 2.0
