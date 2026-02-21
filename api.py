#!/usr/bin/env python3
"""GPUTrace API Server - FastAPI backend with caching."""

import asyncio
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from kubernetes import client
from kubernetes.client.exceptions import ApiException

from gputrace.core import explain_pod, get_gpu_nodes, get_pending_gpu_pods, get_pod, load_k8s
from gputrace.summary import get_cluster_summary
from gputrace.prometheus_client import PrometheusClient, get_cluster_summary_from_prometheus

# Cache configuration
CACHE_TTL_SECONDS = 60
cache = {
    "summary": {"data": None, "timestamp": None},
    "pending_pods": {"data": None, "timestamp": None},
}


async def refresh_cache_background(v1, prom_client):
    """Background task to refresh cache periodically."""
    # Wait 10 seconds before first refresh to let API start
    await asyncio.sleep(10)
    
    while True:
        try:
            print(f"[{datetime.now()}] Refreshing cache...")
            
            # Try Prometheus first (fast)
            summary = get_cluster_summary_from_prometheus(prom_client)
            
            if summary and summary.get("data_source") == "prometheus_partial":
                print(f"[{datetime.now()}] Using hybrid mode")
                from gputrace.summary import get_cluster_summary
                full_summary = get_cluster_summary(v1, skip_events=True)
                summary.update({
                    "gpus_requested_by_running": full_summary["gpus_requested_by_running"],
                    "gpus_requested_by_pending": full_summary["gpus_requested_by_pending"],
                    "estimated_available_gpus": full_summary["estimated_available_gpus"],
                    "utilization_percent": full_summary["utilization_percent"],
                    "pending_gpu_jobs": full_summary["pending_gpu_jobs"],
                    "top_blocking_reasons": full_summary["top_blocking_reasons"],
                    "instance_types": full_summary.get("instance_types", []),
                    "data_source": "hybrid",
                })
            elif not summary:
                print(f"[{datetime.now()}] Prometheus unavailable, using K8s API")
                from gputrace.summary import get_cluster_summary
                summary = get_cluster_summary(v1, skip_events=True)
            
            cache["summary"]["data"] = summary
            cache["summary"]["timestamp"] = datetime.now()
            print(f"[{datetime.now()}] Cache refreshed successfully")
        except Exception as e:
            print(f"[{datetime.now()}] Cache refresh failed: {e}")
        
        await asyncio.sleep(CACHE_TTL_SECONDS)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize Kubernetes client and start background cache refresh."""
    try:
        load_k8s()
    except Exception as e:
        raise RuntimeError(f"Could not load Kubernetes config: {e}") from e
    app.state.v1 = client.CoreV1Api()
    
    # Initialize Prometheus client
    prometheus_url = os.getenv("PROMETHEUS_URL", "http://prometheus-server.kube-system.svc.cluster.local")
    app.state.prom_client = PrometheusClient(prometheus_url)
    
    # Pre-warm cache on startup (optional - can be slow for large clusters)
    print("Skipping cache pre-warm on startup (will warm on first request)")
    print("API is ready - cache will populate on first /api/summary call")
    
    # Start background refresh task
    task = asyncio.create_task(refresh_cache_background(app.state.v1, app.state.prom_client))
    
    yield
    
    # Cleanup
    task.cancel()


# Initialize FastAPI
app = FastAPI(
    title="GPUTrace API",
    description="Kubernetes GPU job diagnostic toolkit API",
    version="0.1.0",
    lifespan=lifespan
)

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def is_cache_valid(cache_key: str) -> bool:
    """Check if cache is still valid."""
    if cache[cache_key]["data"] is None or cache[cache_key]["timestamp"] is None:
        return False
    age = datetime.now() - cache[cache_key]["timestamp"]
    return age < timedelta(seconds=CACHE_TTL_SECONDS)


@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "service": "GPUTrace API",
        "version": "0.1.0",
        "status": "healthy"
    }


@app.get("/api/summary")
async def api_summary():
    """Get cluster GPU summary with caching."""
    if is_cache_valid("summary"):
        return cache["summary"]["data"]

    try:
        summary = get_cluster_summary(app.state.v1, skip_events=True)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=f"Kubernetes API unavailable: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error fetching cluster summary: {e}")

    cache["summary"]["data"] = summary
    cache["summary"]["timestamp"] = datetime.now()

    return summary


@app.get("/api/pending-pods")
async def api_pending_pods(limit: Optional[int] = Query(None, description="Limit number of pods")):
    """Get list of pending GPU pods."""
    if is_cache_valid("pending_pods"):
        pods_data = cache["pending_pods"]["data"]
    else:
        try:
            pending_pods = get_pending_gpu_pods(app.state.v1)
        except RuntimeError as e:
            raise HTTPException(status_code=503, detail=f"Kubernetes API unavailable: {e}")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Unexpected error listing pods: {e}")
        pods_data = [
            {
                "name": pod.metadata.name,
                "namespace": pod.metadata.namespace,
                "gpu_request": gpu_req,
                "created": pod.metadata.creation_timestamp.isoformat() if pod.metadata.creation_timestamp else None,
            }
            for pod, gpu_req in pending_pods
        ]
        
        # Update cache
        cache["pending_pods"]["data"] = pods_data
        cache["pending_pods"]["timestamp"] = datetime.now()
    
    # Apply limit if specified
    if limit:
        pods_data = pods_data[:limit]
    
    return {"pods": pods_data, "total": len(pods_data)}


@app.get("/api/explain")
async def api_explain(
    namespace: str = Query(..., description="Pod namespace"),
    pod: str = Query(..., description="Pod name")
):
    """Explain why a specific pod is pending or failing."""
    # Fetch the pod — distinguish not-found from API/network errors
    try:
        pod_obj = get_pod(app.state.v1, namespace, pod)
    except RuntimeError as e:
        msg = str(e)
        if "not found" in msg.lower():
            raise HTTPException(status_code=404, detail=msg)
        raise HTTPException(status_code=503, detail=f"Kubernetes API unavailable: {msg}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error fetching pod: {e}")

    # Calculate GPU request
    gpu_request = 0
    for c in pod_obj.spec.containers:
        if c.resources and c.resources.requests:
            gpu_request += int(c.resources.requests.get("nvidia.com/gpu", 0))

    # Get GPU nodes
    try:
        gpu_nodes = get_gpu_nodes(app.state.v1)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=f"Kubernetes API unavailable: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error fetching nodes: {e}")

    explanations = explain_pod(app.state.v1, pod_obj, gpu_request, gpu_nodes)

    return {
        "pod": pod_obj.metadata.name,
        "namespace": pod_obj.metadata.namespace,
        "gpu_request": gpu_request,
        "status": pod_obj.status.phase,
        "explanations": explanations,
    }


@app.get("/api/stats")
async def api_stats():
    """Get API statistics and cache status."""
    return {
        "cache": {
            "summary": {
                "cached": cache["summary"]["data"] is not None,
                "age_seconds": (datetime.now() - cache["summary"]["timestamp"]).total_seconds()
                if cache["summary"]["timestamp"] else None,
            },
            "pending_pods": {
                "cached": cache["pending_pods"]["data"] is not None,
                "age_seconds": (datetime.now() - cache["pending_pods"]["timestamp"]).total_seconds()
                if cache["pending_pods"]["timestamp"] else None,
            },
        },
        "cache_ttl_seconds": CACHE_TTL_SECONDS,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
