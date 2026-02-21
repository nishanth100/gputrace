"""GPUTrace Prometheus Integration - Fast metrics-based cluster summary."""

from typing import Dict, Optional
import requests
from urllib.parse import urljoin


class PrometheusClient:
    """Client for querying Prometheus metrics."""
    
    def __init__(self, prometheus_url: str = "http://prometheus-server.kube-system.svc.cluster.local"):
        """Initialize Prometheus client.
        
        Args:
            prometheus_url: Prometheus server URL (default: in-cluster service)
        """
        self.base_url = prometheus_url
        # Prometheus API v1 endpoint
        self.query_url = f"{self.base_url}/api/v1/query"
        print(f"Prometheus client initialized with URL: {self.query_url}")
    
    def query(self, promql: str) -> Optional[Dict]:
        """Execute PromQL query and return results."""
        try:
            print(f"Querying Prometheus: {self.query_url}?query={promql[:50]}...")
            response = requests.get(
                self.query_url,
                params={"query": promql},
                timeout=30
            )
            print(f"Response status: {response.status_code}")
            response.raise_for_status()
            data = response.json()
            if data.get("status") == "success":
                results = data.get("data", {}).get("result", [])
                print(f"Query returned {len(results)} results")
                return results
            print(f"Query failed with status: {data.get('status')}")
            return None
        except Exception as e:
            print(f"Prometheus query failed: {e}")
            return None
    
    def get_total_gpus(self) -> Optional[int]:
        """Get total GPU capacity in cluster."""
        # Query: sum of GPU capacity across all nodes
        result = self.query('sum(kube_node_status_capacity{resource="nvidia_com_gpu"})')
        if result and len(result) > 0:
            return int(float(result[0]["value"][1]))
        return None
    
    def get_gpu_nodes_count(self) -> Optional[int]:
        """Get count of nodes with GPUs."""
        result = self.query('count(kube_node_status_capacity{resource="nvidia_com_gpu"} > 0)')
        if result and len(result) > 0:
            return int(float(result[0]["value"][1]))
        return None
    
    def get_running_gpu_requests(self) -> Optional[int]:
        """Get total GPU requests from running pods."""
        # Running pods have a node assigned
        result = self.query(
            'sum(kube_pod_container_resource_requests{resource="nvidia_com_gpu", node!=""})'
        )
        if result and len(result) > 0:
            return int(float(result[0]["value"][1]))
        return None
    
    def get_pending_gpu_requests(self) -> Optional[int]:
        """Get total GPU requests from pending pods."""
        # Pending pods have no node assigned
        result = self.query(
            'sum(kube_pod_container_resource_requests{resource="nvidia_com_gpu", node=""})'
        )
        if result and len(result) > 0:
            return int(float(result[0]["value"][1]))
        return None
    
    def get_pending_gpu_pods_count(self) -> Optional[int]:
        """Get count of pending GPU pods."""
        # Pending pods have no node assigned
        result = self.query(
            'count(kube_pod_container_resource_requests{resource="nvidia_com_gpu", node=""})'
        )
        if result and len(result) > 0:
            return int(float(result[0]["value"][1]))
        return None
    
    def get_gpu_utilization_per_node(self) -> Optional[Dict[str, float]]:
        """Get GPU utilization percentage per node."""
        # Query DCGM metrics if available
        result = self.query('DCGM_FI_DEV_GPU_UTIL')
        if result:
            node_util = {}
            for item in result:
                node = item["metric"].get("node", "unknown")
                util = float(item["value"][1])
                node_util[node] = util
            return node_util
        return None
    
    def is_available(self) -> bool:
        """Check if Prometheus is available."""
        try:
            response = requests.get(
                urljoin(self.base_url, "/-/healthy"),
                timeout=5
            )
            return response.status_code == 200
        except Exception as e:
            print(f"Prometheus health check failed: {e}")
            return False


def get_cluster_summary_from_prometheus(prom_client: PrometheusClient) -> Optional[Dict]:
    """Get cluster summary using Prometheus metrics (fast).
    
    Returns None if Prometheus is not available or metrics are missing.
    """
    if not prom_client.is_available():
        print("Prometheus health check failed")
        return None
    
    print("Prometheus is available, querying metrics...")
    total_gpus = prom_client.get_total_gpus()
    print(f"Total GPUs from Prometheus: {total_gpus}")
    
    gpu_nodes = prom_client.get_gpu_nodes_count()
    print(f"GPU nodes from Prometheus: {gpu_nodes}")
    
    # If we have node metrics, that's good enough for a fast summary
    if total_gpus and gpu_nodes:
        print("Using Prometheus for node metrics (fast), will use K8s API for pod metrics if needed")
        return {
            "total_gpus": total_gpus,
            "gpu_nodes": gpu_nodes,
            "data_source": "prometheus_partial",
            # Pod metrics will be filled by K8s API in get_cluster_summary
        }
    
    print("Critical metrics missing, falling back to K8s API")
    return None
