"""Tests for gputrace.api - FastAPI endpoints and cache logic."""

from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from kubernetes.client.exceptions import ApiException


# ---------------------------------------------------------------------------
# Helpers to build a testable app without connecting to K8s
# ---------------------------------------------------------------------------

def _make_summary():
    return {
        "total_gpus": 3912,
        "gpu_nodes": 489,
        "instance_types": [{"instance_type": "p4d.24xlarge", "node_count": 300}],
        "gpus_requested_by_running": 3792,
        "gpus_requested_by_pending": 1544,
        "estimated_available_gpus": 120,
        "utilization_percent": 96.9,
        "pending_gpu_jobs": 209,
        "top_blocking_reasons": [
            {
                "reason": "SchedulingGated",
                "affected_pods": 195,
                "example": {"pod": "my-pod", "namespace": "default"},
            }
        ],
    }


def _make_pod_obj(name="pending-pod", namespace="default", gpu_requests=8, phase="Pending"):
    pod = MagicMock()
    pod.metadata.name = name
    pod.metadata.namespace = namespace
    pod.metadata.creation_timestamp = None
    pod.status.phase = phase
    container = MagicMock()
    container.resources.requests = {"nvidia.com/gpu": str(gpu_requests)}
    pod.spec.containers = [container]
    return pod


# ---------------------------------------------------------------------------
# is_cache_valid (unit test - isolated from app state)
# ---------------------------------------------------------------------------

class TestIsCacheValid:
    """Test the cache validity helper directly, without running the server."""

    def _fresh_cache(self, key, data=None):
        from gputrace import api as api_module
        api_module.cache[key]["data"] = data or _make_summary()
        api_module.cache[key]["timestamp"] = datetime.now()

    def _stale_cache(self, key):
        from gputrace import api as api_module
        api_module.cache[key]["data"] = _make_summary()
        api_module.cache[key]["timestamp"] = datetime.now() - timedelta(seconds=120)

    def _empty_cache(self, key):
        from gputrace import api as api_module
        api_module.cache[key]["data"] = None
        api_module.cache[key]["timestamp"] = None

    def test_empty_cache_is_not_valid(self):
        self._empty_cache("summary")
        from gputrace.api import is_cache_valid
        assert is_cache_valid("summary") is False

    def test_fresh_cache_is_valid(self):
        self._fresh_cache("summary")
        from gputrace.api import is_cache_valid
        assert is_cache_valid("summary") is True

    def test_stale_cache_is_not_valid(self):
        self._stale_cache("summary")
        from gputrace.api import is_cache_valid
        assert is_cache_valid("summary") is False

    def test_pending_pods_cache_valid(self):
        self._fresh_cache("pending_pods", data=[])
        from gputrace.api import is_cache_valid
        assert is_cache_valid("pending_pods") is True

    def test_pending_pods_cache_empty(self):
        self._empty_cache("pending_pods")
        from gputrace.api import is_cache_valid
        assert is_cache_valid("pending_pods") is False


# ---------------------------------------------------------------------------
# API endpoint tests using TestClient
# We patch K8s and the lifespan to avoid a real cluster connection.
# ---------------------------------------------------------------------------

@pytest.fixture()
def client():
    """Return a TestClient with K8s and Prometheus fully mocked."""
    summary_data = _make_summary()

    with (
        patch("gputrace.api.load_k8s"),
        patch("gputrace.api.client") as mock_k8s_client,
        patch("gputrace.api.PrometheusClient"),
        patch("gputrace.api.get_cluster_summary", return_value=summary_data),
        patch("gputrace.api.get_pending_gpu_pods", return_value=[]),
        patch("gputrace.api.get_gpu_nodes", return_value=[]),
        patch("gputrace.api.asyncio.create_task"),          # stop background task
    ):
        mock_k8s_client.CoreV1Api.return_value = MagicMock()

        # Reset cache so tests are isolated
        import gputrace.api as api_module
        api_module.cache["summary"]["data"] = None
        api_module.cache["summary"]["timestamp"] = None
        api_module.cache["pending_pods"]["data"] = None
        api_module.cache["pending_pods"]["timestamp"] = None

        from gputrace.api import app
        with TestClient(app, raise_server_exceptions=True) as c:
            yield c


class TestRootEndpoint:
    def test_health_check(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        data = resp.json()
        assert data["service"] == "GPUTrace API"
        assert data["status"] == "healthy"
        assert data["version"] == "0.1.0"


class TestSummaryEndpointErrors:
    def test_k8s_unavailable_returns_503(self, client):
        with patch("gputrace.api.get_cluster_summary", side_effect=RuntimeError("connection refused")):
            import gputrace.api as api_module
            api_module.cache["summary"]["data"] = None
            api_module.cache["summary"]["timestamp"] = None
            resp = client.get("/api/summary")
        assert resp.status_code == 503
        assert "Kubernetes API unavailable" in resp.json()["detail"]

    def test_unexpected_error_returns_500(self, client):
        with patch("gputrace.api.get_cluster_summary", side_effect=ValueError("unexpected")):
            import gputrace.api as api_module
            api_module.cache["summary"]["data"] = None
            api_module.cache["summary"]["timestamp"] = None
            resp = client.get("/api/summary")
        assert resp.status_code == 500


class TestSummaryEndpoint:
    def test_returns_200(self, client):
        resp = client.get("/api/summary")
        assert resp.status_code == 200

    def test_response_contains_expected_keys(self, client):
        resp = client.get("/api/summary")
        data = resp.json()
        assert "total_gpus" in data
        assert "gpu_nodes" in data
        assert "utilization_percent" in data
        assert "pending_gpu_jobs" in data

    def test_cache_is_populated_after_first_call(self, client):
        client.get("/api/summary")
        import gputrace.api as api_module
        assert api_module.cache["summary"]["data"] is not None
        assert api_module.cache["summary"]["timestamp"] is not None

    def test_cached_response_not_refetched(self, client):
        """Second call should use cache and not call get_cluster_summary again."""
        with patch("gputrace.api.get_cluster_summary", return_value=_make_summary()) as mock_fn:
            client.get("/api/summary")
            first_call_count = mock_fn.call_count
            client.get("/api/summary")
            # Should not have been called again (cache hit)
            assert mock_fn.call_count == first_call_count


class TestPendingPodsEndpointErrors:
    def test_k8s_unavailable_returns_503(self, client):
        import gputrace.api as api_module
        api_module.cache["pending_pods"]["data"] = None
        api_module.cache["pending_pods"]["timestamp"] = None
        with patch("gputrace.api.get_pending_gpu_pods", side_effect=RuntimeError("RBAC denied")):
            resp = client.get("/api/pending-pods")
        assert resp.status_code == 503
        assert "Kubernetes API unavailable" in resp.json()["detail"]

    def test_unexpected_error_returns_500(self, client):
        import gputrace.api as api_module
        api_module.cache["pending_pods"]["data"] = None
        api_module.cache["pending_pods"]["timestamp"] = None
        with patch("gputrace.api.get_pending_gpu_pods", side_effect=ValueError("unexpected")):
            resp = client.get("/api/pending-pods")
        assert resp.status_code == 500


class TestPendingPodsEndpoint:
    def test_returns_200_with_empty_pods(self, client):
        resp = client.get("/api/pending-pods")
        assert resp.status_code == 200
        data = resp.json()
        assert "pods" in data
        assert "total" in data
        assert data["pods"] == []
        assert data["total"] == 0

    def test_limit_parameter_applied(self, client):
        pods = [
            (_make_pod_obj(name=f"pod-{i}"), 8)
            for i in range(10)
        ]
        with patch("gputrace.api.get_pending_gpu_pods", return_value=pods):
            # Reset cache to force fresh fetch
            import gputrace.api as api_module
            api_module.cache["pending_pods"]["data"] = None
            api_module.cache["pending_pods"]["timestamp"] = None

            resp = client.get("/api/pending-pods?limit=3")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["pods"]) == 3

    def test_pod_fields_present(self, client):
        pod = _make_pod_obj()
        with patch("gputrace.api.get_pending_gpu_pods", return_value=[(pod, 8)]):
            import gputrace.api as api_module
            api_module.cache["pending_pods"]["data"] = None
            api_module.cache["pending_pods"]["timestamp"] = None
            resp = client.get("/api/pending-pods")
        data = resp.json()
        assert len(data["pods"]) == 1
        assert data["pods"][0]["name"] == "pending-pod"
        assert data["pods"][0]["namespace"] == "default"
        assert data["pods"][0]["gpu_request"] == 8


class TestExplainEndpoint:
    def test_missing_params_returns_422(self, client):
        resp = client.get("/api/explain")
        assert resp.status_code == 422

    def test_pod_not_found_returns_404(self, client):
        with patch("gputrace.api.get_pod", side_effect=RuntimeError("pod 'missing-pod' not found in namespace 'default'")):
            resp = client.get("/api/explain?namespace=default&pod=missing-pod")
        assert resp.status_code == 404
        assert "not found" in resp.json()["detail"].lower()

    def test_k8s_unavailable_on_get_pod_returns_503(self, client):
        with patch("gputrace.api.get_pod", side_effect=RuntimeError("Kubernetes API error (status 503): Service Unavailable")):
            resp = client.get("/api/explain?namespace=default&pod=my-pod")
        assert resp.status_code == 503

    def test_k8s_unavailable_on_get_nodes_returns_503(self, client):
        pod = _make_pod_obj()
        with (
            patch("gputrace.api.get_pod", return_value=pod),
            patch("gputrace.api.get_gpu_nodes", side_effect=RuntimeError("RBAC denied")),
        ):
            resp = client.get("/api/explain?namespace=default&pod=pending-pod")
        assert resp.status_code == 503

    def test_valid_pod_returns_explanation(self, client):
        pod = _make_pod_obj()
        explanations = [
            {
                "reason": "SchedulingGated",
                "confidence": "high",
                "evidence": {},
                "recommendation": "Check the controller.",
            }
        ]
        with (
            patch("gputrace.api.get_pod", return_value=pod),
            patch("gputrace.api.explain_pod", return_value=explanations),
            patch("gputrace.api.get_gpu_nodes", return_value=[]),
        ):
            resp = client.get("/api/explain?namespace=default&pod=pending-pod")
        assert resp.status_code == 200
        data = resp.json()
        assert data["pod"] == "pending-pod"
        assert data["namespace"] == "default"
        assert data["gpu_request"] == 8
        assert len(data["explanations"]) == 1
        assert data["explanations"][0]["reason"] == "SchedulingGated"


class TestStatsEndpoint:
    def test_returns_200(self, client):
        resp = client.get("/api/stats")
        assert resp.status_code == 200

    def test_cache_ttl_present(self, client):
        resp = client.get("/api/stats")
        data = resp.json()
        assert "cache_ttl_seconds" in data
        assert data["cache_ttl_seconds"] == 60

    def test_cache_summary_status_when_empty(self, client):
        resp = client.get("/api/stats")
        data = resp.json()
        assert data["cache"]["summary"]["cached"] is False

    def test_cache_summary_status_after_fetch(self, client):
        client.get("/api/summary")
        resp = client.get("/api/stats")
        data = resp.json()
        assert data["cache"]["summary"]["cached"] is True
        assert data["cache"]["summary"]["age_seconds"] >= 0
