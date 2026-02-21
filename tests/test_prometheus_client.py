"""Tests for gputrace.prometheus_client - Prometheus integration."""

from unittest.mock import MagicMock, patch

import pytest

from gputrace.prometheus_client import PrometheusClient, get_cluster_summary_from_prometheus


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_response(status="success", results=None, http_status=200):
    """Build a mock requests.Response for Prometheus API replies."""
    resp = MagicMock()
    resp.status_code = http_status
    resp.raise_for_status = MagicMock()
    if http_status >= 400:
        resp.raise_for_status.side_effect = Exception("HTTP error")
    resp.json.return_value = {
        "status": status,
        "data": {"result": results or []},
    }
    return resp


def _scalar_result(value):
    """Build a single-item Prometheus instant-query result list."""
    return [{"metric": {}, "value": [0, str(value)]}]


# ---------------------------------------------------------------------------
# PrometheusClient.query
# ---------------------------------------------------------------------------

class TestPrometheusClientQuery:
    def test_successful_query_returns_results(self):
        client = PrometheusClient("http://prometheus:9090")
        mock_resp = _make_response(results=_scalar_result(42))
        with patch("requests.get", return_value=mock_resp):
            result = client.query('up')
        assert result is not None
        assert len(result) == 1
        assert result[0]["value"][1] == "42"

    def test_query_with_non_success_status_returns_none(self):
        client = PrometheusClient("http://prometheus:9090")
        mock_resp = _make_response(status="error", results=[])
        with patch("requests.get", return_value=mock_resp):
            result = client.query('up')
        assert result is None

    def test_query_connection_error_returns_none(self):
        client = PrometheusClient("http://prometheus:9090")
        with patch("requests.get", side_effect=Exception("connection refused")):
            result = client.query('up')
        assert result is None

    def test_query_http_error_returns_none(self):
        client = PrometheusClient("http://prometheus:9090")
        mock_resp = _make_response(http_status=503)
        with patch("requests.get", return_value=mock_resp):
            result = client.query('up')
        assert result is None

    def test_query_empty_results(self):
        client = PrometheusClient("http://prometheus:9090")
        mock_resp = _make_response(results=[])
        with patch("requests.get", return_value=mock_resp):
            result = client.query('some_metric')
        assert result == []


# ---------------------------------------------------------------------------
# PrometheusClient metric helpers
# ---------------------------------------------------------------------------

class TestPrometheusClientMetrics:
    def _client_with_result(self, value):
        client = PrometheusClient("http://prometheus:9090")
        mock_resp = _make_response(results=_scalar_result(value))
        return client, mock_resp

    def test_get_total_gpus(self):
        client, mock_resp = self._client_with_result(3912)
        with patch("requests.get", return_value=mock_resp):
            assert client.get_total_gpus() == 3912

    def test_get_total_gpus_no_result_returns_none(self):
        client = PrometheusClient("http://prometheus:9090")
        mock_resp = _make_response(results=[])
        with patch("requests.get", return_value=mock_resp):
            assert client.get_total_gpus() is None

    def test_get_gpu_nodes_count(self):
        client, mock_resp = self._client_with_result(489)
        with patch("requests.get", return_value=mock_resp):
            assert client.get_gpu_nodes_count() == 489

    def test_get_running_gpu_requests(self):
        client, mock_resp = self._client_with_result(3792)
        with patch("requests.get", return_value=mock_resp):
            assert client.get_running_gpu_requests() == 3792

    def test_get_pending_gpu_requests(self):
        client, mock_resp = self._client_with_result(1544)
        with patch("requests.get", return_value=mock_resp):
            assert client.get_pending_gpu_requests() == 1544

    def test_get_pending_gpu_pods_count(self):
        client, mock_resp = self._client_with_result(209)
        with patch("requests.get", return_value=mock_resp):
            assert client.get_pending_gpu_pods_count() == 209

    def test_get_gpu_utilization_per_node(self):
        results = [
            {"metric": {"node": "node-1"}, "value": [0, "87.5"]},
            {"metric": {"node": "node-2"}, "value": [0, "42.0"]},
        ]
        client = PrometheusClient("http://prometheus:9090")
        mock_resp = _make_response(results=results)
        with patch("requests.get", return_value=mock_resp):
            util = client.get_gpu_utilization_per_node()
        assert util == {"node-1": 87.5, "node-2": 42.0}

    def test_get_gpu_utilization_per_node_no_dcgm_returns_none(self):
        client = PrometheusClient("http://prometheus:9090")
        mock_resp = _make_response(results=[])
        with patch("requests.get", return_value=mock_resp):
            assert client.get_gpu_utilization_per_node() is None

    def test_float_result_truncated_to_int(self):
        # Prometheus returns floats; metric helpers should cast to int
        client, mock_resp = self._client_with_result(3912.9)
        with patch("requests.get", return_value=mock_resp):
            assert client.get_total_gpus() == 3912


# ---------------------------------------------------------------------------
# PrometheusClient.is_available
# ---------------------------------------------------------------------------

class TestPrometheusClientIsAvailable:
    def test_healthy_returns_true(self):
        client = PrometheusClient("http://prometheus:9090")
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        with patch("requests.get", return_value=mock_resp):
            assert client.is_available() is True

    def test_non_200_returns_false(self):
        client = PrometheusClient("http://prometheus:9090")
        mock_resp = MagicMock()
        mock_resp.status_code = 503
        with patch("requests.get", return_value=mock_resp):
            assert client.is_available() is False

    def test_connection_error_returns_false(self):
        client = PrometheusClient("http://prometheus:9090")
        with patch("requests.get", side_effect=Exception("timeout")):
            assert client.is_available() is False


# ---------------------------------------------------------------------------
# get_cluster_summary_from_prometheus
# ---------------------------------------------------------------------------

class TestGetClusterSummaryFromPrometheus:
    def _make_client(self, available=True, total_gpus=None, gpu_nodes=None):
        prom = MagicMock(spec=PrometheusClient)
        prom.is_available.return_value = available
        prom.get_total_gpus.return_value = total_gpus
        prom.get_gpu_nodes_count.return_value = gpu_nodes
        return prom

    def test_unavailable_prometheus_returns_none(self):
        prom = self._make_client(available=False)
        assert get_cluster_summary_from_prometheus(prom) is None

    def test_missing_total_gpus_returns_none(self):
        prom = self._make_client(available=True, total_gpus=None, gpu_nodes=489)
        assert get_cluster_summary_from_prometheus(prom) is None

    def test_missing_gpu_nodes_returns_none(self):
        prom = self._make_client(available=True, total_gpus=3912, gpu_nodes=None)
        assert get_cluster_summary_from_prometheus(prom) is None

    def test_both_metrics_present_returns_partial_summary(self):
        prom = self._make_client(available=True, total_gpus=3912, gpu_nodes=489)
        result = get_cluster_summary_from_prometheus(prom)
        assert result is not None
        assert result["total_gpus"] == 3912
        assert result["gpu_nodes"] == 489
        assert result["data_source"] == "prometheus_partial"

    def test_partial_summary_has_expected_keys(self):
        prom = self._make_client(available=True, total_gpus=100, gpu_nodes=10)
        result = get_cluster_summary_from_prometheus(prom)
        assert "total_gpus" in result
        assert "gpu_nodes" in result
        assert "data_source" in result
