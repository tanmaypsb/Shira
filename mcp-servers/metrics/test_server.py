
import asyncio
import httpx
import unittest

from unittest.mock import AsyncMock, MagicMock, patch

import server

from server import (
    SUPPORTED_QUERIES,
    MetricsError,
    apply_service_filter,
    read_limited_response,
    validate_query_name,
    validate_service,
)


class TestQueryValidation(unittest.TestCase):
    def test_all_expected_queries_are_registered(self):
        self.assertEqual(
            set(SUPPORTED_QUERIES),
            {
                "request_rate",
                "request_count",
                "average_request_duration",
                "http_5xx_rate",
            },
        )

    def test_valid_query_name(self):
        self.assertEqual(validate_query_name("request_rate"), "request_rate")

    def test_query_name_trims_whitespace(self):
        self.assertEqual(validate_query_name(" request_rate "), "request_rate")

    def test_empty_query_name_is_rejected(self):
        with self.assertRaises(MetricsError):
            validate_query_name("")

    def test_unknown_query_name_is_rejected(self):
        with self.assertRaises(MetricsError):
            validate_query_name("delete_everything")

    def test_non_string_query_name_is_rejected(self):
        with self.assertRaises(MetricsError):
            validate_query_name(None)


class TestServiceValidation(unittest.TestCase):
    def test_valid_services(self):
        for service in ("gateway", "orders", "payments", "inventory"):
            with self.subTest(service=service):
                self.assertEqual(validate_service(service), service)

    def test_none_means_all_services(self):
        self.assertIsNone(validate_service(None))

    def test_unknown_service_is_rejected(self):
        with self.assertRaises(MetricsError):
            validate_service("unknown")

    def test_empty_service_is_rejected(self):
        with self.assertRaises(MetricsError):
            validate_service("")

    def test_non_string_service_is_rejected(self):
        with self.assertRaises(MetricsError):
            validate_service(123)


class TestServiceFilter(unittest.TestCase):
    def test_orders_filter_restricts_query(self):
        query = SUPPORTED_QUERIES["request_rate"]
        filtered = apply_service_filter(query, "orders")

        self.assertIn('job="shira-orders"', filtered)
        self.assertNotIn('job=~"shira-', filtered)

    def test_each_service_filter_is_applied(self):
        for service in ("gateway", "orders", "payments", "inventory"):
            with self.subTest(service=service):
                filtered = apply_service_filter(
                    SUPPORTED_QUERIES["request_rate"],
                    service,
                )
                self.assertIn(f'job="shira-{service}"', filtered)

    def test_none_preserves_all_services_query(self):
        query = SUPPORTED_QUERIES["request_rate"]
        self.assertEqual(apply_service_filter(query, None), query)

    def test_filter_applies_to_all_metric_selectors(self):
        query = SUPPORTED_QUERIES["average_request_duration"]
        filtered = apply_service_filter(query, "orders")

        self.assertEqual(filtered.count('job="shira-orders"'), 2)
        self.assertNotIn('job=~"shira-', filtered)


class TestPrometheusResponseParsing(unittest.IsolatedAsyncioTestCase):
    async def test_valid_json_response(self):
        response = httpx.Response(
            200,
            json={"status": "success", "data": {"result": []}},
        )

        result = await read_limited_response(response, 1024)

        self.assertEqual(result["status"], "success")

    async def test_invalid_json_is_rejected(self):
        response = httpx.Response(200, content=b"not valid json")

        with self.assertRaisesRegex(MetricsError, "invalid JSON"):
            await read_limited_response(response, 1024)

    async def test_non_object_json_is_rejected(self):
        response = httpx.Response(200, json=["unexpected", "list"])

        with self.assertRaisesRegex(MetricsError, "unexpected response format"):
            await read_limited_response(response, 1024)

    async def test_oversized_response_is_rejected(self):
        response = httpx.Response(200, content=b"x" * 100)

        with self.assertRaisesRegex(MetricsError, "size limit"):
            await read_limited_response(response, 50)

    async def test_invalid_content_length_is_rejected(self):
        response = httpx.Response(
            200,
            content=b"{}",
            headers={"content-length": "invalid"},
        )

        with self.assertRaisesRegex(MetricsError, "invalid Content-Length"):
            await read_limited_response(response, 1024)

    async def test_oversized_declared_content_length_is_rejected(self):
        response = httpx.Response(
            200,
            content=b"{}",
            headers={"content-length": "2048"},
        )

        with self.assertRaisesRegex(MetricsError, "size limit"):
            await read_limited_response(response, 1024)


class TestExecuteQueryFailures(unittest.IsolatedAsyncioTestCase):
    def make_runtime(self):
        runtime = MagicMock()
        runtime.semaphore = asyncio.Semaphore(1)
        return runtime

    def mock_context(self, runtime):
        patcher = patch.object(server.mcp, "get_context")
        mock_get_context = patcher.start()
        self.addCleanup(patcher.stop)

        mock_get_context.return_value.request_context.lifespan_context = runtime
        return mock_get_context

    def mock_stream_response(self, runtime, status_code=200):
        response = MagicMock()
        response.status_code = status_code

        stream_context = MagicMock()
        stream_context.__aenter__ = AsyncMock(return_value=response)
        stream_context.__aexit__ = AsyncMock(return_value=False)

        runtime.client.stream = MagicMock(return_value=stream_context)
        return response

    async def test_prometheus_timeout_is_handled(self):
        runtime = self.make_runtime()
        runtime.client.stream = MagicMock(
            side_effect=httpx.TimeoutException("Request timed out")
        )
        self.mock_context(runtime)

        result = await server.query_shira_metrics("request_rate", "orders")

        self.assertEqual(
            result,
            {"success": False, "error": "Prometheus request timed out"},
        )

    async def test_prometheus_http_503_is_handled(self):
        runtime = self.make_runtime()
        self.mock_stream_response(runtime, status_code=503)
        self.mock_context(runtime)

        result = await server.query_shira_metrics("request_rate", "orders")

        self.assertEqual(
            result,
            {"success": False, "error": "Prometheus returned HTTP 503"},
        )

    async def test_prometheus_query_error_is_handled(self):
        runtime = self.make_runtime()
        response = self.mock_stream_response(runtime)
        self.mock_context(runtime)

        async def fake_read_response(response, max_bytes):
            return {
                "status": "error",
                "errorType": "bad_data",
                "error": "Sensitive upstream details",
            }

        with patch.object(
            server,
            "read_limited_response",
            side_effect=fake_read_response,
        ):
            result = await server.query_shira_metrics("request_rate", "orders")

        self.assertEqual(
            result,
            {
                "success": False,
                "error": "Prometheus query failed (bad_data)",
            },
        )
        self.assertNotIn("Sensitive upstream details", result["error"])

    async def run_query_with_payload(self, payload):
        runtime = self.make_runtime()
        response = self.mock_stream_response(runtime)
        self.mock_context(runtime)

        with patch.object(
            server,
            "read_limited_response",
            new=AsyncMock(return_value=payload),
        ):
            return await server.query_shira_metrics("request_rate", "orders")

    async def test_invalid_prometheus_data_object_is_rejected(self):
        result = await self.run_query_with_payload(
            {"status": "success", "data": []}
        )

        self.assertEqual(
            result,
            {"success": False, "error": "Prometheus returned an invalid data object"},
        )

    async def test_invalid_prometheus_result_list_is_rejected(self):
        result = await self.run_query_with_payload(
            {
                "status": "success",
                "data": {"resultType": "vector", "result": {}},
            }
        )

        self.assertEqual(
            result,
            {"success": False, "error": "Prometheus returned an invalid result list"},
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
