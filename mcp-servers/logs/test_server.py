
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

import server


class ValidationTests(unittest.TestCase):
    def test_valid_query_names(self):
        for name in server.LOG_QUERIES:
            self.assertEqual(server.validate_query_name(name), name)

    def test_query_name_is_case_insensitive(self):
        self.assertEqual(server.validate_query_name(" ERRORS "), "errors")

    def test_unknown_query_is_rejected(self):
        with self.assertRaises(ValueError):
            server.validate_query_name("arbitrary_logql")

    def test_valid_services(self):
        for service in server.SERVICES:
            self.assertEqual(server.validate_service(service), service)

    def test_service_is_case_insensitive(self):
        self.assertEqual(server.validate_service(" ORDERS "), "orders")

    def test_unknown_service_is_rejected(self):
        with self.assertRaises(ValueError):
            server.validate_service("postgres")

    def test_none_service_is_allowed(self):
        self.assertIsNone(server.validate_service(None))

    def test_build_logql_uses_fixed_selector(self):
        query = server.build_logql("errors", "orders")
        self.assertTrue(query.startswith('{project="shira",service="orders"}'))
        self.assertIn("error", query.lower())

    def test_build_logql_rejects_injection(self):
        with self.assertRaises(ValueError):
            server.build_logql('errors"} |= "secret', "orders")

class SettingsTests(unittest.TestCase):
    def test_invalid_integer_setting_is_rejected(self):
        with patch.dict("os.environ", {"TEST_NUMBER": "not-a-number"}):
            with self.assertRaises(ValueError):
                server.bounded_env_int("TEST_NUMBER", 5, 1, 10)

    def test_integer_setting_outside_bounds_is_rejected(self):
        with patch.dict("os.environ", {"TEST_NUMBER": "100"}):
            with self.assertRaises(ValueError):
                server.bounded_env_int("TEST_NUMBER", 5, 1, 10)

    def test_invalid_timeout_is_rejected(self):
        with patch.dict("os.environ", {"TEST_TIMEOUT": "0"}):
            with self.assertRaises(ValueError):
                server.positive_env_float("TEST_TIMEOUT", 5.0)


class ResponseParsingTests(unittest.IsolatedAsyncioTestCase):
    async def test_valid_loki_response(self):
        body = {
            "status": "success",
            "data": {
                "resultType": "streams",
                "result": [
                    {
                        "stream": {
                            "service": "orders",
                            "detected_level": "error",
                        },
                        "values": [["123456789", "database connection failed"]],
                    }
                ],
            },
        }

        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.headers = {"content-length": str(len(
            __import__("json").dumps(body).encode()
        ))}
        mock_response.aiter_bytes = MagicMock()
        mock_response.aiter_bytes.return_value = self._chunks(body)

        with patch.object(server, "mcp") as mock_mcp:
            mock_context = MagicMock()
            mock_lifespan = {
                "client": mock_client,
                "semaphore": __import__("asyncio").Semaphore(1),
            }
            mock_context.request_context.lifespan_context = mock_lifespan
            mock_mcp.get_context.return_value = mock_context

            stream_cm = MagicMock()
            stream_cm.__aenter__ = AsyncMock(return_value=mock_response)
            stream_cm.__aexit__ = AsyncMock(return_value=False)
            mock_client.stream.return_value = stream_cm

            result = await server.execute_query("errors", "orders", 10, 5)

        self.assertTrue(result["success"])
        self.assertEqual(result["result_count"], 1)
        self.assertEqual(result["results"][0]["service"], "orders")
        self.assertEqual(
            result["results"][0]["line"], "database connection failed"
        )
    
    async def test_oversized_response_is_rejected(self):
        response = MagicMock()
        response.status_code = 200
        response.headers = {
            "content-length": str(server.settings.max_response_bytes + 1)
        }

        with self.assertRaisesRegex(ValueError, "size limit"):
            await server.read_limited_json(response)

    async def _chunks(self, body):
        import json
        yield json.dumps(body).encode()

    async def test_invalid_json_is_rejected(self):
        response = MagicMock()
        response.status_code = 200
        response.headers = {}
        response.aiter_bytes = MagicMock()
        response.aiter_bytes.return_value = self._raw_chunks(b"not-json")

        with self.assertRaises(ValueError):
            await server.read_limited_json(response)

    async def _raw_chunks(self, data):
        yield data


class ExecuteFailureTests(unittest.IsolatedAsyncioTestCase):
    async def test_invalid_limit_is_rejected(self):
        with self.assertRaises(ValueError):
            await server.execute_query(
                "errors", "orders", server.settings.max_entries + 1, 5
            )

    async def test_invalid_range_is_rejected(self):
        with self.assertRaises(ValueError):
            await server.execute_query("errors", "orders", 5, 0)

    async def test_unknown_query_is_rejected(self):
        with self.assertRaises(ValueError):
            await server.execute_query("free_form", "orders", 5, 5)

    async def test_unknown_service_is_rejected(self):
        with self.assertRaises(ValueError):
            await server.execute_query("errors", "postgres", 5, 5)
    
    async def test_loki_http_503(self):
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.status_code = 503

        stream_cm = MagicMock()
        stream_cm.__aenter__ = AsyncMock(return_value=mock_response)
        stream_cm.__aexit__ = AsyncMock(return_value=False)
        mock_client.stream.return_value = stream_cm

        with patch.object(server, "mcp") as mock_mcp:
            context = MagicMock()
            context.request_context.lifespan_context = {
                "client": mock_client,
                "semaphore": __import__("asyncio").Semaphore(1),
            }
            mock_mcp.get_context.return_value = context

            result = await server.execute_query("errors", "orders", 5, 5)

        self.assertFalse(result["success"])
        self.assertIn("503", result["error"])

    async def test_loki_timeout(self):
        mock_client = MagicMock()
        mock_client.stream.side_effect = httpx.TimeoutException("timed out")

        with patch.object(server, "mcp") as mock_mcp:
            context = MagicMock()
            context.request_context.lifespan_context = {
                "client": mock_client,
                "semaphore": __import__("asyncio").Semaphore(1),
            }
            mock_mcp.get_context.return_value = context

            result = await server.execute_query("errors", "orders", 5, 5)

        self.assertFalse(result["success"])
        self.assertIn("timed out", result["error"])


if __name__ == "__main__":
    unittest.main()
