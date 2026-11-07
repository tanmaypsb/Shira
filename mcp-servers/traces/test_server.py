import asyncio
import json
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

import server


class ValidationTests(unittest.TestCase):
    def test_valid_services(self):
        for service in server.SERVICES:
            self.assertEqual(server.validate_service(service), service)

    def test_service_case_insensitive(self):
        self.assertEqual(server.validate_service(" ORDERS "), "orders")

    def test_unknown_service_rejected(self):
        with self.assertRaises(ValueError):
            server.validate_service("postgres")

    def test_none_service_allowed(self):
        self.assertIsNone(server.validate_service(None))

    def test_valid_trace_id(self):
        trace_id = "7b88726f12aadc454c957686e1a3d819"
        self.assertEqual(server.validate_trace_id(trace_id), trace_id)

    def test_trace_id_case_insensitive(self):
        trace_id = "7B88726F12AADC454C957686E1A3D819"
        self.assertEqual(
            server.validate_trace_id(trace_id),
            trace_id.lower(),
        )

    def test_invalid_trace_id_length(self):
        with self.assertRaises(ValueError):
            server.validate_trace_id("1234")

    def test_invalid_trace_id_characters(self):
        with self.assertRaises(ValueError):
            server.validate_trace_id("z" * 32)

    def test_zero_trace_id_rejected(self):
        with self.assertRaises(ValueError):
            server.validate_trace_id("0" * 32)

    def test_valid_limits(self):
        self.assertEqual(server.validate_limit(1), 1)
        self.assertEqual(
            server.validate_limit(server.settings.max_traces),
            server.settings.max_traces,
        )

    def test_invalid_limit_rejected(self):
        with self.assertRaises(ValueError):
            server.validate_limit(0)

        with self.assertRaises(ValueError):
            server.validate_limit(server.settings.max_traces + 1)

    def test_valid_range(self):
        self.assertEqual(server.validate_range_minutes(5), 5)

    def test_invalid_range_rejected(self):
        with self.assertRaises(ValueError):
            server.validate_range_minutes(0)

        with self.assertRaises(ValueError):
            server.validate_range_minutes(
                server.settings.max_range_minutes + 1
            )


class SettingsTests(unittest.TestCase):
    def test_invalid_integer_setting(self):
        with patch.dict("os.environ", {"TEST_NUMBER": "invalid"}):
            with self.assertRaises(ValueError):
                server.bounded_env_int("TEST_NUMBER", 5, 1, 10)

    def test_integer_out_of_bounds(self):
        with patch.dict("os.environ", {"TEST_NUMBER": "100"}):
            with self.assertRaises(ValueError):
                server.bounded_env_int("TEST_NUMBER", 5, 1, 10)

    def test_invalid_timeout(self):
        with patch.dict("os.environ", {"TEST_TIMEOUT": "0"}):
            with self.assertRaises(ValueError):
                server.positive_env_float("TEST_TIMEOUT", 5.0)


class ResponseParsingTests(unittest.IsolatedAsyncioTestCase):
    async def test_valid_json_response(self):
        body = {"batches": []}
        response = MagicMock()
        response.headers = {
            "content-length": str(len(json.dumps(body).encode()))
        }
        response.aiter_bytes = MagicMock()
        response.aiter_bytes.return_value = self._chunks(
            json.dumps(body).encode()
        )

        result = await server.read_limited_json(response)
        self.assertEqual(result, body)

    async def test_oversized_content_length(self):
        response = MagicMock()
        response.headers = {
            "content-length": str(server.settings.max_response_bytes + 1)
        }

        with self.assertRaisesRegex(ValueError, "size limit"):
            await server.read_limited_json(response)

    async def test_oversized_stream(self):
        response = MagicMock()
        response.headers = {}
        response.aiter_bytes = MagicMock()
        response.aiter_bytes.return_value = self._chunks(
            b"x" * (server.settings.max_response_bytes + 1)
        )

        with self.assertRaisesRegex(ValueError, "size limit"):
            await server.read_limited_json(response)

    async def test_invalid_json(self):
        response = MagicMock()
        response.headers = {}
        response.aiter_bytes = MagicMock()
        response.aiter_bytes.return_value = self._chunks(b"not-json")

        with self.assertRaisesRegex(ValueError, "invalid JSON"):
            await server.read_limited_json(response)

    async def test_non_object_json(self):
        response = MagicMock()
        response.headers = {}
        response.aiter_bytes = MagicMock()
        response.aiter_bytes.return_value = self._chunks(b"[]")

        with self.assertRaisesRegex(ValueError, "JSON object"):
            await server.read_limited_json(response)

    async def _chunks(self, data):
        yield data


class TempoGetTests(unittest.IsolatedAsyncioTestCase):
    async def test_http_503_rejected(self):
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
                "semaphore": asyncio.Semaphore(1),
            }
            mock_mcp.get_context.return_value = context

            with self.assertRaisesRegex(RuntimeError, "503"):
                await server.tempo_get("/api/search")


if __name__ == "__main__":
    unittest.main()