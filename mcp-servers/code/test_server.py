
import asyncio
import unittest
from pathlib import Path

import server


class TestServiceValidation(unittest.TestCase):
    def test_valid_services(self):
        for service in ("gateway", "orders", "payments", "inventory"):
            with self.subTest(service=service):
                self.assertEqual(server.validate_service(service), service)

    def test_service_normalization(self):
        self.assertEqual(server.validate_service(" PAYMENTS "), "payments")

    def test_invalid_service(self):
        with self.assertRaises(ValueError):
            server.validate_service("unknown")

    def test_source_roots_inside_repository(self):
        for service in server.SERVICES:
            with self.subTest(service=service):
                root = server.get_source_root(service)
                self.assertTrue(root.is_relative_to(server.REPOSITORY_ROOT))


class TestPathValidation(unittest.TestCase):
    def test_valid_source_file(self):
        target = server.resolve_source_file("gateway", "main.py")
        self.assertTrue(target.is_file())
        self.assertTrue(
            target.is_relative_to(server.get_source_root("gateway"))
        )

    def test_absolute_path_rejected(self):
        with self.assertRaises(ValueError):
            server.resolve_source_file("gateway", "/etc/passwd")

    def test_parent_traversal_rejected(self):
        with self.assertRaises(ValueError):
            server.resolve_source_file("gateway", "../main.py")

    def test_nested_parent_traversal_rejected(self):
        with self.assertRaises(ValueError):
            server.resolve_source_file("gateway", "subdir/../../main.py")

    def test_non_python_file_rejected(self):
        with self.assertRaises(ValueError):
            server.resolve_source_file("gateway", "Dockerfile")

    def test_empty_path_rejected(self):
        with self.assertRaises(ValueError):
            server.resolve_source_file("gateway", "")

    def test_missing_file_rejected(self):
        with self.assertRaises(ValueError):
            server.resolve_source_file("gateway", "missing.py")


class TestSourceReading(unittest.TestCase):
    def test_read_gateway_source(self):
        target = server.resolve_source_file("gateway", "main.py")
        content = server.read_source_text(target)

        self.assertIsInstance(content, str)
        self.assertIn("health_check", content)

    def test_file_size_limit(self):
        target = server.resolve_source_file("gateway", "main.py")
        original_limit = server.settings.max_file_bytes

        try:
            server.settings = server.Settings(
                max_file_bytes=1,
                max_search_results=original_limit,
                max_search_bytes=original_limit,
            )

            with self.assertRaises(ValueError):
                server.read_source_text(target)

        finally:
            server.settings = server.Settings(
                max_file_bytes=original_limit,
                max_search_results=100,
                max_search_bytes=5_242_880,
            )


class TestCodeTools(unittest.TestCase):
    def test_list_code_files(self):
        result = asyncio.run(server.list_code_files("gateway"))

        self.assertTrue(result["success"])
        self.assertGreater(result["file_count"], 0)
        self.assertIn("main.py", result["files"])

    def test_list_invalid_service(self):
        result = asyncio.run(server.list_code_files("unknown"))

        self.assertFalse(result["success"])
        self.assertEqual(result["files"], [])

    def test_read_code_file(self):
        result = asyncio.run(
            server.read_code_file("gateway", "main.py")
        )

        self.assertTrue(result["success"])
        self.assertIn("health_check", result["content"])
        self.assertEqual(result["file_path"], "main.py")

    def test_read_invalid_path(self):
        result = asyncio.run(
            server.read_code_file("gateway", "../main.py")
        )

        self.assertFalse(result["success"])

    def test_search_code(self):
        result = asyncio.run(
            server.search_code(
                search_term="health_check",
                service="gateway",
            )
        )

        self.assertTrue(result["success"])
        self.assertGreater(result["match_count"], 0)

    def test_search_case_insensitive(self):
        result = asyncio.run(
            server.search_code(
                search_term="HEALTH_CHECK",
                service="gateway",
                case_sensitive=False,
            )
        )

        self.assertTrue(result["success"])
        self.assertGreater(result["match_count"], 0)

    def test_search_case_sensitive(self):
        result = asyncio.run(
            server.search_code(
                search_term="HEALTH_CHECK",
                service="gateway",
                case_sensitive=True,
            )
        )

        self.assertTrue(result["success"])
        self.assertEqual(result["match_count"], 0)

    def test_search_empty_term(self):
        result = asyncio.run(
            server.search_code(search_term=" ")
        )

        self.assertFalse(result["success"])

    def test_search_invalid_service(self):
        result = asyncio.run(
            server.search_code(
                search_term="health_check",
                service="unknown",
            )
        )

        self.assertFalse(result["success"])

    def test_search_invalid_limit(self):
        result = asyncio.run(
            server.search_code(
                search_term="health_check",
                limit=0,
            )
        )

        self.assertFalse(result["success"])


if __name__ == "__main__":
    unittest.main()
