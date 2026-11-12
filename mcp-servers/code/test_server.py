
import asyncio
import tempfile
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

    def test_unsupported_file_rejected(self):
        with self.assertRaises(ValueError):
            server.resolve_source_file("gateway", "Dockerfile")

    def test_sensitive_and_unsupported_extensions_rejected(self):
        for filename in (
            ".env",
            "private.pem",
            "config.json",
            "notes.txt",
            "requirements.lock",
        ):
            with self.subTest(filename=filename):
                with self.assertRaises(ValueError):
                    server.resolve_source_file("gateway", filename)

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
        original_settings = server.settings

        try:
            server.settings = server.Settings(
                max_file_bytes=1,
                max_search_results=original_settings.max_search_results,
                max_search_bytes=original_settings.max_search_bytes,
            )

            with self.assertRaises(ValueError):
                server.read_source_text(target)

        finally:
            server.settings = original_settings


class TestMultiLanguageSupport(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory( dir=server.REPOSITORY_ROOT )

        self.original_source_roots = server.SOURCE_ROOTS.copy()

        self.test_root = Path(self.temp_dir.name) / "gateway" / "app"
        self.test_root.mkdir(parents=True)

        server.SOURCE_ROOTS["gateway"] = self.test_root

        self.test_files = {
            "main.py": "def health_check():\n    return 'python_marker'\n",
            "app.js": "function healthCheck() { return 'javascript_marker'; }\n",
            "app.ts": "const typescriptMarker: string = 'typescript_marker';\n",
            "Main.java": "class Main { String value = 'java_marker'; }\n",
            "main.go": "package main\n// go_marker\n",
            "main.rs": "fn main() { let value = \"rust_marker\"; }\n",
            "main.cpp": "// cpp_marker\nint main() { return 0; }\n",
        }

        for filename, content in self.test_files.items():
            (self.test_root / filename).write_text(
                content,
                encoding="utf-8",
            )

        # Add unsupported files to verify filtering.
        (self.test_root / ".env").write_text(
            "SECRET_KEY=do_not_read",
            encoding="utf-8",
        )

        (self.test_root / "config.json").write_text(
            '{"private": "do_not_read"}',
            encoding="utf-8",
        )

    def tearDown(self):
        server.SOURCE_ROOTS.clear()
        server.SOURCE_ROOTS.update(self.original_source_roots)

        self.temp_dir.cleanup()

    def test_supported_extensions(self):
        supported_files = (
            "app.js",
            "app.ts",
            "Main.java",
            "main.go",
            "main.rs",
            "main.cpp",
            "main.py",
        )

        for filename in supported_files:
            with self.subTest(filename=filename):
                target = server.resolve_source_file("gateway", filename)
                self.assertTrue(target.is_file())

    def test_list_multiple_languages(self):
        result = asyncio.run(server.list_code_files("gateway"))

        self.assertTrue(result["success"])

        for filename in self.test_files:
            with self.subTest(filename=filename):
                self.assertIn(filename, result["files"])

        self.assertNotIn(".env", result["files"])
        self.assertNotIn("config.json", result["files"])

    def test_read_javascript_file(self):
        result = asyncio.run(
            server.read_code_file("gateway", "app.js")
        )

        self.assertTrue(result["success"])
        self.assertIn("javascript_marker", result["content"])

    def test_read_typescript_file(self):
        result = asyncio.run(
            server.read_code_file("gateway", "app.ts")
        )

        self.assertTrue(result["success"])
        self.assertIn("typescript_marker", result["content"])

    def test_read_java_file(self):
        result = asyncio.run(
            server.read_code_file("gateway", "Main.java")
        )

        self.assertTrue(result["success"])
        self.assertIn("java_marker", result["content"])

    def test_read_go_file(self):
        result = asyncio.run(
            server.read_code_file("gateway", "main.go")
        )

        self.assertTrue(result["success"])
        self.assertIn("go_marker", result["content"])

    def test_read_rust_file(self):
        result = asyncio.run(
            server.read_code_file("gateway", "main.rs")
        )

        self.assertTrue(result["success"])
        self.assertIn("rust_marker", result["content"])

    def test_read_cpp_file(self):
        result = asyncio.run(
            server.read_code_file("gateway", "main.cpp")
        )

        self.assertTrue(result["success"])
        self.assertIn("cpp_marker", result["content"])

    def test_search_across_languages(self):
        markers = {
            "javascript_marker": "app.js",
            "typescript_marker": "app.ts",
            "java_marker": "Main.java",
            "go_marker": "main.go",
            "rust_marker": "main.rs",
            "cpp_marker": "main.cpp",
        }

        for marker, expected_file in markers.items():
            with self.subTest(marker=marker):
                result = asyncio.run(
                    server.search_code(
                        search_term=marker,
                        service="gateway",
                    )
                )

                self.assertTrue(result["success"])
                self.assertGreater(result["match_count"], 0)

                matched_files = [
                    match["file_path"]
                    for match in result["matches"]
                ]

                self.assertIn(expected_file, matched_files)

    def test_search_does_not_include_unsupported_files(self):
        result = asyncio.run(
            server.search_code(
                search_term="do_not_read",
                service="gateway",
            )
        )

        self.assertTrue(result["success"])
        self.assertEqual(result["match_count"], 0)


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
