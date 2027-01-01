
# A scoped launch bypasses all V1 fixture settings.
if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        from shira.mcp import main

        main("code")
        raise SystemExit

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP


logging.basicConfig(
    level=os.getenv("SHIRA_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

logger = logging.getLogger("shira.code-mcp")


REPOSITORY_ROOT = Path(
    os.getenv("SHIRA_REPOSITORY_ROOT", Path(__file__).resolve().parents[2])
).resolve()

SERVICES = {"gateway", "orders", "payments", "inventory"}

# Supported programming languages, source files, and code-related formats.
# Files outside this allowlist cannot be read or searched.
SOURCE_EXTENSIONS = {
    # Python
    ".py", ".pyi",

    # JavaScript / TypeScript
    ".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx",

    # C / C++ / C#
    ".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hxx", ".cs",

    # JVM languages
    ".java", ".kt", ".kts", ".scala", ".sc", ".groovy", ".gvy",

    # Systems programming
    ".go", ".rs", ".swift", ".zig", ".d", ".nim", ".cr",

    # Scripting languages
    ".php", ".rb", ".rake", ".lua", ".pl", ".pm",
    ".sh", ".bash", ".zsh", ".fish", ".ps1", ".psm1",

    # Functional languages
    ".hs", ".lhs", ".ml", ".mli",
    ".clj", ".cljs", ".cljc",
    ".ex", ".exs", ".erl", ".hrl", ".elm",
    ".f", ".f90", ".f95",

    # Other languages
    ".dart", ".r", ".jl", ".m", ".mm",
    ".pas", ".pp", ".cob", ".cbl", ".asm", ".s",

    # Web technologies
    ".html", ".htm", ".css", ".scss", ".sass",
    ".less", ".vue", ".svelte",

    # Query, schema, and infrastructure code
    ".sql", ".graphql", ".gql", ".proto", ".sol", ".tf",

    # Hardware description languages
    ".v", ".sv", ".vhd", ".vhdl",
}

SOURCE_ROOTS = {
    service: REPOSITORY_ROOT / "apps" / service / "app"
    for service in SERVICES
}


@dataclass(frozen=True)
class Settings:
    max_file_bytes: int
    max_search_results: int
    max_search_bytes: int


def bounded_env_int(
    name: str,
    default: int,
    minimum: int,
    maximum: int,
) -> int:
    raw = os.getenv(name, str(default))

    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc

    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")

    return value


def load_settings() -> Settings:
    return Settings(
        max_file_bytes=bounded_env_int(
            "SHIRA_CODE_MAX_FILE_BYTES", 262_144, 1024, 2_097_152
        ),
        max_search_results=bounded_env_int(
            "SHIRA_CODE_MAX_SEARCH_RESULTS", 100, 1, 500
        ),
        max_search_bytes=bounded_env_int(
            "SHIRA_CODE_MAX_SEARCH_BYTES", 5_242_880, 1024, 20_971_520
        ),
    )


settings = load_settings()

mcp = FastMCP("Shira Code Server")


def validate_service(service: str) -> str:
    service = service.strip().lower()

    if service not in SERVICES:
        raise ValueError(
            "Unknown service. Choose gateway, orders, payments, or inventory."
        )

    return service


def get_source_root(service: str) -> Path:
    service = validate_service(service)
    root = SOURCE_ROOTS[service].resolve()

    if not root.is_dir():
        raise ValueError(f"Source directory for {service} does not exist")

    if not root.is_relative_to(REPOSITORY_ROOT):
        raise ValueError("Source directory escapes the repository root")

    return root


def is_supported_source_file(path: Path) -> bool:
    return path.suffix.lower() in SOURCE_EXTENSIONS


def resolve_source_file(service: str, file_path: str) -> Path:
    root = get_source_root(service)

    if not file_path or not file_path.strip():
        raise ValueError("file_path cannot be empty")

    supplied_path = Path(file_path)

    if supplied_path.is_absolute():
        raise ValueError("Absolute file paths are not allowed")

    if any(part in {"..", "."} for part in supplied_path.parts):
        raise ValueError("Relative traversal components are not allowed")

    target = (root / supplied_path).resolve()

    if not target.is_relative_to(root):
        raise ValueError("File path escapes the service source directory")

    if not target.is_file():
        raise ValueError("Source file does not exist")

    if not is_supported_source_file(target):
        raise ValueError(
            f"Unsupported source file extension: {target.suffix}"
        )

    return target


def relative_source_path(service: str, target: Path) -> str:
    root = get_source_root(service)
    return target.relative_to(root).as_posix()


def read_source_text(target: Path) -> str:
    try:
        size = target.stat().st_size
    except OSError as exc:
        raise ValueError("Unable to inspect source file") from exc

    if size > settings.max_file_bytes:
        raise ValueError("Source file exceeds the configured size limit")

    try:
        return target.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError("Unable to read source file as UTF-8") from exc


@mcp.tool()
async def list_code_files(service: str) -> dict[str, Any]:
    """List supported source files available for a Shira service."""
    try:
        service = validate_service(service)
        root = get_source_root(service)

        files = sorted(
            path.relative_to(root).as_posix()
            for path in root.rglob("*")
            if path.is_file()
            and is_supported_source_file(path)
            and path.resolve().is_relative_to(root)
        )

        return {
            "success": True,
            "service": service,
            "file_count": len(files),
            "files": files,
        }

    except (ValueError, OSError) as exc:
        logger.warning("Unable to list code files: %s", exc)

        return {
            "success": False,
            "error": str(exc),
            "files": [],
        }


@mcp.tool()
async def read_code_file(
    service: str,
    file_path: str,
) -> dict[str, Any]:
    """Read a bounded source file from a Shira service."""
    try:
        service = validate_service(service)
        target = resolve_source_file(service, file_path)
        content = read_source_text(target)

        return {
            "success": True,
            "service": service,
            "file_path": relative_source_path(service, target),
            "size_bytes": target.stat().st_size,
            "content": content,
        }

    except (ValueError, OSError) as exc:
        logger.warning("Unable to read code file: %s", exc)

        return {
            "success": False,
            "error": str(exc),
        }


@mcp.tool()
async def search_code(
    search_term: str,
    service: str | None = None,
    case_sensitive: bool = False,
    limit: int = 20,
) -> dict[str, Any]:
    """Search supported source files across Shira services."""
    try:
        if not search_term or not search_term.strip():
            raise ValueError("search_term cannot be empty")

        if len(search_term) > 200:
            raise ValueError("search_term cannot exceed 200 characters")

        if not 1 <= limit <= settings.max_search_results:
            raise ValueError(
                f"limit must be between 1 and {settings.max_search_results}"
            )

        selected_services = (
            [validate_service(service)]
            if service is not None
            else sorted(SERVICES)
        )

        matches: list[dict[str, Any]] = []
        total_bytes = 0
        truncated = False

        needle = search_term if case_sensitive else search_term.casefold()

        for selected_service in selected_services:
            root = get_source_root(selected_service)

            files = sorted(
                path for path in root.rglob("*")
                if path.is_file()
                and is_supported_source_file(path)
            )

            for target in files:
                resolved = target.resolve()

                if not resolved.is_relative_to(root):
                    continue

                try:
                    size = resolved.stat().st_size
                except OSError:
                    continue

                total_bytes += size

                if total_bytes > settings.max_search_bytes:
                    truncated = True
                    break

                try:
                    content = resolved.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    continue

                for line_number, line in enumerate(
                    content.splitlines(), start=1
                ):
                    haystack = line if case_sensitive else line.casefold()

                    if needle in haystack:
                        matches.append(
                            {
                                "service": selected_service,
                                "file_path": relative_source_path(
                                    selected_service, resolved
                                ),
                                "line_number": line_number,
                                "line": line.strip()[:500],
                            }
                        )

                        if len(matches) >= limit:
                            truncated = True
                            break

                if truncated:
                    break

            if truncated:
                break

        return {
            "success": True,
            "search_term": search_term,
            "match_count": len(matches),
            "truncated": truncated,
            "matches": matches,
        }

    except (ValueError, OSError) as exc:
        logger.warning("Code search failed: %s", exc)

        return {
            "success": False,
            "error": str(exc),
            "matches": [],
        }


if __name__ == "__main__":
    mcp.run()
