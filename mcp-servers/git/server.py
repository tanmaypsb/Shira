# A scoped launch bypasses all V1 fixture settings.
if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        from shira.mcp import main

        main("git")
        raise SystemExit

import asyncio
import logging
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP


logging.basicConfig(
    level=os.getenv("SHIRA_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

logger = logging.getLogger("shira.git-mcp")
mcp = FastMCP("Shira Git Server")

REPOSITORY_ROOT = Path(
    os.getenv(
        "SHIRA_REPOSITORY_ROOT",
        Path(__file__).resolve().parents[2],
    )
).resolve()


@dataclass(frozen=True)
class Settings:
    command_timeout: float
    max_output_bytes: int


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
        raise ValueError(
            f"{name} must be between {minimum} and {maximum}"
        )

    return value


def bounded_env_float(
    name: str,
    default: float,
    minimum: float,
    maximum: float,
) -> float:
    raw = os.getenv(name, str(default))

    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number") from exc

    if not minimum <= value <= maximum:
        raise ValueError(
            f"{name} must be between {minimum} and {maximum}"
        )

    return value


def load_settings() -> Settings:
    return Settings(
        command_timeout=bounded_env_float(
            "SHIRA_GIT_TIMEOUT", 10.0, 1.0, 60.0
        ),
        max_output_bytes=bounded_env_int(
            "SHIRA_GIT_MAX_OUTPUT_BYTES",
            1_048_576,
            4096,
            10_485_760,
        ),
    )


settings = load_settings()


def validate_repository_root() -> None:
    if not REPOSITORY_ROOT.is_dir():
        raise RuntimeError(
            "Configured repository directory does not exist."
        )

    env = os.environ.copy()
    env.update({
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_SYSTEM": os.devnull,
        "GIT_TERMINAL_PROMPT": "0",
    })

    try:
        result = subprocess.run(
            [
                "git",
                "-C",
                str(REPOSITORY_ROOT),
                "rev-parse",
                "--is-inside-work-tree",
            ],
            capture_output=True,
            text=True,
            timeout=settings.command_timeout,
            env=env,
            check=False,
        )

    except (subprocess.TimeoutExpired, OSError) as exc:
        raise RuntimeError(
            "Unable to validate the configured Git repository."
        ) from exc

    if result.returncode != 0 or result.stdout.strip() != "true":
        raise RuntimeError(
            "Configured directory is not a valid Git working tree."
        )


def validate_revision(revision: str) -> str:
    """Validate a Git revision without allowing option injection."""

    if not isinstance(revision, str):
        raise ValueError("Revision must be a string.")

    revision = revision.strip()

    if (
        not revision
        or len(revision) > 128
        or revision.startswith("-")
        or not re.fullmatch(r"[A-Za-z0-9_./@^{}~:+-]+", revision)
    ):
        raise ValueError("Invalid Git revision.")

    return revision


def validate_repo_path(path: str) -> str:
    """Validate a repository-relative path."""

    if not isinstance(path, str):
        raise ValueError("Path must be a string.")

    path = path.strip()

    if (
        not path
        or len(path) > 1024
        or path.startswith("/")
        or "\\" in path
        or "\x00" in path
    ):
        raise ValueError("Invalid repository path.")

    parts = Path(path).parts

    if any(part in {".", ".."} for part in parts):
        raise ValueError("Path traversal is not allowed.")

    return path


def validate_limit(limit: int, maximum: int = 100) -> int:
    """Validate a bounded result limit."""

    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValueError("Limit must be an integer.")

    if not 1 <= limit <= maximum:
        raise ValueError(
            f"Limit must be between 1 and {maximum}."
        )

    return limit


async def read_bounded(
    stream: asyncio.StreamReader,
    limit: int,
) -> bytes:
    chunks = []
    total = 0

    while True:
        chunk = await stream.read(65536)

        if not chunk:
            break

        total += len(chunk)

        if total > limit:
            raise ValueError(
                "Git command output exceeded the configured limit"
            )

        chunks.append(chunk)

    return b"".join(chunks)


async def run_git(args: list[str]) -> dict[str, Any]:
    """Execute a bounded, read-only Git command."""

    if (
        not args
        or any(
            not isinstance(arg, str) or "\x00" in arg
            for arg in args
        )
    ):
        return {
            "success": False,
            "error": "Invalid Git command arguments.",
        }

    if not REPOSITORY_ROOT.is_dir():
        return {
            "success": False,
            "error": "Configured repository directory does not exist.",
        }

    command = [
        "git",
        "--no-pager",
        "-c", "core.fsmonitor=false",
        "-c", "core.pager=cat",
        "-c", "core.hooksPath=/dev/null",
        "-C", str(REPOSITORY_ROOT),
        *args,
    ]

    env = os.environ.copy()
    env.update({
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_SYSTEM": os.devnull,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_PAGER": "cat",
        "PAGER": "cat",
        "GIT_ATTR_NOSYSTEM": "1",
    })

    process = None
    stdout_task = None
    stderr_task = None

    try:
        process = await asyncio.create_subprocess_exec(
            *command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )

        stdout_task = asyncio.create_task(
            read_bounded(
                process.stdout,
                settings.max_output_bytes,
            )
        )

        stderr_task = asyncio.create_task(
            read_bounded(
                process.stderr,
                settings.max_output_bytes,
            )
        )

        try:
            stdout, stderr, _ = await asyncio.wait_for(
                asyncio.gather(
                    stdout_task,
                    stderr_task,
                    process.wait(),
                ),
                timeout=settings.command_timeout,
            )

        except (asyncio.TimeoutError, ValueError):
            if process.returncode is None:
                process.kill()
                await process.wait()
            raise

        if process.returncode != 0:
            return {
                "success": False,
                "error": (
                    stderr.decode("utf-8", errors="replace").strip()
                    or "Git command failed."
                ),
            }

        return {
            "success": True,
            "output": stdout.decode(
                "utf-8",
                errors="replace",
            ),
        }

    except asyncio.TimeoutError:
        return {
            "success": False,
            "error": "Git command timed out.",
        }

    except ValueError as exc:
        return {
            "success": False,
            "error": str(exc),
        }

    except OSError:
        logger.exception("Unable to execute Git command")
        return {
            "success": False,
            "error": "Unable to execute Git.",
        }

    finally:
        if process is not None and process.returncode is None:
            process.kill()
            await process.wait()

        for task in (stdout_task, stderr_task):
            if task is not None and not task.done():
                task.cancel()

        pending_tasks = [
            task
            for task in (stdout_task, stderr_task)
            if task is not None
        ]

        if pending_tasks:
            await asyncio.gather(
                *pending_tasks,
                return_exceptions=True,
            )


@mcp.tool()
async def git_status() -> dict[str, Any]:
    """Get the current Git branch and working-tree status."""

    result = await run_git([
        "status",
        "--porcelain=v1",
        "--branch",
        "--untracked-files=normal",
    ])

    if not result["success"]:
        return result

    lines = result["output"].splitlines()

    if not lines:
        return {
            "success": False,
            "error": "Git returned an unexpected status response.",
        }

    branch_line = lines[0]

    if not branch_line.startswith("## "):
        return {
            "success": False,
            "error": "Unable to determine the current branch.",
        }

    return {
        "success": True,
        "branch": branch_line[3:],
        "clean": len(lines) == 1,
        "changed_files": lines[1:],
        "file_count": len(lines) - 1,
    }


@mcp.tool()
async def git_log(limit: int = 10) -> dict[str, Any]:
    """Get recent commits from the repository."""

    try:
        limit = validate_limit(limit)

        result = await run_git([
            "log",
            f"-{limit}",
            "--format=%H%x1f%an%x1f%aI%x1f%s",
        ])

        if not result["success"]:
            return result

        commits = []

        for line in result["output"].splitlines():
            parts = line.split("\x1f", 3)

            if len(parts) != 4:
                continue

            commits.append({
                "hash": parts[0],
                "author": parts[1],
                "date": parts[2],
                "message": parts[3],
            })

        return {
            "success": True,
            "count": len(commits),
            "commits": commits,
        }

    except ValueError as exc:
        return {
            "success": False,
            "error": str(exc),
        }


@mcp.tool()
async def git_show(revision: str = "HEAD") -> dict[str, Any]:
    """Inspect a commit and its changed-file summary."""

    try:
        revision = validate_revision(revision)

        result = await run_git([
            "show",
            "--format=fuller",
            "--stat",
            "--no-ext-diff",
            "--no-renames",
            revision,
        ])

        if not result["success"]:
            return result

        return {
            "success": True,
            "revision": revision,
            "details": result["output"],
        }

    except ValueError as exc:
        return {
            "success": False,
            "error": str(exc),
        }


@mcp.tool()
async def git_diff(
    staged: bool = False,
    revision: str | None = None,
    path: str | None = None,
) -> dict[str, Any]:
    """Inspect staged, unstaged, or revision-based changes."""

    try:
        if not isinstance(staged, bool):
            raise ValueError("staged must be a boolean.")

        if staged and revision is not None:
            raise ValueError(
                "Cannot combine staged mode with revision comparison."
            )

        args = [
            "diff",
            "--no-ext-diff",
            "--no-textconv",
            "--no-renames",
        ]

        if staged:
            args.append("--cached")

        elif revision is not None:
            revision = validate_revision(revision)
            args.append(revision)

        if path is not None:
            path = validate_repo_path(path)
            args.extend(["--", path])

        result = await run_git(args)

        if not result["success"]:
            return result

        return {
            "success": True,
            "staged": staged,
            "revision": revision,
            "path": path,
            "diff": result["output"],
        }

    except ValueError as exc:
        return {
            "success": False,
            "error": str(exc),
        }


@mcp.tool()
async def git_branches() -> dict[str, Any]:
    """List local and remote Git branches."""

    result = await run_git([
        "branch",
        "--list",
        "--all",
        "--no-color",
        "--format=%(refname)%00%(HEAD)",
    ])

    if not result["success"]:
        return result

    branches = []

    for line in result["output"].splitlines():
        parts = line.split("\x00", 1)

        if len(parts) != 2:
            continue

        full_name, current_marker = parts

        if full_name.startswith("refs/heads/"):
            name = full_name.removeprefix("refs/heads/")
            branch_type = "local"

        elif full_name.startswith("refs/remotes/"):
            name = full_name.removeprefix("refs/remotes/")
            branch_type = "remote"

        else:
            continue

        branches.append({
            "name": name,
            "current": current_marker.strip() == "*",
            "type": branch_type,
        })

    return {
        "success": True,
        "count": len(branches),
        "branches": branches,
    }


@mcp.tool()
async def git_blame(
    path: str,
    start_line: int = 1,
    end_line: int | None = None,
) -> dict[str, Any]:
    """Show who last modified each line in a file."""

    try:
        validated_path = validate_repo_path(path)

        if (
            isinstance(start_line, bool)
            or not isinstance(start_line, int)
            or start_line < 1
        ):
            raise ValueError("start_line must be a positive integer")

        if end_line is not None:
            if (
                isinstance(end_line, bool)
                or not isinstance(end_line, int)
                or end_line < start_line
            ):
                raise ValueError(
                    "end_line must be an integer greater than or equal to start_line"
                )

        args = ["blame", "--line-porcelain"]

        args.extend([
            "-L",
            f"{start_line},{end_line if end_line is not None else 999999}",
        ])

        args.extend(["--", validated_path])

        result = await run_git(args)

        if not result["success"]:
            return result

        return {
            "success": True,
            "path": validated_path,
            "details": result["output"],
        }

    except ValueError as exc:
        return {
            "success": False,
            "error": str(exc),
        }


if __name__ == "__main__":
    try:
        validate_repository_root()
        logger.info("Git repository validated: %s", REPOSITORY_ROOT)
        mcp.run()

    except RuntimeError:
        logger.exception("Git repository validation failed")
        raise SystemExit(1)