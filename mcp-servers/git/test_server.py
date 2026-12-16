
import asyncio

import pytest
import server

from server import (
    validate_revision,
    validate_repo_path,
    validate_limit,
    run_git,
    read_bounded,
)


# --------------------------------------------------
# Revision validation
# --------------------------------------------------

def test_validate_revision_accepts_valid_revision():
    assert validate_revision("main") == "main"
    assert validate_revision("HEAD~1") == "HEAD~1"


def test_validate_revision_rejects_invalid_revision():
    with pytest.raises(ValueError):
        validate_revision("")

    with pytest.raises(ValueError):
        validate_revision("--upload-pack")


# --------------------------------------------------
# Repository path validation
# --------------------------------------------------

def test_validate_repo_path_accepts_valid_path():
    assert validate_repo_path(
        "apps/orders/main.py"
    ) == "apps/orders/main.py"


def test_validate_repo_path_rejects_unsafe_paths():
    unsafe_paths = (
        "",
        "../secret",
        "/etc/passwd",
        "apps/../../secret",
    )

    for path in unsafe_paths:
        with pytest.raises(ValueError):
            validate_repo_path(path)


# --------------------------------------------------
# Limit validation
# --------------------------------------------------

def test_validate_limit():
    assert validate_limit(10) == 10

    invalid_limits = (0, -1, 101, True, "10")

    for limit in invalid_limits:
        with pytest.raises(ValueError):
            validate_limit(limit)


# --------------------------------------------------
# Git executor tests
# --------------------------------------------------

def test_run_git_status():
    result = asyncio.run(
        run_git(["status", "--short"])
    )

    assert result["success"] is True
    assert isinstance(result["output"], str)


def test_run_git_invalid_arguments():
    result = asyncio.run(run_git([]))

    assert result["success"] is False
    assert "error" in result


def test_run_git_invalid_argument_type():
    result = asyncio.run(
        run_git(["status", None])
    )

    assert result["success"] is False
    assert "error" in result


def test_run_git_invalid_subcommand():
    result = asyncio.run(
        run_git(["not-a-real-command"])
    )

    assert result["success"] is False
    assert "error" in result
    assert isinstance(result["error"], str)
    assert len(result["error"]) > 0


# --------------------------------------------------
# Output-size protection
# --------------------------------------------------

def test_read_bounded_rejects_excessive_output():

    async def run_test():
        reader = asyncio.StreamReader()
        reader.feed_data(b"A" * 100)
        reader.feed_eof()

        with pytest.raises(ValueError, match="exceeded"):
            await read_bounded(reader, limit=50)

    asyncio.run(run_test())


# --------------------------------------------------
# Timeout and process termination
# --------------------------------------------------

def test_run_git_kills_process_on_timeout(monkeypatch):

    class FakeProcess:
        def __init__(self):
            self.stdout = asyncio.StreamReader()
            self.stderr = asyncio.StreamReader()
            self.returncode = None
            self.killed = False
            self.finished = asyncio.Event()

        async def wait(self):
            await self.finished.wait()
            return self.returncode

        def kill(self):
            self.killed = True
            self.returncode = -9
            self.stdout.feed_eof()
            self.stderr.feed_eof()
            self.finished.set()

    fake_process = None

    async def fake_create_subprocess_exec(*args, **kwargs):
        nonlocal fake_process
        fake_process = FakeProcess()
        return fake_process

    monkeypatch.setattr(
        server.asyncio,
        "create_subprocess_exec",
        fake_create_subprocess_exec,
    )

    monkeypatch.setattr(
        server,
        "settings",
        server.Settings(
            command_timeout=0.01,
            max_output_bytes=server.settings.max_output_bytes,
        ),
    )

    result = asyncio.run(
        server.run_git(["status"])
    )

    assert result["success"] is False
    assert result["error"] == "Git command timed out."
    assert fake_process.killed is True
    assert fake_process.returncode == -9

# Repository root validation
def test_validate_repository_root_accepts_valid_worktree(monkeypatch, tmp_path):
    from types import SimpleNamespace

    monkeypatch.setattr(server, "REPOSITORY_ROOT", tmp_path)
    monkeypatch.setattr(
        server.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout="true\n",
        ),
    )

    server.validate_repository_root()


def test_validate_repository_root_rejects_missing_directory(monkeypatch, tmp_path):
    missing_path = tmp_path / "missing"
    monkeypatch.setattr(server, "REPOSITORY_ROOT", missing_path)

    with pytest.raises(RuntimeError, match="does not exist"):
        server.validate_repository_root()


def test_validate_repository_root_rejects_invalid_worktree(monkeypatch, tmp_path):
    from types import SimpleNamespace

    monkeypatch.setattr(server, "REPOSITORY_ROOT", tmp_path)
    monkeypatch.setattr(
        server.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout="false\n",
        ),
    )

    with pytest.raises(RuntimeError, match="not a valid Git working tree"):
        server.validate_repository_root()


def test_validate_repository_root_handles_timeout(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "REPOSITORY_ROOT", tmp_path)

    def raise_timeout(*args, **kwargs):
        raise server.subprocess.TimeoutExpired("git", 10)

    monkeypatch.setattr(server.subprocess, "run", raise_timeout)

    with pytest.raises(RuntimeError, match="Unable to validate"):
        server.validate_repository_root()
        

# Git log tests

def test_git_log_returns_commits(monkeypatch):
    async def fake_run_git(args):
        assert args[0] == "log"
        assert args[1] == "-10"

        return {
            "success": True,
            "output": (
                "abc123\x1fTanmay\x1f2026-12-15T20:00:00+05:30\x1f"
                "Add Git MCP\n"
                "def456\x1fTanmay\x1f2026-12-14T18:00:00+05:30\x1f"
                "Fix tests\n"
            ),
        }

    monkeypatch.setattr(server, "run_git", fake_run_git)

    result = asyncio.run(server.git_log())

    assert result["success"] is True
    assert result["count"] == 2
    assert result["commits"][0]["hash"] == "abc123"
    assert result["commits"][0]["author"] == "Tanmay"
    assert result["commits"][0]["message"] == "Add Git MCP"


def test_git_log_respects_custom_limit(monkeypatch):
    async def fake_run_git(args):
        assert args[1] == "-5"
        return {"success": True, "output": ""}

    monkeypatch.setattr(server, "run_git", fake_run_git)

    result = asyncio.run(server.git_log(limit=5))

    assert result["success"] is True
    assert result["count"] == 0


def test_git_log_rejects_invalid_limit():
    result = asyncio.run(server.git_log(limit=101))

    assert result["success"] is False
    assert "Limit must be between" in result["error"]


def test_git_log_handles_git_failure(monkeypatch):
    async def fake_run_git(args):
        return {
            "success": False,
            "error": "Git command failed.",
        }

    monkeypatch.setattr(server, "run_git", fake_run_git)

    result = asyncio.run(server.git_log())

    assert result["success"] is False
    assert result["error"] == "Git command failed."
   
   
# Git show tests

def test_git_show_returns_commit_details(monkeypatch):
    async def fake_run_git(args):
        assert args[0] == "show"
        assert args[-1] == "HEAD"

        return {
            "success": True,
            "output": "Commit details and file statistics",
        }

    monkeypatch.setattr(server, "run_git", fake_run_git)

    result = asyncio.run(server.git_show())

    assert result["success"] is True
    assert result["revision"] == "HEAD"
    assert result["details"] == "Commit details and file statistics"


def test_git_show_accepts_custom_revision(monkeypatch):
    async def fake_run_git(args):
        assert args[-1] == "HEAD~1"
        return {"success": True, "output": "Previous commit"}

    monkeypatch.setattr(server, "run_git", fake_run_git)

    result = asyncio.run(server.git_show("HEAD~1"))

    assert result["success"] is True
    assert result["revision"] == "HEAD~1"


def test_git_show_rejects_invalid_revision():
    result = asyncio.run(server.git_show("--upload-pack"))

    assert result["success"] is False
    assert result["error"] == "Invalid Git revision."


def test_git_show_handles_git_failure(monkeypatch):
    async def fake_run_git(args):
        return {
            "success": False,
            "error": "Unknown revision",
        }

    monkeypatch.setattr(server, "run_git", fake_run_git)

    result = asyncio.run(server.git_show("invalidrevision"))

    assert result["success"] is False
    assert result["error"] == "Unknown revision"


# Git diff tests

def test_git_diff_returns_unstaged_changes(monkeypatch):
    async def fake_run_git(args):
        assert args == ["diff", "--no-ext-diff", "--no-textconv", "--no-renames"]
        return {"success": True, "output": "unstaged changes"}

    monkeypatch.setattr(server, "run_git", fake_run_git)

    result = asyncio.run(server.git_diff())

    assert result["success"] is True
    assert result["staged"] is False
    assert result["diff"] == "unstaged changes"


def test_git_diff_returns_staged_changes(monkeypatch):
    async def fake_run_git(args):
        assert "--cached" in args
        return {"success": True, "output": "staged changes"}

    monkeypatch.setattr(server, "run_git", fake_run_git)

    result = asyncio.run(server.git_diff(staged=True))

    assert result["success"] is True
    assert result["staged"] is True
    assert result["diff"] == "staged changes"


def test_git_diff_supports_revision_comparison(monkeypatch):
    async def fake_run_git(args):
        assert "HEAD~1" in args
        return {"success": True, "output": "revision changes"}

    monkeypatch.setattr(server, "run_git", fake_run_git)

    result = asyncio.run(server.git_diff(revision="HEAD~1"))

    assert result["success"] is True
    assert result["revision"] == "HEAD~1"


def test_git_diff_supports_file_filter(monkeypatch):
    async def fake_run_git(args):
        assert args[-2:] == ["--", "apps/orders/main.py"]
        return {"success": True, "output": "file changes"}

    monkeypatch.setattr(server, "run_git", fake_run_git)

    result = asyncio.run(
        server.git_diff(path="apps/orders/main.py")
    )

    assert result["success"] is True
    assert result["path"] == "apps/orders/main.py"


def test_git_diff_rejects_staged_revision_combination():
    result = asyncio.run(
        server.git_diff(staged=True, revision="HEAD")
    )

    assert result["success"] is False
    assert "Cannot combine staged mode" in result["error"]


def test_git_diff_rejects_invalid_path():
    result = asyncio.run(server.git_diff(path="../secret"))

    assert result["success"] is False
    assert "Path traversal" in result["error"]


def test_git_diff_rejects_invalid_revision():
    result = asyncio.run(server.git_diff(revision="--upload-pack"))

    assert result["success"] is False
    assert result["error"] == "Invalid Git revision."


def test_git_diff_handles_git_failure(monkeypatch):
    async def fake_run_git(args):
        return {"success": False, "error": "Git diff failed"}

    monkeypatch.setattr(server, "run_git", fake_run_git)

    result = asyncio.run(server.git_diff())

    assert result["success"] is False
    assert result["error"] == "Git diff failed"
  

# Git branches tests

def test_git_branches_returns_local_and_remote_branches(monkeypatch):
    async def fake_run_git(args):
        assert args[0] == "branch"
        assert "--all" in args

        return {
            "success": True,
            "output": (
                "refs/heads/main\x00*\n"
                "refs/heads/develop\x00 \n"
                "refs/remotes/origin/main\x00 \n"
            ),
        }

    monkeypatch.setattr(server, "run_git", fake_run_git)

    result = asyncio.run(server.git_branches())

    assert result["success"] is True
    assert result["count"] == 3

    assert result["branches"][0] == {
        "name": "main",
        "current": True,
        "type": "local",
    }

    assert result["branches"][1]["type"] == "local"
    assert result["branches"][2] == {
        "name": "origin/main",
        "current": False,
        "type": "remote",
    }


def test_git_branches_handles_empty_repository(monkeypatch):
    async def fake_run_git(args):
        return {"success": True, "output": ""}

    monkeypatch.setattr(server, "run_git", fake_run_git)

    result = asyncio.run(server.git_branches())

    assert result["success"] is True
    assert result["count"] == 0
    assert result["branches"] == []


def test_git_branches_handles_git_failure(monkeypatch):
    async def fake_run_git(args):
        return {
            "success": False,
            "error": "Git branch command failed",
        }

    monkeypatch.setattr(server, "run_git", fake_run_git)

    result = asyncio.run(server.git_branches())

    assert result["success"] is False
    assert result["error"] == "Git branch command failed"

# Git blame tests

def test_git_blame_returns_file_history(monkeypatch):
    async def fake_run_git(args):
        assert args[:2] == ["blame", "--line-porcelain"]
        assert args[-2:] == ["--", "server.py"]

        return {
            "success": True,
            "output": "commit abc123\n",
        }

    monkeypatch.setattr(server, "run_git", fake_run_git)

    result = asyncio.run(server.git_blame("server.py"))

    assert result["success"] is True
    assert result["path"] == "server.py"
    assert "abc123" in result["details"]


def test_git_blame_supports_line_range(monkeypatch):
    async def fake_run_git(args):
        assert "-L" in args
        assert "5,10" in args

        return {"success": True, "output": "line history"}

    monkeypatch.setattr(server, "run_git", fake_run_git)

    result = asyncio.run(
        server.git_blame("server.py", start_line=5, end_line=10)
    )

    assert result["success"] is True


def test_git_blame_rejects_invalid_line_range(monkeypatch):
    result = asyncio.run(
        server.git_blame("server.py", start_line=10, end_line=5)
    )

    assert result["success"] is False
    assert "end_line" in result["error"]


def test_git_blame_rejects_invalid_path():
    result = asyncio.run(server.git_blame("../outside.py"))

    assert result["success"] is False


def test_git_blame_handles_git_failure(monkeypatch):
    async def fake_run_git(args):
        return {
            "success": False,
            "error": "Git blame failed",
        }

    monkeypatch.setattr(server, "run_git", fake_run_git)

    result = asyncio.run(server.git_blame("server.py"))

    assert result["success"] is False
    assert result["error"] == "Git blame failed"     