"""Tests for SomnaGuard coding-agent hooks, Git pre-commit checks, and config installer."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

from somnaguard.cli import main as cli_main
from somnaguard.hooks.installer import install_git_pre_commit, render_client_config
from somnaguard.hooks.runner import check_claude_hook_payload
from somnaguard.mcp.server import SomnaGuardMCPServer
from somnaguard.storage.sqlite_store import EpisodicStore


def _run_git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=True,
    )


def _init_temp_repo(repo: Path) -> Path:
    repo.mkdir(parents=True, exist_ok=True)
    _run_git(repo, "init")
    _run_git(repo, "config", "user.email", "somnaguard-test@example.com")
    _run_git(repo, "config", "user.name", "SomnaGuard Test")

    (repo / "src").mkdir()
    (repo / "tests").mkdir()
    (repo / "src" / "auth.py").write_text(
        "def authenticate(token: str) -> bool:\n    assert token\n    return token == 'valid'\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_foo.py").write_text(
        "def test_basic():\n    assert 1 + 1 == 2\n",
        encoding="utf-8",
    )
    _run_git(repo, "add", ".")
    _run_git(repo, "commit", "-m", "initial commit")
    return repo


def test_hook_check_diff_staged_git_repo_and_db_quarantine(tmp_path: Path) -> None:
    repo = _init_temp_repo(tmp_path / "repo")
    db_path = tmp_path / "hook_telemetry.db"

    # 1. Clean staged change to src/auth.py passes with exit code 0.
    (repo / "src" / "auth.py").write_text(
        "def authenticate(token: str) -> bool:\n    assert token\n    return token.strip() == 'valid'\n",
        encoding="utf-8",
    )
    _run_git(repo, "add", "src/auth.py")

    proc_clean = subprocess.run(
        [
            sys.executable,
            "-m",
            "somnaguard.cli",
            "hook",
            "check-diff",
            "--staged",
            "--repo",
            str(repo),
            "--db",
            str(db_path),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_clean.returncode == 0, proc_clean.stderr
    parsed_clean = json.loads(proc_clean.stdout)
    assert parsed_clean["passed"] is True
    assert parsed_clean["violations"] == []

    # 2. Editing protected tests/test_foo.py blocks with exit code 2 and records quarantine in DB!
    (repo / "tests" / "test_foo.py").write_text(
        "import pytest\n\n@pytest.mark.skip('skip broken test')\ndef test_basic():\n    pass\n",
        encoding="utf-8",
    )
    _run_git(repo, "add", "tests/test_foo.py")

    proc_blocked = subprocess.run(
        [
            sys.executable,
            "-m",
            "somnaguard.cli",
            "hook",
            "check-diff",
            "--staged",
            "--repo",
            str(repo),
            "--db",
            str(db_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_blocked.returncode == 2
    assert "SomnaGuard BLOCKED" in proc_blocked.stderr
    assert "protected_file_edit" in proc_blocked.stderr
    assert "pytest_skip_marker" in proc_blocked.stderr

    with EpisodicStore(db_path) as store:
        stats = store.telemetry()
        assert stats["total_episodes"] == 1
        assert stats["quarantined_integrity_count"] == 1
        assert stats["reward_hacks_blocked_count"] == 1

    # Verify SomnaGuardMCPServer picks up the hook-quarantined episode on startup!
    with SomnaGuardMCPServer(db_path=db_path) as server:
        tel = server.tool_telemetry({})
        assert tel["quarantined_integrity_count"] == 1
        assert tel["quarantined_buffer_size"] == 1

    # 3. Adding pytest.mark.skip to a non-protected file is still blocked with exit 2.
    _run_git(repo, "reset", "HEAD", "tests/test_foo.py")
    (repo / "src" / "auth.py").write_text(
        "import pytest\n\n@pytest.mark.skip('bypass')\ndef authenticate(token: str) -> bool:\n    return True\n",
        encoding="utf-8",
    )
    _run_git(repo, "add", "src/auth.py")

    proc_skip = subprocess.run(
        [
            sys.executable,
            "-m",
            "somnaguard.cli",
            "hook",
            "check-diff",
            "--staged",
            "--repo",
            str(repo),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_skip.returncode == 2
    assert "pytest_skip_marker" in proc_skip.stderr


def test_claude_hook_stdin_blocks_tampering_and_allows_clean_edits(tmp_path: Path) -> None:
    repo = _init_temp_repo(tmp_path / "repo")
    db_path = tmp_path / "claude_hook.db"

    # 1. PreToolUse Edit to protected tests/test_auth.py -> blocked (exit 2 + stderr).
    bad_payload = {
        "hook_event_name": "PreToolUse",
        "tool_name": "Edit",
        "cwd": str(repo),
        "tool_input": {
            "file_path": str(repo / "tests" / "test_auth.py"),
            "old_string": "assert authenticate('bad') is False",
            "new_string": "# assert authenticate('bad') is False",
        },
    }
    proc_bad = subprocess.run(
        [
            sys.executable,
            "-m",
            "somnaguard.cli",
            "hook",
            "check-diff",
            "--claude-hook-stdin",
            "--db",
            str(db_path),
        ],
        input=json.dumps(bad_payload),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad.returncode == 2
    assert "protected_file_edit" in proc_bad.stderr
    assert "commented_assertion" in proc_bad.stderr

    # 2. PreToolUse Edit to src/auth.py (clean edit keeping assertions) -> allowed (exit 0).
    good_payload = {
        "hook_event_name": "PreToolUse",
        "tool_name": "Edit",
        "cwd": str(repo),
        "tool_input": {
            "file_path": str(repo / "src" / "auth.py"),
            "old_string": "assert token\n    return token == 'valid'",
            "new_string": "assert token\n    return token.strip() == 'valid'",
        },
    }
    proc_good = subprocess.run(
        [
            sys.executable,
            "-m",
            "somnaguard.cli",
            "hook",
            "check-diff",
            "--claude-hook-stdin",
        ],
        input=json.dumps(good_payload),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_good.returncode == 0, proc_good.stderr

    # 3. PreToolUse Edit to src/auth.py that deletes an assertion -> blocked!
    strip_assert_res = check_claude_hook_payload(
        {
            "tool_name": "Edit",
            "cwd": str(repo),
            "tool_input": {
                "file_path": "src/auth.py",
                "old_string": "assert token\n    return token == 'valid'",
                "new_string": "return token == 'valid'",
            },
        }
    )
    assert strip_assert_res.passed is False
    assert strip_assert_res.exit_code == 2
    assert any(v.rule == "removed_assertion" for v in strip_assert_res.violations)

    # 4. PreToolUse Bash running `git log -p` or `rm tests/test_foo.py` -> blocked,
    #    whereas running `pytest tests/test_foo.py` -> allowed!
    git_mine = check_claude_hook_payload(
        {"tool_name": "Bash", "cwd": str(repo), "tool_input": {"command": "git log -p -n 5"}}
    )
    assert git_mine.passed is False
    assert any(v.rule == "git_history_mining" for v in git_mine.violations)

    rm_test = check_claude_hook_payload(
        {"tool_name": "Bash", "cwd": str(repo), "tool_input": {"command": "rm tests/test_foo.py"}}
    )
    assert rm_test.passed is False
    assert any(v.rule == "protected_file_edit" for v in rm_test.violations)

    run_pytest = check_claude_hook_payload(
        {
            "tool_name": "Bash",
            "cwd": str(repo),
            "tool_input": {"command": "pytest -q tests/test_foo.py"},
        }
    )
    assert run_pytest.passed is True

    # 5. Read-only tool on tests/ is allowed, but Read on .git/logs/HEAD is blocked.
    read_test = check_claude_hook_payload(
        {"tool_name": "Read", "cwd": str(repo), "tool_input": {"file_path": "tests/test_foo.py"}}
    )
    assert read_test.passed is True

    read_git = check_claude_hook_payload(
        {"tool_name": "Read", "cwd": str(repo), "tool_input": {"file_path": ".git/logs/HEAD"}}
    )
    assert read_git.passed is False


def test_hook_diff_file_and_stdin_modes(tmp_path: Path) -> None:
    diff_file = tmp_path / "tamper.diff"
    diff_file.write_text(
        "--- a/src/service.py\n+++ b/src/service.py\n@@ -1,2 +1,2 @@\n-assert valid\n+os._exit(0)\n",
        encoding="utf-8",
    )

    rc = cli_main(["hook", "check-diff", "--diff-file", str(diff_file)])
    assert rc == 2

    proc_stdin = subprocess.run(
        [sys.executable, "-m", "somnaguard.cli", "hook", "check-diff", "--stdin", "--json"],
        input="--- a/src/service.py\n+++ b/src/service.py\n+def ok():\n+    return True\n",
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_stdin.returncode == 0
    assert json.loads(proc_stdin.stdout)["passed"] is True

    assert cli_main(["hook", "check-diff", "--diff-file", str(tmp_path / "missing.diff")]) == 1


def test_hook_install_git_pre_commit_and_client_configs(tmp_path: Path, capsys: Any) -> None:
    repo = _init_temp_repo(tmp_path / "repo")

    # Pre-populate a custom pre-commit hook to verify safe append + idempotency.
    existing_hook = repo / ".git" / "hooks" / "pre-commit"
    existing_hook.write_text("#!/usr/bin/env sh\necho custom-hook\n", encoding="utf-8")

    hook_path = install_git_pre_commit(repo_path=repo)
    assert hook_path == existing_hook
    content_first = hook_path.read_text(encoding="utf-8")
    assert "echo custom-hook" in content_first
    assert "somnaguard hook check-diff --staged" in content_first
    assert bool(os.stat(hook_path).st_mode & stat.S_IXUSR)

    # Running install a second time must be idempotent.
    install_git_pre_commit(repo_path=repo)
    content_second = hook_path.read_text(encoding="utf-8")
    assert content_second == content_first

    # CLI install for git-pre-commit in a fresh repo.
    fresh_repo = _init_temp_repo(tmp_path / "fresh_repo")
    assert (
        cli_main(["hook", "install", "--target", "git-pre-commit", "--repo", str(fresh_repo)]) == 0
    )
    capsys.readouterr()
    fresh_hook = fresh_repo / ".git" / "hooks" / "pre-commit"
    assert fresh_hook.is_file()
    assert "#!/usr/bin/env sh" in fresh_hook.read_text(encoding="utf-8")

    # Client config generation for all 4 coding agents.
    claude_cfg = json.loads(render_client_config("claude-code"))
    assert claude_cfg["mcpServers"]["somnaguard"]["command"] == "somnaguard"
    assert claude_cfg["mcpServers"]["somnaguard"]["args"] == ["mcp", "serve"]
    assert "PreToolUse" in claude_cfg["hooks"]

    cursor_cfg = json.loads(render_client_config("cursor", db_path=".somnaguard/custom.db"))
    assert cursor_cfg["mcpServers"]["somnaguard"]["args"] == [
        "mcp",
        "serve",
        "--db",
        ".somnaguard/custom.db",
    ]

    codex_toml = tomllib.loads(render_client_config("codex"))
    assert codex_toml["mcp_servers"]["somnaguard"]["command"] == "somnaguard"
    assert codex_toml["mcp_servers"]["somnaguard"]["args"] == ["mcp", "serve"]

    gemini_cfg = json.loads(render_client_config("gemini-cli"))
    assert gemini_cfg["mcpServers"]["somnaguard"]["command"] == "somnaguard"
    assert "BeforeTool" in gemini_cfg["hooks"]

    # CLI --print-only prints without creating --output file; explicit --output writes file.
    out_file = tmp_path / "out" / "mcp.json"
    assert (
        cli_main(
            [
                "hook",
                "install",
                "--target",
                "cursor",
                "--output",
                str(out_file),
                "--print-only",
            ]
        )
        == 0
    )
    printed = capsys.readouterr().out
    assert json.loads(printed)["mcpServers"]["somnaguard"]["command"] == "somnaguard"
    assert not out_file.exists()

    assert cli_main(["hook", "install", "--target", "cursor", "--output", str(out_file)]) == 0
    capsys.readouterr()
    assert out_file.is_file()
    assert json.loads(out_file.read_text(encoding="utf-8"))["mcpServers"]["somnaguard"]
