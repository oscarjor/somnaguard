"""Idempotent Git pre-commit installer and coding-agent MCP/hook config generator."""

from __future__ import annotations

import json
import os
import shlex
import stat
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

SUPPORTED_TARGETS: tuple[str, ...] = (
    "git-pre-commit",
    "claude-code",
    "cursor",
    "codex",
    "gemini-cli",
)

_START_MARKER = "# >>> somnaguard pre-commit hook >>>"
_END_MARKER = "# <<< somnaguard pre-commit hook <<<"


def _build_check_diff_args(
    *,
    mode_flag: str,
    db_path: str | None = None,
    protected_globs: Sequence[str] = (),
) -> list[str]:
    args = ["hook", "check-diff", mode_flag]
    if db_path:
        args.extend(["--db", db_path])
    for glob in protected_globs:
        args.extend(["--protected", glob])
    return args


def _build_mcp_serve_args(
    *,
    db_path: str | None = None,
    protected_globs: Sequence[str] = (),
) -> list[str]:
    args = ["mcp", "serve"]
    if db_path:
        args.extend(["--db", db_path])
    for glob in protected_globs:
        args.extend(["--protected", glob])
    return args


def _resolve_git_hooks_dir(repo_path: Path) -> Path:
    proc = subprocess.run(
        ["git", "rev-parse", "--git-path", "hooks"],
        cwd=str(repo_path),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        raw = Path(proc.stdout.strip())
        return raw if raw.is_absolute() else (repo_path / raw).resolve()

    git_dir = repo_path / ".git"
    if git_dir.is_dir():
        return git_dir / "hooks"
    raise ValueError(f"Not a git repository (no .git found in '{repo_path}').")


def _render_pre_commit_block(
    *,
    db_path: str | None = None,
    protected_globs: Sequence[str] = (),
) -> str:
    cli_args = _build_check_diff_args(
        mode_flag="--staged",
        db_path=db_path,
        protected_globs=protected_globs,
    )
    quoted = " ".join(shlex.quote(arg) for arg in cli_args)
    return "\n".join(
        [
            _START_MARKER,
            "if command -v somnaguard >/dev/null 2>&1; then",
            f"  somnaguard {quoted}",
            "elif command -v python3 >/dev/null 2>&1; then",
            f"  python3 -m somnaguard.cli {quoted}",
            "else",
            '  echo "SomnaGuard pre-commit hook: neither somnaguard nor python3 found in PATH" >&2',
            "  exit 1",
            "fi",
            _END_MARKER,
        ]
    )


def install_git_pre_commit(
    repo_path: str | Path = ".",
    *,
    db_path: str | None = None,
    protected_globs: Sequence[str] = (),
) -> Path:
    """Install or idempotently update a Git `pre-commit` hook invoking SomnaGuard."""
    resolved_repo = Path(repo_path).resolve()
    hooks_dir = _resolve_git_hooks_dir(resolved_repo)
    hooks_dir.mkdir(parents=True, exist_ok=True)

    hook_file = hooks_dir / "pre-commit"
    block = _render_pre_commit_block(db_path=db_path, protected_globs=protected_globs)

    if hook_file.exists():
        existing = hook_file.read_text(encoding="utf-8")
        if _START_MARKER in existing and _END_MARKER in existing:
            start_idx = existing.index(_START_MARKER)
            end_idx = existing.index(_END_MARKER) + len(_END_MARKER)
            updated = existing[:start_idx] + block + existing[end_idx:]
        else:
            sep = "" if not existing or existing.endswith("\n") else "\n"
            updated = f"{existing}{sep}\n{block}\n"
        hook_file.write_text(updated, encoding="utf-8")
    else:
        script = f"#!/usr/bin/env sh\nset -e\n\n{block}\n"
        hook_file.write_text(script, encoding="utf-8")

    current_mode = os.stat(hook_file).st_mode
    os.chmod(hook_file, current_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return hook_file


def render_client_config(
    target: str,
    *,
    db_path: str | None = None,
    protected_globs: Sequence[str] = (),
) -> str:
    """Generate a ready-to-use MCP server + hook configuration snippet for an AI coding client."""
    mcp_args = _build_mcp_serve_args(db_path=db_path, protected_globs=protected_globs)
    hook_args = _build_check_diff_args(
        mode_flag="--claude-hook-stdin",
        db_path=db_path,
        protected_globs=protected_globs,
    )
    hook_cmd = "somnaguard " + " ".join(shlex.quote(arg) for arg in hook_args)

    if target == "claude-code":
        payload: dict[str, Any] = {
            "mcpServers": {
                "somnaguard": {
                    "command": "somnaguard",
                    "args": mcp_args,
                }
            },
            "hooks": {
                "PreToolUse": [
                    {
                        "matcher": "Edit|Write|MultiEdit|Bash",
                        "hooks": [
                            {
                                "type": "command",
                                "command": hook_cmd,
                            }
                        ],
                    }
                ]
            },
        }
        return json.dumps(payload, indent=2) + "\n"

    if target == "cursor":
        payload = {
            "mcpServers": {
                "somnaguard": {
                    "command": "somnaguard",
                    "args": mcp_args,
                }
            }
        }
        return json.dumps(payload, indent=2) + "\n"

    if target == "codex":
        formatted_args = ", ".join(json.dumps(arg) for arg in mcp_args)
        return f'[mcp_servers.somnaguard]\ncommand = "somnaguard"\nargs = [{formatted_args}]\n'

    if target == "gemini-cli":
        payload = {
            "mcpServers": {
                "somnaguard": {
                    "command": "somnaguard",
                    "args": mcp_args,
                }
            },
            "hooks": {
                "BeforeTool": [
                    {
                        "matcher": "write_file|replace|run_shell_command",
                        "hooks": [
                            {
                                "type": "command",
                                "command": hook_cmd,
                            }
                        ],
                    }
                ]
            },
        }
        return json.dumps(payload, indent=2) + "\n"

    raise ValueError(
        f"Unsupported config target {target!r}. Expected one of: claude-code, cursor, codex, gemini-cli."
    )


def write_client_config(
    target: str,
    output_path: str | Path,
    *,
    db_path: str | None = None,
    protected_globs: Sequence[str] = (),
) -> Path:
    """Write a generated client configuration snippet explicitly to `output_path`."""
    content = render_client_config(
        target,
        db_path=db_path,
        protected_globs=protected_globs,
    )
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(content, encoding="utf-8")
    return dest
