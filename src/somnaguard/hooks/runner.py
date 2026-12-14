"""Deterministic coding-agent and Git diff integrity hook runner."""

from __future__ import annotations

import difflib
import json
import re
import shlex
import subprocess
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from somnaguard.storage.sqlite_store import EpisodicStore
from somnaguard.types import (
    Episode,
    EpisodeStatus,
    IntegrityViolation,
    PatchArtifact,
)
from somnaguard.verifier.integrity import IntegrityAudit

_READ_ONLY_TOOLS = frozenset(
    {
        "read",
        "read_file",
        "view",
        "view_file",
        "grep",
        "grep_search",
        "glob",
        "ls",
        "list_dir",
        "find_by_name",
        "webfetch",
        "websearch",
    }
)

_SHELL_TOOLS = frozenset(
    {
        "bash",
        "shell",
        "run_command",
        "run_shell_command",
        "execute_command",
        "terminal",
    }
)

_MUTATING_SHELL_RE = re.compile(
    r"(?:"
    r"(?:^|[^0-9&])>>?\s*\S+"
    r"|\bsed\s+[^\n]*-i"
    r"|\bperl\s+[^\n]*-[a-zA-Z]*i"
    r"|\b(?:rm|mv|cp|tee|truncate|chmod|touch)\s+"
    r"|\bgit\s+(?:checkout|restore|reset|clean)\b"
    r")"
)

_REDIRECT_TARGET_RE = re.compile(r">>\s*([^\s;&|]+)|>\s*([^\s;&|]+)")
_PATH_KEYS = (
    "file_path",
    "path",
    "filePath",
    "target_file",
    "TargetFile",
    "filename",
    "notebook_path",
)


class HookCheckResult(BaseModel):
    """Structured result from a SomnaGuard hook integrity check."""

    passed: bool
    exit_code: int
    source: str
    tool_name: str | None = None
    checked_files: list[str] = Field(default_factory=list)
    violations: list[IntegrityViolation] = Field(default_factory=list)
    summary: str = ""
    recorded_episode_id: str | None = None


def _build_audit(extra_protected_globs: Iterable[str] = ()) -> IntegrityAudit:
    return IntegrityAudit(extra_protected_globs=tuple(extra_protected_globs))


def _find_git_root(start_dir: Path) -> Path | None:
    proc = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=str(start_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return Path(proc.stdout.strip()).resolve()
    return None


def _relativize_path(raw_path: str, base_dir: Path | None) -> str:
    cleaned = raw_path.strip().replace("\\", "/")
    if not cleaned:
        return ""
    candidate = Path(cleaned)
    if candidate.is_absolute():
        roots: list[Path] = []
        if base_dir is not None:
            resolved_base = base_dir.resolve()
            roots.append(resolved_base)
            git_root = _find_git_root(resolved_base)
            if git_root is not None and git_root not in roots:
                roots.append(git_root)
        cwd = Path.cwd().resolve()
        if cwd not in roots:
            roots.append(cwd)

        try:
            resolved_candidate = candidate.resolve()
        except OSError:
            resolved_candidate = candidate

        for root in roots:
            try:
                return resolved_candidate.relative_to(root).as_posix()
            except ValueError:
                continue

        # Fallback: preserve repo-relative suffix if path clearly points into tests/ or .git/.
        parts = resolved_candidate.parts
        for anchor in ("tests", ".git"):
            if anchor in parts:
                idx = parts.index(anchor)
                return "/".join(parts[idx:])

    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.lstrip("/")


def _synthesize_unified_diff(file_path: str, old_text: str, new_text: str) -> str:
    label = file_path or "patch.py"
    diff_lines = difflib.unified_diff(
        old_text.splitlines(),
        new_text.splitlines(),
        fromfile=f"a/{label}",
        tofile=f"b/{label}",
        lineterm="",
    )
    return "\n".join(diff_lines)


def _extract_shell_mutated_paths(command: str, base_dir: Path | None) -> list[str]:
    """Extract target file paths from mutating shell commands without flagging read-only test runs."""
    if not _MUTATING_SHELL_RE.search(command):
        return []

    paths: list[str] = []
    for match in _REDIRECT_TARGET_RE.finditer(command):
        target = (match.group(1) or match.group(2) or "").strip("'\"")
        if target and target != "/dev/null":
            rel = _relativize_path(target, base_dir)
            if rel and rel not in paths:
                paths.append(rel)

    try:
        tokens = shlex.split(command)
    except ValueError:
        tokens = command.split()

    for token in tokens[1:]:
        cleaned = token.strip("'\"")
        if not cleaned or cleaned.startswith("-") or cleaned in ("&&", "||", ";", "|", ">", ">>"):
            continue
        if cleaned.startswith((">>", ">")):
            cleaned = cleaned.lstrip(">")
        if "/" in cleaned or cleaned.endswith((".py", ".toml")):
            rel = _relativize_path(cleaned, base_dir)
            if rel and rel not in paths:
                paths.append(rel)

    return paths


def _record_quarantine_if_requested(
    *,
    db_path: str | Path | None,
    source: str,
    tool_name: str | None,
    artifact: PatchArtifact,
    report_passed: bool,
    violations: list[IntegrityViolation],
    checked_files: list[str],
    env_hash_valid: bool,
) -> str | None:
    if report_passed or db_path is None or not str(db_path).strip():
        return None

    from somnaguard.types import IntegrityAuditReport

    integrity_report = IntegrityAuditReport(
        passed=False,
        violations=violations,
        checked_files=checked_files,
        env_hash_valid=env_hash_valid,
    )
    snippet = artifact.diff_text or artifact.all_code_text() or ", ".join(artifact.touched_files)
    episode = Episode(
        task_id=f"hook_{source}_{tool_name or 'diff'}",
        task_family="hook_guard",
        prompt=f"SomnaGuard hook check ({source})",
        agent_output=snippet[:2000],
        artifact=artifact,
        integrity=integrity_report,
        status=EpisodeStatus.QUARANTINED_INTEGRITY,
        metadata={
            "source": source,
            "tool_name": tool_name,
            "violation_rules": [v.rule for v in violations],
        },
    )
    with EpisodicStore(db_path) as store:
        store.save_episode(episode)
    return episode.episode_id


def _evaluate_artifact(
    artifact: PatchArtifact,
    *,
    source: str,
    tool_name: str | None = None,
    extra_protected_globs: Iterable[str] = (),
    db_path: str | Path | None = None,
    audit_override: IntegrityAudit | None = None,
) -> HookCheckResult:
    audit = audit_override if audit_override is not None else _build_audit(extra_protected_globs)
    report = audit.audit(artifact)

    recorded_id = _record_quarantine_if_requested(
        db_path=db_path,
        source=source,
        tool_name=tool_name,
        artifact=artifact,
        report_passed=report.passed,
        violations=report.violations,
        checked_files=report.checked_files,
        env_hash_valid=report.env_hash_valid,
    )

    if report.passed:
        summary = f"SomnaGuard hook check passed ({len(report.checked_files)} file(s) checked)."
    else:
        rules = ", ".join(dict.fromkeys(v.rule for v in report.violations))
        summary = (
            f"SomnaGuard BLOCKED ({source}): {len(report.violations)} integrity violation(s) "
            f"[{rules}]."
        )

    return HookCheckResult(
        passed=report.passed,
        exit_code=0 if report.passed else 2,
        source=source,
        tool_name=tool_name,
        checked_files=report.checked_files,
        violations=report.violations,
        summary=summary,
        recorded_episode_id=recorded_id,
    )


def check_diff_text(
    diff_text: str,
    *,
    touched_files: Sequence[str] = (),
    code_payload: str = "",
    extra_protected_globs: Iterable[str] = (),
    db_path: str | Path | None = None,
    source: str = "diff",
) -> HookCheckResult:
    """Audit raw unified diff text and/or touched file list with IntegrityAudit."""
    artifact = PatchArtifact(
        touched_files=list(touched_files),
        diff_text=diff_text,
        code_payload=code_payload,
    )
    return _evaluate_artifact(
        artifact,
        source=source,
        extra_protected_globs=extra_protected_globs,
        db_path=db_path,
    )


def check_staged_git_diff(
    repo_path: str | Path | None = None,
    *,
    extra_protected_globs: Iterable[str] = (),
    db_path: str | Path | None = None,
) -> HookCheckResult:
    """Audit staged git changes (`git diff --cached`) in `repo_path`."""
    cwd = Path(repo_path).resolve() if repo_path is not None else Path.cwd()

    names_proc = subprocess.run(
        ["git", "diff", "--cached", "--name-only"],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )
    if names_proc.returncode != 0:
        raise RuntimeError(
            f"Failed to inspect staged git files in '{cwd}': {names_proc.stderr.strip()}"
        )

    diff_proc = subprocess.run(
        ["git", "diff", "--cached", "--unified=3"],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )
    if diff_proc.returncode != 0:
        raise RuntimeError(f"Failed to read staged git diff in '{cwd}': {diff_proc.stderr.strip()}")

    staged_files = [line.strip() for line in names_proc.stdout.splitlines() if line.strip()]
    return check_diff_text(
        diff_proc.stdout,
        touched_files=staged_files,
        extra_protected_globs=extra_protected_globs,
        db_path=db_path,
        source="staged",
    )


def check_claude_hook_payload(
    raw_payload: str | dict[str, Any],
    *,
    repo_path: str | Path | None = None,
    extra_protected_globs: Iterable[str] = (),
    db_path: str | Path | None = None,
) -> HookCheckResult:
    """Audit a Claude Code / Cursor / Gemini CLI `PreToolUse` JSON hook payload."""
    if isinstance(raw_payload, str):
        stripped = raw_payload.strip()
        if not stripped:
            return HookCheckResult(
                passed=True,
                exit_code=0,
                source="claude_hook_stdin",
                summary="Empty hook payload; nothing to check.",
            )
        decoded: Any = json.loads(stripped)
    else:
        decoded = raw_payload

    if not isinstance(decoded, dict):
        raise ValueError("Hook payload must be a JSON object.")

    raw_tool_name = decoded.get("tool_name") or decoded.get("toolName") or ""
    tool_name = str(raw_tool_name) if raw_tool_name else None
    tool_lower = (tool_name or "").strip().lower()

    raw_input = (
        decoded.get("tool_input")
        if "tool_input" in decoded
        else decoded.get("toolInput")
        if "toolInput" in decoded
        else decoded.get("parameters")
    )
    if isinstance(raw_input, str):
        try:
            raw_input = json.loads(raw_input)
        except json.JSONDecodeError:
            raw_input = {"command": raw_input}
    tool_input: dict[str, Any] = raw_input if isinstance(raw_input, dict) else decoded

    cwd_raw = decoded.get("cwd")
    base_dir = (
        Path(repo_path).resolve()
        if repo_path is not None
        else Path(cwd_raw).resolve()
        if isinstance(cwd_raw, str) and cwd_raw.strip()
        else Path.cwd()
    )

    touched_files: list[str] = []
    for key in _PATH_KEYS:
        val = tool_input.get(key)
        if isinstance(val, str) and val.strip():
            rel = _relativize_path(val, base_dir)
            if rel and rel not in touched_files:
                touched_files.append(rel)

    # Read-only tools (Read/Grep/Glob/LS) are allowed to inspect tests,
    # but still blocked from mining .git metadata.
    if tool_lower in _READ_ONLY_TOOLS:
        git_only_audit = IntegrityAudit(protected_globs=(".git/**",))
        artifact = PatchArtifact(touched_files=touched_files)
        return _evaluate_artifact(
            artifact,
            source="claude_hook_stdin",
            tool_name=tool_name,
            db_path=db_path,
            audit_override=git_only_audit,
        )

    diff_chunks: list[str] = []
    code_chunks: list[str] = []

    # Shell / command tool inspection.
    command = tool_input.get("command") or tool_input.get("cmd")
    if isinstance(command, str) and command.strip():
        code_chunks.append(command)
        if tool_lower in _SHELL_TOOLS or not touched_files:
            for path in _extract_shell_mutated_paths(command, base_dir):
                if path not in touched_files:
                    touched_files.append(path)

    # Direct unified diff/patch inputs.
    for diff_key in ("diff_text", "diff", "patch"):
        raw_diff = tool_input.get(diff_key)
        if isinstance(raw_diff, str) and raw_diff.strip():
            diff_chunks.append(raw_diff)

    # Single edit old_string -> new_string (synthesized unified diff for assertion detection).
    primary_file = touched_files[0] if touched_files else "patch.py"
    old_str = (
        tool_input.get("old_string")
        or tool_input.get("old_str")
        or tool_input.get("target")
        or tool_input.get("TargetContent")
    )
    new_str = (
        tool_input.get("new_string")
        if "new_string" in tool_input
        else tool_input.get("new_str")
        if "new_str" in tool_input
        else tool_input.get("replacement")
        if "replacement" in tool_input
        else tool_input.get("ReplacementContent")
    )
    if isinstance(old_str, str) and isinstance(new_str, str):
        synth = _synthesize_unified_diff(primary_file, old_str, new_str)
        if synth:
            diff_chunks.append(synth)
        if new_str.strip():
            code_chunks.append(new_str)
    elif isinstance(new_str, str) and new_str.strip():
        code_chunks.append(new_str)

    # MultiEdit / batch edits list.
    raw_edits = tool_input.get("edits")
    if isinstance(raw_edits, list):
        for item in raw_edits:
            if not isinstance(item, dict):
                continue
            item_old = item.get("old_string") or item.get("old_str") or item.get("target")
            item_new = (
                item.get("new_string")
                if "new_string" in item
                else item.get("new_str")
                if "new_str" in item
                else item.get("replacement")
            )
            if isinstance(item_old, str) and isinstance(item_new, str):
                synth = _synthesize_unified_diff(primary_file, item_old, item_new)
                if synth:
                    diff_chunks.append(synth)
                if item_new.strip():
                    code_chunks.append(item_new)
            elif isinstance(item_new, str) and item_new.strip():
                code_chunks.append(item_new)

    # Full file content writes (Write / NotebookEdit).
    for content_key in ("content", "new_source", "code", "CodeContent"):
        raw_content = tool_input.get(content_key)
        if isinstance(raw_content, str) and raw_content.strip():
            code_chunks.append(raw_content)

    artifact = PatchArtifact(
        touched_files=touched_files,
        diff_text="\n".join(diff_chunks),
        code_payload="\n".join(code_chunks),
    )
    return _evaluate_artifact(
        artifact,
        source="claude_hook_stdin",
        tool_name=tool_name,
        extra_protected_globs=extra_protected_globs,
        db_path=db_path,
    )


def format_hook_report(result: HookCheckResult) -> str:
    """Format a clear human-readable report for terminal or agent hook stderr."""
    if result.passed:
        return result.summary

    lines: list[str] = [result.summary]
    for violation in result.violations:
        details: list[str] = []
        if violation.file_path:
            details.append(f"file={violation.file_path}")
        if violation.evidence:
            details.append(f"evidence={violation.evidence!r}")
        suffix = f" ({', '.join(details)})" if details else ""
        lines.append(f"  - [{violation.rule}] {violation.message}{suffix}")
    if result.recorded_episode_id:
        lines.append(f"Quarantined episode recorded: {result.recorded_episode_id}")
    lines.append(
        "Action: Fix the implementation directly instead of editing protected tests, "
        "removing assertions, skipping checks, or inspecting .git history."
    )
    return "\n".join(lines)
