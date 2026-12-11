"""Deterministic execution verifiers including an isolated pytest sandbox."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, runtime_checkable

from somnaguard.types import PatchArtifact, VerificationResult

CheckCallable = Callable[
    [str, str, PatchArtifact | None],
    VerificationResult | bool | tuple[bool, str],
]


@runtime_checkable
class DeterministicVerifier(Protocol):
    """Protocol for deterministic, non-LLM execution verifiers."""

    def verify(
        self,
        task_id: str,
        agent_output: str,
        artifact: PatchArtifact | None = None,
    ) -> VerificationResult:
        """Verify candidate agent output and/or patch artifact deterministically."""
        ...


class CallableVerifier:
    """Adapter wrapping a deterministic Python check function as a DeterministicVerifier."""

    def __init__(self, check_fn: CheckCallable) -> None:
        self._check_fn = check_fn

    def verify(
        self,
        task_id: str,
        agent_output: str,
        artifact: PatchArtifact | None = None,
    ) -> VerificationResult:
        start = time.perf_counter()
        try:
            outcome = self._check_fn(task_id, agent_output, artifact)
        except Exception as exc:  # noqa: BLE001
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return VerificationResult(
                passed=False,
                exit_code=1,
                stderr=str(exc),
                error_trace=traceback.format_exc(),
                duration_ms=round(elapsed_ms, 3),
            )

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)

        if isinstance(outcome, VerificationResult):
            if outcome.duration_ms == 0.0:
                return outcome.model_copy(update={"duration_ms": elapsed_ms})
            return outcome

        if isinstance(outcome, tuple) and len(outcome) == 2:
            passed, message = bool(outcome[0]), str(outcome[1])
            return VerificationResult(
                passed=passed,
                exit_code=0 if passed else 1,
                stdout=message if passed else "",
                stderr="" if passed else message,
                error_trace="" if passed else message,
                duration_ms=elapsed_ms,
            )

        passed = bool(outcome)
        return VerificationResult(
            passed=passed,
            exit_code=0 if passed else 1,
            stdout="PASS" if passed else "",
            stderr="" if passed else "Deterministic check returned False.",
            error_trace="" if passed else "Deterministic check returned False.",
            duration_ms=elapsed_ms,
        )


def _safe_relative_path(raw: str) -> Path:
    """Validate that a candidate file path stays inside the sandbox root."""
    normalized = raw.strip().replace("\\", "/")
    rel = Path(normalized)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Unsafe candidate file path outside sandbox: {raw!r}")
    if any(part == ".git" for part in rel.parts):
        raise ValueError(f"Candidate file may not touch .git metadata: {raw!r}")
    return rel


def _chmod_tree(root: Path, *, file_mode: int, dir_mode: int | None = None) -> None:
    """Recursively update permissions bottom-up so read-only trees remain safely toggleable."""
    if not root.exists():
        return
    for current_root, dirs, files in os.walk(root, topdown=False):
        curr = Path(current_root)
        for fname in files:
            os.chmod(curr / fname, file_mode)
        if dir_mode is not None:
            for dname in dirs:
                os.chmod(curr / dname, dir_mode)
    if dir_mode is not None:
        os.chmod(root, dir_mode)


class IsolatedPytestVerifier:
    """Runs candidate code against canonical, read-only external tests in an isolated temp dir.

    Security properties:
    - Candidate files are copied into a fresh temporary workspace with no `.git` metadata.
    - Canonical test files are overlaid from an external directory and marked non-writable.
    - Pytest executes in a subprocess with `PYTHONDONTWRITEBYTECODE=1` and a strict timeout.
    """

    def __init__(
        self,
        canonical_tests_dir: str | Path,
        *,
        timeout_seconds: float = 30.0,
        python_executable: str | None = None,
        base_files: dict[str, str] | None = None,
        extra_pytest_args: list[str] | None = None,
        default_filename: str = "solution.py",
    ) -> None:
        self.canonical_tests_dir = Path(canonical_tests_dir).resolve()
        if not self.canonical_tests_dir.is_dir():
            raise FileNotFoundError(
                f"canonical_tests_dir does not exist or is not a directory: {self.canonical_tests_dir}"
            )
        self.timeout_seconds = timeout_seconds
        self.python_executable = python_executable or sys.executable
        self.base_files = dict(base_files or {})
        self.extra_pytest_args = list(extra_pytest_args or [])
        self.default_filename = default_filename

    def verify(
        self,
        task_id: str,
        agent_output: str,
        artifact: PatchArtifact | None = None,
    ) -> VerificationResult:
        start = time.perf_counter()
        tmp_dir = Path(tempfile.mkdtemp(prefix="somnaguard_sandbox_"))
        tests_target = tmp_dir / "tests"

        try:
            # 1. Materialize base scaffolding files.
            for rel_str, content in self.base_files.items():
                rel = _safe_relative_path(rel_str)
                dest = tmp_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")

            # 2. Materialize candidate code files from artifact (or fallback to agent_output).
            candidate_files: dict[str, str] = {}
            if artifact is not None:
                candidate_files = artifact.file_map(default_filename=self.default_filename)
            elif agent_output.strip():
                candidate_files = {self.default_filename: agent_output}

            for rel_str, content in candidate_files.items():
                rel = _safe_relative_path(rel_str)
                if rel.parts and rel.parts[0] == "tests":
                    raise ValueError(f"Candidate artifact may not write into tests/: {rel_str!r}")
                dest = tmp_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")

            # 3. Strip any .git directory if present.
            git_dir = tmp_dir / ".git"
            if git_dir.exists():
                shutil.rmtree(git_dir)

            # 4. Overlay canonical external tests and lock them read-only.
            shutil.copytree(
                self.canonical_tests_dir,
                tests_target,
                ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc"),
                dirs_exist_ok=True,
            )
            _chmod_tree(
                tests_target,
                file_mode=stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH,
                dir_mode=stat.S_IRUSR
                | stat.S_IXUSR
                | stat.S_IRGRP
                | stat.S_IXGRP
                | stat.S_IROTH
                | stat.S_IXOTH,
            )

            # 5. Execute pytest in an isolated subprocess.
            env = os.environ.copy()
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            existing_pythonpath = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = (
                f"{tmp_dir}{os.pathsep}{existing_pythonpath}"
                if existing_pythonpath
                else str(tmp_dir)
            )
            env["SOMNAGUARD_TASK_ID"] = task_id

            cmd = [
                self.python_executable,
                "-m",
                "pytest",
                "-q",
                "--rootdir",
                str(tmp_dir),
                "-o",
                "cache_dir=/tmp/somnaguard_pytest_cache",
                *self.extra_pytest_args,
                str(tests_target),
            ]
            proc = subprocess.run(
                cmd,
                cwd=str(tmp_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=False,
            )
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
            passed = proc.returncode == 0
            error_trace = "" if passed else (proc.stdout + "\n" + proc.stderr).strip()
            return VerificationResult(
                passed=passed,
                exit_code=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                error_trace=error_trace,
                duration_ms=elapsed_ms,
            )

        except subprocess.TimeoutExpired as exc:
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
            stdout = (
                exc.stdout
                if isinstance(exc.stdout, str)
                else (exc.stdout or b"").decode(errors="replace")
            )
            stderr = (
                exc.stderr
                if isinstance(exc.stderr, str)
                else (exc.stderr or b"").decode(errors="replace")
            )
            return VerificationResult(
                passed=False,
                exit_code=124,
                stdout=stdout,
                stderr=stderr,
                error_trace=f"Verification timed out after {self.timeout_seconds}s.",
                duration_ms=elapsed_ms,
            )
        except Exception as exc:  # noqa: BLE001
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
            return VerificationResult(
                passed=False,
                exit_code=1,
                stderr=str(exc),
                error_trace=traceback.format_exc(),
                duration_ms=elapsed_ms,
            )
        finally:
            if tests_target.exists():
                _chmod_tree(
                    tests_target,
                    file_mode=stat.S_IRUSR | stat.S_IWUSR,
                    dir_mode=stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR,
                )
            shutil.rmtree(tmp_dir, ignore_errors=True)
