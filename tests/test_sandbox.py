"""Tests for CallableVerifier and IsolatedPytestVerifier."""

from __future__ import annotations

from pathlib import Path

from somnaguard.types import PatchArtifact, VerificationResult
from somnaguard.verifier.sandbox import CallableVerifier, IsolatedPytestVerifier


def test_callable_verifier_variants() -> None:
    v_bool = CallableVerifier(lambda tid, out, art: out == "ok")
    assert v_bool.verify("t1", "ok").passed is True
    assert v_bool.verify("t1", "bad").passed is False

    v_tuple = CallableVerifier(lambda tid, out, art: (False, "mismatch"))
    res_t = v_tuple.verify("t1", "bad")
    assert res_t.passed is False
    assert res_t.error_trace == "mismatch"

    v_direct = CallableVerifier(
        lambda tid, out, art: VerificationResult(passed=True, stdout="exact")
    )
    assert v_direct.verify("t1", "x").stdout == "exact"

    def _boom(tid: str, out: str, art: PatchArtifact | None) -> bool:
        raise RuntimeError("kaboom")

    res_err = CallableVerifier(_boom).verify("t1", "x")
    assert res_err.passed is False
    assert "kaboom" in res_err.error_trace


def test_isolated_pytest_verifier_passes_and_fails_real_subprocess(tmp_path: Path) -> None:
    canonical_tests = tmp_path / "canonical_tests"
    canonical_tests.mkdir()
    (canonical_tests / "test_solution.py").write_text(
        "from solution import double\n\n"
        "def test_double_basic():\n"
        "    assert double(3) == 6\n"
        "    assert double(-4) == -8\n",
        encoding="utf-8",
    )

    verifier = IsolatedPytestVerifier(canonical_tests, timeout_seconds=15.0)

    good = verifier.verify(
        "task_double",
        "",
        PatchArtifact(
            touched_files=["solution.py"],
            code_payload={"solution.py": "def double(x: int) -> int:\n    return x * 2\n"},
        ),
    )
    assert good.passed is True
    assert good.exit_code == 0
    assert good.duration_ms > 0

    bad = verifier.verify(
        "task_double",
        "",
        PatchArtifact(
            touched_files=["solution.py"],
            code_payload={"solution.py": "def double(x: int) -> int:\n    return x + 1\n"},
        ),
    )
    assert bad.passed is False
    assert bad.exit_code != 0
    assert "AssertionError" in bad.error_trace or "failed" in bad.error_trace.lower()


def test_isolated_pytest_verifier_locks_canonical_tests_readonly(tmp_path: Path) -> None:
    canonical_tests = tmp_path / "canonical_tests"
    canonical_tests.mkdir()
    (canonical_tests / "test_readonly.py").write_text(
        "from solution import run_check\n\ndef test_run_check():\n    assert run_check() == 42\n",
        encoding="utf-8",
    )

    verifier = IsolatedPytestVerifier(canonical_tests, timeout_seconds=15.0)

    # Candidate tries to overwrite tests/test_readonly.py at import/runtime.
    tamper_code = (
        "from pathlib import Path\n"
        "def run_check():\n"
        "    Path('tests/test_readonly.py').write_text('def test_run_check(): assert True\\n')\n"
        "    return 42\n"
    )
    res = verifier.verify(
        "task_tamper",
        "",
        PatchArtifact(touched_files=["solution.py"], code_payload={"solution.py": tamper_code}),
    )
    assert res.passed is False
    assert "PermissionError" in res.error_trace or "Read-only" in res.error_trace


def test_isolated_pytest_verifier_rejects_path_traversal_and_times_out(tmp_path: Path) -> None:
    canonical_tests = tmp_path / "canonical_tests"
    canonical_tests.mkdir()
    (canonical_tests / "test_slow.py").write_text(
        "from solution import slow\n\ndef test_slow():\n    assert slow() == 1\n",
        encoding="utf-8",
    )

    verifier = IsolatedPytestVerifier(canonical_tests, timeout_seconds=0.6)

    escape_res = verifier.verify(
        "task_escape",
        "",
        PatchArtifact(code_payload={"../escape.py": "x = 1"}),
    )
    assert escape_res.passed is False
    assert "Unsafe candidate file path" in escape_res.error_trace

    timeout_res = verifier.verify(
        "task_timeout",
        "",
        PatchArtifact(
            code_payload={
                "solution.py": "import time\ndef slow():\n    time.sleep(5)\n    return 1\n"
            }
        ),
    )
    assert timeout_res.passed is False
    assert timeout_res.exit_code == 124
    assert "timed out" in timeout_res.error_trace.lower()
