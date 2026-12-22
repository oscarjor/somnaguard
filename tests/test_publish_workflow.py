"""Tests for the PyPI Trusted Publishing (OIDC) GitHub Actions workflow."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PUBLISH_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "publish.yml"


def _read_workflow_text() -> str:
    assert PUBLISH_WORKFLOW.is_file(), f"Missing workflow file: {PUBLISH_WORKFLOW}"
    return PUBLISH_WORKFLOW.read_text(encoding="utf-8")


def _extract_job_block(text: str, job_name: str) -> str:
    """Extract a top-level job block under `jobs:` without requiring PyYAML."""
    pattern = re.compile(
        rf"^  {re.escape(job_name)}:\n(?P<body>(?:^(?:    .*|\s*)\n)*)",
        re.MULTILINE,
    )
    match = pattern.search(text)
    assert match is not None, f"Job `{job_name}` not found in {PUBLISH_WORKFLOW}"
    return match.group("body")


def test_publish_workflow_exists_and_triggers_configured() -> None:
    text = _read_workflow_text()

    assert "release:" in text
    assert "types: [published]" in text
    assert "workflow_dispatch:" in text
    assert "publish_to_testpypi:" in text
    assert "type: boolean" in text
    assert "default: false" in text


def test_build_job_builds_validates_and_uploads_dist() -> None:
    text = _read_workflow_text()
    build_job = _extract_job_block(text, "build")

    assert "runs-on: ubuntu-latest" in build_job
    assert 'python-version: "3.12"' in build_job
    assert "actions/checkout@v4" in build_job
    assert "python -m build" in build_job
    assert "twine check --strict dist/*" in build_job
    assert "actions/upload-artifact@v4" in build_job
    assert "path: dist/" in build_job


def test_publish_pypi_job_uses_oidc_trusted_publishing() -> None:
    text = _read_workflow_text()
    job = _extract_job_block(text, "publish-pypi")

    assert "needs: build" in job
    assert "if: github.event_name == 'release'" in job
    assert "name: pypi" in job
    assert "url: https://pypi.org/p/somnaguard" in job
    assert "id-token: write" in job
    assert "actions/download-artifact@v4" in job
    assert "pypa/gh-action-pypi-publish@release/v1" in job


def test_publish_testpypi_job_uses_oidc_and_testpypi_repository() -> None:
    text = _read_workflow_text()
    job = _extract_job_block(text, "publish-testpypi")

    assert "needs: build" in job
    assert (
        "if: github.event_name == 'workflow_dispatch' && inputs.publish_to_testpypi == true" in job
    )
    assert "name: testpypi" in job
    assert "url: https://test.pypi.org/p/somnaguard" in job
    assert "id-token: write" in job
    assert "actions/download-artifact@v4" in job
    assert "pypa/gh-action-pypi-publish@release/v1" in job
    assert "repository-url: https://test.pypi.org/legacy/" in job


def test_publish_workflow_contains_no_hardcoded_tokens_or_secrets() -> None:
    text = _read_workflow_text()

    # Must never contain PyPI API tokens (e.g. pypi-AgEI...) or stored token secrets.
    assert re.search(r"(?<![A-Za-z0-9-])pypi-", text) is None
    assert "TWINE_PASSWORD" not in text
    assert "PYPI_API_TOKEN" not in text
    assert "password:" not in text
    assert "secrets." not in text


def test_publish_workflow_parses_cleanly_if_pyyaml_available() -> None:
    text = _read_workflow_text()
    if importlib.util.find_spec("yaml") is None:
        return

    import yaml  # type: ignore[import-untyped]

    parsed = yaml.safe_load(text)
    assert isinstance(parsed, dict)
    # PyYAML 1.1 parses bare `on` as boolean True.
    triggers = parsed.get("on", parsed.get(True))
    assert isinstance(triggers, dict)
    assert triggers["release"] == {"types": ["published"]}
    assert triggers["workflow_dispatch"]["inputs"]["publish_to_testpypi"]["default"] is False

    jobs = parsed["jobs"]
    assert set(jobs) == {"build", "publish-pypi", "publish-testpypi"}
    assert jobs["publish-pypi"]["permissions"] == {"id-token": "write"}
    assert jobs["publish-testpypi"]["permissions"] == {"id-token": "write"}
    assert jobs["publish-pypi"]["environment"] == {
        "name": "pypi",
        "url": "https://pypi.org/p/somnaguard",
    }
    assert jobs["publish-testpypi"]["environment"] == {
        "name": "testpypi",
        "url": "https://test.pypi.org/p/somnaguard",
    }
