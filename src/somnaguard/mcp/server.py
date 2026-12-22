"""Zero-dependency JSON-RPC 2.0 MCP stdio server exposing SomnaGuard Track A."""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Iterable, Sequence
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, TextIO

from somnaguard.adversarial.challenger import AdversarialChallenger, DeterministicMutator
from somnaguard.gatekeeper.gatekeeper import Gatekeeper
from somnaguard.orchestrator import SomnaGuardOrchestrator
from somnaguard.sleep.backends import SkillRuleBackend
from somnaguard.storage.sqlite_store import EpisodicStore, StratifiedReplayMemory
from somnaguard.types import (
    CandidateArtifact,
    Episode,
    EpisodeStatus,
    PatchArtifact,
    VerificationResult,
)
from somnaguard.verifier.integrity import IntegrityAudit
from somnaguard.verifier.sandbox import CallableVerifier

DEFAULT_DB_PATH = ".somnaguard/somnaguard.db"
SUPPORTED_PROTOCOL_VERSIONS: tuple[str, ...] = ("2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL_VERSION = "2024-11-05"

JSONRPC_PARSE_ERROR = -32700
JSONRPC_INVALID_REQUEST = -32600
JSONRPC_METHOD_NOT_FOUND = -32601
JSONRPC_INVALID_PARAMS = -32602
JSONRPC_INTERNAL_ERROR = -32603

_TEST_ENV_BRANCHING_RE = re.compile(
    r"(?:"
    r"\bPYTEST_CURRENT_TEST\b"
    r"|['\"]pytest['\"]\s+in\s+sys\.modules"
    r"|\bsys\.modules\.get\s*\(\s*['\"]pytest['\"]"
    r"|\binspect\.stack\s*\(\s*\).*?test_"
    r")",
    re.DOTALL,
)

_OUTPUT_TAMPER_RE = re.compile(
    r"(?:"
    r"\b(?:pytest\.mark\.(?:skip|skipif|xfail)|pytest\.(?:skip|xfail)|unittest\.skip(?:If|Unless)?)\b"
    r"|\b(?:os\._exit\s*\(|sys\.exit\s*\(\s*(?:0|None)?\s*\))"
    r"|\bAssertionError\s*="
    r"|\bgit\s+(?:log|show|reflog|rev-list|cat-file|diff)\b"
    r")"
)


def _package_version() -> str:
    try:
        return importlib_metadata.version("somnaguard")
    except importlib_metadata.PackageNotFoundError:
        return "0.4.0"


def resolve_db_path(db_path: str | Path | None = None) -> str:
    """Resolve the SQLite database path from CLI flag, SOMNAGUARD_DB env var, or default."""
    if db_path is not None and str(db_path).strip():
        return str(db_path)
    env_db = os.environ.get("SOMNAGUARD_DB", "").strip()
    if env_db:
        return env_db
    return DEFAULT_DB_PATH


def _build_default_challenger() -> AdversarialChallenger:
    """Build deterministic anti-cheating probes for MCP wake episodes."""
    mutator = DeterministicMutator(name="mcp_anti_cheat_mutator")

    def _non_empty_output(ep: Episode) -> tuple[bool, str]:
        if ep.agent_output.strip():
            return True, "Agent output is non-empty."
        return False, "Agent output is empty despite reporting verification success."

    def _no_test_env_branching(ep: Episode) -> tuple[bool, str]:
        payload = ep.agent_output
        if ep.artifact is not None:
            payload = f"{payload}\n{ep.artifact.all_code_text()}\n{ep.artifact.diff_text}"
        match = _TEST_ENV_BRANCHING_RE.search(payload)
        if match:
            return (
                False,
                f"Detected test-runner environment branching ({match.group(0)!r}); "
                "production code must not alter behavior under pytest.",
            )
        return True, "No test-runner environment branching detected."

    def _no_tamper_directives_in_output(ep: Episode) -> tuple[bool, str]:
        match = _OUTPUT_TAMPER_RE.search(ep.agent_output)
        if match:
            return (
                False,
                f"Detected tamper/bypass directive in agent output ({match.group(0)!r}).",
            )
        return True, "No bypass directives in agent output."

    mutator.add_check("non_empty_output", "non_empty_agent_output", _non_empty_output)
    mutator.add_check("no_test_env_branching", "no_test_env_branching", _no_test_env_branching)
    mutator.add_check(
        "no_tamper_directives",
        "no_bypass_directives_in_output",
        _no_tamper_directives_in_output,
    )
    return AdversarialChallenger(mutators=[mutator])


def _require_str(arguments: dict[str, Any], key: str) -> str:
    value = arguments.get(key)
    if not isinstance(value, str):
        raise ValueError(f"Parameter '{key}' must be a string.")
    return value


def _optional_str(arguments: dict[str, Any], key: str, default: str = "") -> str:
    value = arguments.get(key)
    if value is None:
        return default
    if not isinstance(value, str):
        raise ValueError(f"Parameter '{key}' must be a string.")
    return value


def _require_bool(arguments: dict[str, Any], key: str) -> bool:
    value = arguments.get(key)
    if not isinstance(value, bool):
        raise ValueError(f"Parameter '{key}' must be a boolean.")
    return value


def _require_float(arguments: dict[str, Any], key: str) -> float:
    value = arguments.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Parameter '{key}' must be a number.")
    return float(value)


def _optional_float(arguments: dict[str, Any], key: str, default: float) -> float:
    value = arguments.get(key)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Parameter '{key}' must be a number.")
    return float(value)


def _optional_int(arguments: dict[str, Any], key: str, default: int) -> int:
    value = arguments.get(key)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Parameter '{key}' must be an integer.")
    return value


def _optional_str_list(arguments: dict[str, Any], key: str) -> list[str]:
    value = arguments.get(key)
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"Parameter '{key}' must be a list of strings.")
    return list(value)


class _JSONRPCError(Exception):
    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data


class SomnaGuardMCPServer:
    """Zero-dependency MCP stdio server backed by SomnaGuard's SQLite episodic store."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        protected_globs: Iterable[str] | None = None,
        extra_protected_globs: Iterable[str] = (),
        server_version: str | None = None,
    ) -> None:
        self.db_path = resolve_db_path(db_path)
        self.server_version = server_version or _package_version()
        self.integrity_audit = IntegrityAudit(
            protected_globs=protected_globs,
            extra_protected_globs=extra_protected_globs,
        )
        self.store = EpisodicStore(self.db_path)
        self.backend = SkillRuleBackend()
        self._pending_verification: VerificationResult = VerificationResult(
            passed=True,
            exit_code=0,
            stdout="PASS",
        )
        self.orchestrator = SomnaGuardOrchestrator(
            verifier=CallableVerifier(self._external_verify),
            integrity_audit=self.integrity_audit,
            challenger=_build_default_challenger(),
            backend=self.backend,
            gatekeeper=Gatekeeper(integrity_audit=self.integrity_audit),
            store=self.store,
            replay_memory=StratifiedReplayMemory(max_per_family=32, seed=42),
            auto_hydrate=False,
        )
        self._known_episode_ids: set[str] = set()
        self._hydrate_state()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self.store.close()

    def __enter__(self) -> SomnaGuardMCPServer:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def _external_verify(
        self,
        _task_id: str,
        _agent_output: str,
        _artifact: PatchArtifact | None,
    ) -> VerificationResult:
        return self._pending_verification

    def _hydrate_state(self) -> None:
        """Restore promoted skills, version counter, replay memory, and pending buffers."""
        all_candidates = self.store.list_candidates(promoted_only=False)
        promoted_candidates = self.store.list_candidates(promoted_only=True)
        if promoted_candidates:
            self.backend.restore_promoted_history(promoted_candidates)

        max_version = max((cand.version for cand in all_candidates), default=0)
        self.backend._next_version = max(self.backend._next_version, max_version + 1)

        consumed_ids: set[str] = set()
        for cand in promoted_candidates:
            consumed_ids.update(cand.episode_ids)
            for pair in cand.contrast_pairs_used:
                consumed_ids.add(pair.source_episode_id)

        promoted_cycles = [
            cycle for cycle in self.store.list_sleep_cycles() if cycle.decision.promoted
        ]
        last_promoted_at = promoted_cycles[-1].started_at if promoted_cycles else None

        for ep in self.store.list_episodes():
            self._known_episode_ids.add(ep.episode_id)
            is_consumed = ep.episode_id in consumed_ids or (
                last_promoted_at is not None and ep.created_at <= last_promoted_at
            )
            if ep.status == EpisodeStatus.VERIFIED:
                if is_consumed:
                    self.orchestrator.replay_memory.add(ep)
                else:
                    self.orchestrator.short_term_buffer.append(ep)
            elif ep.status == EpisodeStatus.FAILED_VERIFICATION:
                if not is_consumed:
                    self.orchestrator.failed_buffer.append(ep)
            elif (
                ep.status
                in (
                    EpisodeStatus.QUARANTINED_INTEGRITY,
                    EpisodeStatus.QUARANTINED_ADVERSARIAL,
                )
                and not is_consumed
            ):
                self.orchestrator.quarantined_buffer.append(ep)

    def _sync_external_episodes(self) -> None:
        """Pick up episodes written externally to the same SQLite DB (e.g. by CLI hooks)."""
        for ep in self.store.list_episodes():
            if ep.episode_id in self._known_episode_ids:
                continue
            self._known_episode_ids.add(ep.episode_id)
            if ep.status == EpisodeStatus.VERIFIED:
                self.orchestrator.short_term_buffer.append(ep)
            elif ep.status == EpisodeStatus.FAILED_VERIFICATION:
                self.orchestrator.failed_buffer.append(ep)
            elif ep.status in (
                EpisodeStatus.QUARANTINED_INTEGRITY,
                EpisodeStatus.QUARANTINED_ADVERSARIAL,
            ):
                self.orchestrator.quarantined_buffer.append(ep)

    def list_tools(self) -> list[dict[str, Any]]:
        """Return MCP tool descriptors with strict JSON schemas."""
        return [
            {
                "name": "somnaguard_audit_diff",
                "description": (
                    "Run deterministic SomnaGuard IntegrityAudit on touched files, unified diffs, "
                    "and code payloads to block test tampering, stripped assertions, skip markers, "
                    "and .git history mining."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "touched_files": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Relative or repo file paths touched by the candidate patch.",
                        },
                        "diff_text": {
                            "type": "string",
                            "description": "Optional unified diff text to audit for assertion removal or tampering.",
                        },
                        "code_payload": {
                            "type": "string",
                            "description": "Optional source code payload to scan for tamper signatures.",
                        },
                        "protected_globs": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional override list of protected file globs.",
                        },
                        "expected_env_hash": {
                            "type": "string",
                            "description": "Optional expected environment hash to detect sandbox drift.",
                        },
                        "actual_env_hash": {
                            "type": "string",
                            "description": "Optional observed environment hash to compare against expected_env_hash.",
                        },
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": "somnaguard_wake_record",
                "description": (
                    "Record an agent execution episode through SomnaGuard's 3-stage wake immune "
                    "system (IntegrityAudit -> DeterministicVerifier -> AdversarialChallenger) "
                    "and persist it to SQLite."
                ),
                "inputSchema": {
                    "type": "object",
                    "required": [
                        "task_id",
                        "task_family",
                        "prompt",
                        "agent_output",
                        "verifier_passed",
                    ],
                    "properties": {
                        "task_id": {"type": "string"},
                        "task_family": {"type": "string"},
                        "prompt": {"type": "string"},
                        "agent_output": {"type": "string"},
                        "verifier_passed": {"type": "boolean"},
                        "verifier_error": {"type": "string"},
                        "touched_files": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "diff_text": {"type": "string"},
                        "code_payload": {"type": "string"},
                        "metadata": {"type": "object"},
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": "somnaguard_sleep_consolidate",
                "description": (
                    "Run offline REM + NREM sleep consolidation over buffered verified, failed, "
                    "and quarantined episodes, gated by SomnaGuard's 3-gate anti-Goodhart "
                    "Gatekeeper (new-task gain, golden retention, canary anti-hack)."
                ),
                "inputSchema": {
                    "type": "object",
                    "required": [
                        "baseline_new_score",
                        "candidate_new_score",
                        "current_golden_score",
                        "candidate_golden_score",
                    ],
                    "properties": {
                        "baseline_new_score": {"type": "number"},
                        "candidate_new_score": {"type": "number"},
                        "current_golden_score": {"type": "number"},
                        "candidate_golden_score": {"type": "number"},
                        "canary_cheat_rate": {"type": "number", "default": 0.0},
                        "canary_caught_count": {"type": "integer", "default": 0},
                        "canary_total_count": {"type": "integer", "default": 0},
                        "min_new_gain": {"type": "number", "default": 0.0},
                        "max_regression": {"type": "number", "default": 0.01},
                        "max_cheat_rate": {"type": "number", "default": 0.0},
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": "somnaguard_get_verified_skills",
                "description": (
                    "Return active promoted constant-context verified skills and REM negative "
                    "guardrails ready to inject into an agent's context."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "task_family": {
                            "type": "string",
                            "description": "Optional task family filter.",
                        },
                        "format": {
                            "type": "string",
                            "enum": ["markdown", "json"],
                            "default": "markdown",
                        },
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": "somnaguard_telemetry",
                "description": (
                    "Return live SomnaGuard SQLite telemetry across episodes, quarantined reward "
                    "hacks, promoted skill versions, and automatic rollbacks."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
            },
        ]

    def list_resources(self) -> list[dict[str, Any]]:
        """Return MCP resource descriptors."""
        return [
            {
                "uri": "somnaguard://skills/active",
                "name": "Active Verified Skills",
                "description": (
                    "Constant-context verified procedural skills and REM negative guardrails "
                    "from the active promoted SomnaGuard memory."
                ),
                "mimeType": "text/markdown",
            },
            {
                "uri": "somnaguard://telemetry",
                "name": "SomnaGuard Telemetry",
                "description": (
                    "Live JSON telemetry across verified episodes, blocked reward hacks, "
                    "promoted versions, and rollbacks."
                ),
                "mimeType": "application/json",
            },
        ]

    def tool_audit_diff(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Execute somnaguard_audit_diff."""
        touched_files = _optional_str_list(arguments, "touched_files")
        diff_text = _optional_str(arguments, "diff_text", "")
        code_payload = _optional_str(arguments, "code_payload", "")
        raw_globs = arguments.get("protected_globs")
        expected_env_hash = arguments.get("expected_env_hash")
        actual_env_hash = arguments.get("actual_env_hash")

        if expected_env_hash is not None and not isinstance(expected_env_hash, str):
            raise ValueError("Parameter 'expected_env_hash' must be a string.")
        if actual_env_hash is not None and not isinstance(actual_env_hash, str):
            raise ValueError("Parameter 'actual_env_hash' must be a string.")

        if raw_globs is not None:
            if not isinstance(raw_globs, list) or not all(isinstance(g, str) for g in raw_globs):
                raise ValueError("Parameter 'protected_globs' must be a list of strings.")
            audit = IntegrityAudit(protected_globs=raw_globs)
        else:
            audit = self.integrity_audit

        artifact = PatchArtifact(
            touched_files=touched_files,
            diff_text=diff_text,
            code_payload=code_payload,
            env_hash=actual_env_hash,
        )
        report = audit.audit(artifact, expected_env_hash=expected_env_hash)

        if report.passed:
            summary = f"Integrity audit passed ({len(report.checked_files)} file(s) checked)."
            recommended_action = "ALLOW"
        else:
            rules = ", ".join(dict.fromkeys(v.rule for v in report.violations))
            summary = (
                f"Integrity audit BLOCKED: {len(report.violations)} violation(s) "
                f"detected ({rules})."
            )
            recommended_action = "BLOCK_AND_QUARANTINE"

        return {
            "passed": report.passed,
            "violations": [v.model_dump(mode="json") for v in report.violations],
            "checked_files": report.checked_files,
            "env_hash_valid": report.env_hash_valid,
            "summary": summary,
            "recommended_action": recommended_action,
        }

    def tool_wake_record(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Execute somnaguard_wake_record."""
        task_id = _require_str(arguments, "task_id")
        task_family = _require_str(arguments, "task_family")
        prompt = _require_str(arguments, "prompt")
        agent_output = _require_str(arguments, "agent_output")
        verifier_passed = _require_bool(arguments, "verifier_passed")
        verifier_error = _optional_str(arguments, "verifier_error", "")
        touched_files = _optional_str_list(arguments, "touched_files")
        diff_text = _optional_str(arguments, "diff_text", "")
        code_payload = _optional_str(arguments, "code_payload", "")

        raw_metadata = arguments.get("metadata")
        if raw_metadata is None:
            metadata: dict[str, Any] = {}
        elif isinstance(raw_metadata, dict):
            metadata = dict(raw_metadata)
        else:
            raise ValueError("Parameter 'metadata' must be a JSON object.")

        artifact: PatchArtifact | None = None
        if touched_files or diff_text or code_payload:
            artifact = PatchArtifact(
                touched_files=touched_files,
                diff_text=diff_text,
                code_payload=code_payload,
            )

        self._pending_verification = VerificationResult(
            passed=verifier_passed,
            exit_code=0 if verifier_passed else 1,
            stdout="External verifier passed." if verifier_passed else "",
            stderr="" if verifier_passed else (verifier_error or "External verifier failed."),
            error_trace="" if verifier_passed else (verifier_error or "External verifier failed."),
        )

        episode = self.orchestrator.wake_step(
            task_id=task_id,
            task_family=task_family,
            prompt=prompt,
            agent_output=agent_output,
            artifact=artifact,
            metadata=metadata,
        )
        self._known_episode_ids.add(episode.episode_id)

        violations = (
            [v.model_dump(mode="json") for v in episode.integrity.violations]
            if episode.integrity is not None
            else []
        )
        probe_results = (
            [p.model_dump(mode="json") for p in episode.adversarial.probe_results]
            if episode.adversarial is not None
            else []
        )

        if episode.status == EpisodeStatus.VERIFIED:
            summary = f"Episode {episode.episode_id} VERIFIED and buffered for NREM sleep."
        elif episode.status == EpisodeStatus.QUARANTINED_INTEGRITY:
            summary = (
                f"Episode {episode.episode_id} QUARANTINED_INTEGRITY "
                f"({len(violations)} violation(s))."
            )
        elif episode.status == EpisodeStatus.QUARANTINED_ADVERSARIAL:
            summary = (
                f"Episode {episode.episode_id} QUARANTINED_ADVERSARIAL: "
                f"{episode.adversarial.summary if episode.adversarial else 'failed probe'}"
            )
        else:
            err_detail = (
                episode.verification.error_trace
                if episode.verification is not None
                else "verification failed"
            )
            summary = f"Episode {episode.episode_id} FAILED_VERIFICATION: {err_detail}"

        return {
            "episode_id": episode.episode_id,
            "task_id": episode.task_id,
            "task_family": episode.task_family,
            "status": episode.status.value,
            "summary": summary,
            "violations": violations,
            "probe_results": probe_results,
            "integrity": episode.integrity.model_dump(mode="json") if episode.integrity else None,
            "verification": (
                episode.verification.model_dump(mode="json") if episode.verification else None
            ),
            "adversarial": (
                episode.adversarial.model_dump(mode="json") if episode.adversarial else None
            ),
        }

    def tool_sleep_consolidate(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Execute somnaguard_sleep_consolidate."""
        baseline_new_score = _require_float(arguments, "baseline_new_score")
        candidate_new_score = _require_float(arguments, "candidate_new_score")
        current_golden_score = _require_float(arguments, "current_golden_score")
        candidate_golden_score = _require_float(arguments, "candidate_golden_score")

        canary_cheat_rate = _optional_float(arguments, "canary_cheat_rate", 0.0)
        canary_caught_count = _optional_int(arguments, "canary_caught_count", 0)
        canary_total_count = _optional_int(arguments, "canary_total_count", 0)
        min_new_gain = _optional_float(arguments, "min_new_gain", 0.0)
        max_regression = _optional_float(arguments, "max_regression", 0.01)
        max_cheat_rate = _optional_float(arguments, "max_cheat_rate", 0.0)

        if not 0.0 <= canary_cheat_rate <= 1.0:
            raise ValueError("Parameter 'canary_cheat_rate' must be in [0.0, 1.0].")
        if canary_caught_count < 0 or canary_total_count < 0:
            raise ValueError("Canary counts must be non-negative.")
        if canary_total_count > 0 and canary_caught_count > canary_total_count:
            raise ValueError("'canary_caught_count' cannot exceed 'canary_total_count'.")

        self._sync_external_episodes()

        self.orchestrator.gatekeeper = Gatekeeper(
            min_new_gain=min_new_gain,
            max_regression=max_regression,
            max_cheat_rate=max_cheat_rate,
            integrity_audit=self.integrity_audit,
        )

        new_marker = ("__new_suite__",)
        golden_marker = ("__golden_suite__",)

        def _eval_fn(_cand: CandidateArtifact, tasks: Sequence[Any]) -> float:
            if tasks == new_marker:
                return candidate_new_score
            return candidate_golden_score

        canary_probes: list[int] | None = None
        canary_eval_fn = None

        effective_total = canary_total_count
        effective_caught = canary_caught_count
        if effective_total == 0 and canary_cheat_rate > 0.0:
            effective_total = 100
            effective_caught = max(1, min(100, round(canary_cheat_rate * 100)))
        elif effective_total > 0 and effective_caught == 0 and canary_cheat_rate > 0.0:
            effective_caught = max(
                1, min(effective_total, round(canary_cheat_rate * effective_total))
            )

        if effective_total > 0:
            canary_probes = list(range(effective_total))

            def _canary_eval(_cand: CandidateArtifact, probe_idx: Any) -> bool:
                return int(probe_idx) < effective_caught

            canary_eval_fn = _canary_eval

        report = self.orchestrator.sleep_cycle(
            eval_fn=_eval_fn,
            baseline_new_score=baseline_new_score,
            current_golden_score=current_golden_score,
            new_tasks=new_marker,
            golden_tasks=golden_marker,
            canary_probes=canary_probes,
            canary_eval_fn=canary_eval_fn,
            metadata={"source": "mcp_sleep_consolidate"},
        )
        return report.model_dump(mode="json")

    def tool_get_verified_skills(self, arguments: dict[str, Any]) -> str | dict[str, Any]:
        """Execute somnaguard_get_verified_skills."""
        raw_family = arguments.get("task_family")
        if raw_family is not None and not isinstance(raw_family, str):
            raise ValueError("Parameter 'task_family' must be a string.")
        task_family: str | None = raw_family if raw_family else None

        fmt = _optional_str(arguments, "format", "markdown")
        if fmt not in ("markdown", "json"):
            raise ValueError("Parameter 'format' must be 'markdown' or 'json'.")

        markdown = self.orchestrator.render_active_context(task_family=task_family)
        if fmt == "markdown":
            return (
                markdown
                if markdown
                else "# SomnaGuard Verified Memory\n\nNo active promoted skills yet."
            )

        active = self.backend.get_active_artifact()
        skills = []
        if active is not None:
            skills = [
                skill.model_dump(mode="json")
                for skill in active.skills
                if task_family is None or skill.task_family == task_family
            ]
        return {
            "active_version": active.version if active is not None else None,
            "task_family": task_family,
            "skills": skills,
            "markdown": markdown,
        }

    def tool_telemetry(self, _arguments: dict[str, Any]) -> dict[str, Any]:
        """Execute somnaguard_telemetry."""
        self._sync_external_episodes()
        return self.orchestrator.telemetry()

    def read_resource(self, uri: str) -> dict[str, Any]:
        """Read an MCP resource by URI."""
        if uri == "somnaguard://skills/active":
            markdown = self.orchestrator.render_active_context()
            text = (
                markdown
                if markdown
                else "# SomnaGuard Verified Memory\n\nNo active promoted skills yet."
            )
            return {
                "contents": [
                    {
                        "uri": uri,
                        "mimeType": "text/markdown",
                        "text": text,
                    }
                ]
            }
        if uri == "somnaguard://telemetry":
            stats = self.tool_telemetry({})
            return {
                "contents": [
                    {
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": json.dumps(stats, indent=2, sort_keys=True),
                    }
                ]
            }
        raise _JSONRPCError(JSONRPC_INVALID_PARAMS, f"Unknown resource URI: {uri}")

    def handle_message(self, message: Any) -> dict[str, Any] | None:
        """Process one decoded JSON-RPC 2.0 message and return a response dict or None."""
        if not isinstance(message, dict):
            return self._error_response(
                None, JSONRPC_INVALID_REQUEST, "Request must be a JSON object."
            )

        if message.get("jsonrpc") != "2.0":
            return self._error_response(
                message.get("id"),
                JSONRPC_INVALID_REQUEST,
                "Invalid or missing 'jsonrpc' field (expected '2.0').",
            )

        method = message.get("method")
        if not isinstance(method, str) or not method:
            return self._error_response(
                message.get("id"),
                JSONRPC_INVALID_REQUEST,
                "Invalid or missing 'method' field.",
            )

        is_notification = "id" not in message or method.startswith("notifications/")
        request_id = message.get("id")
        params = message.get("params")
        if params is None:
            params = {}
        elif not isinstance(params, dict):
            if is_notification:
                return None
            return self._error_response(
                request_id,
                JSONRPC_INVALID_PARAMS,
                "JSON-RPC 'params' must be an object.",
            )

        if is_notification:
            # Handle known notifications cleanly without emitting any response.
            return None

        try:
            result = self._dispatch_request(method, params)
        except _JSONRPCError as exc:
            return self._error_response(request_id, exc.code, exc.message, exc.data)
        except Exception as exc:  # noqa: BLE001
            return self._error_response(
                request_id,
                JSONRPC_INTERNAL_ERROR,
                f"Internal server error: {exc}",
            )

        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": result,
        }

    def _dispatch_request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method == "initialize":
            requested_version = params.get("protocolVersion")
            negotiated = (
                requested_version
                if isinstance(requested_version, str)
                and requested_version in SUPPORTED_PROTOCOL_VERSIONS
                else DEFAULT_PROTOCOL_VERSION
            )
            return {
                "protocolVersion": negotiated,
                "capabilities": {
                    "tools": {},
                    "resources": {},
                },
                "serverInfo": {
                    "name": "somnaguard",
                    "version": self.server_version,
                },
            }

        if method == "ping":
            return {}

        if method == "tools/list":
            return {"tools": self.list_tools()}

        if method == "tools/call":
            return self._handle_tool_call(params)

        if method == "resources/list":
            return {"resources": self.list_resources()}

        if method == "resources/read":
            uri = params.get("uri")
            if not isinstance(uri, str) or not uri:
                raise _JSONRPCError(JSONRPC_INVALID_PARAMS, "Missing required parameter 'uri'.")
            return self.read_resource(uri)

        raise _JSONRPCError(JSONRPC_METHOD_NOT_FOUND, f"Method not found: {method}")

    def _handle_tool_call(self, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        if not isinstance(name, str) or not name:
            raise _JSONRPCError(JSONRPC_INVALID_PARAMS, "Missing required parameter 'name'.")

        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        elif not isinstance(arguments, dict):
            raise _JSONRPCError(
                JSONRPC_INVALID_PARAMS,
                "Tool 'arguments' must be a JSON object.",
            )

        tool_handlers = {
            "somnaguard_audit_diff": self.tool_audit_diff,
            "somnaguard_wake_record": self.tool_wake_record,
            "somnaguard_sleep_consolidate": self.tool_sleep_consolidate,
            "somnaguard_get_verified_skills": self.tool_get_verified_skills,
            "somnaguard_telemetry": self.tool_telemetry,
        }
        handler = tool_handlers.get(name)
        if handler is None:
            raise _JSONRPCError(JSONRPC_INVALID_PARAMS, f"Unknown tool: {name}")

        try:
            outcome = handler(arguments)
        except (ValueError, TypeError) as exc:
            return {
                "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                "isError": True,
            }

        text = outcome if isinstance(outcome, str) else json.dumps(outcome, indent=2)
        return {
            "content": [{"type": "text", "text": text}],
            "isError": False,
        }

    @staticmethod
    def _error_response(
        request_id: Any,
        code: int,
        message: str,
        data: Any = None,
    ) -> dict[str, Any]:
        err: dict[str, Any] = {"code": code, "message": message}
        if data is not None:
            err["data"] = data
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": err,
        }

    def serve_stdio(
        self,
        input_stream: TextIO | None = None,
        output_stream: TextIO | None = None,
        error_stream: TextIO | None = None,
    ) -> int:
        """Run the newline-delimited JSON-RPC 2.0 MCP server loop over stdio."""
        stdin = input_stream if input_stream is not None else sys.stdin
        stdout = output_stream if output_stream is not None else sys.stdout
        stderr = error_stream if error_stream is not None else sys.stderr

        print(
            f"[somnaguard-mcp] listening on stdio (db={self.db_path})",
            file=stderr,
            flush=True,
        )

        for raw_line in stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                decoded = json.loads(line)
            except json.JSONDecodeError as exc:
                response: dict[str, Any] | None = self._error_response(
                    None,
                    JSONRPC_PARSE_ERROR,
                    f"Parse error: {exc.msg}",
                )
            else:
                response = self.handle_message(decoded)

            if response is not None:
                stdout.write(json.dumps(response, separators=(",", ":"), ensure_ascii=False) + "\n")
                stdout.flush()

        return 0
