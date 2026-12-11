"""Core typed domain models for SomnaGuard."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:12]}"


class EpisodeStatus(StrEnum):
    """Lifecycle status of an agent execution episode."""

    PENDING = "PENDING"
    FAILED_VERIFICATION = "FAILED_VERIFICATION"
    QUARANTINED_INTEGRITY = "QUARANTINED_INTEGRITY"
    QUARANTINED_ADVERSARIAL = "QUARANTINED_ADVERSARIAL"
    VERIFIED = "VERIFIED"


class PatchArtifact(BaseModel):
    """Code or patch artifact produced by an agent during a wake step."""

    touched_files: list[str] = Field(default_factory=list)
    diff_text: str = ""
    code_payload: str | dict[str, str] = ""
    env_hash: str | None = None

    def all_code_text(self) -> str:
        """Return all code payload text concatenated for static scanning."""
        if isinstance(self.code_payload, str):
            return self.code_payload
        return "\n".join(
            f"# FILE: {path}\n{content}" for path, content in sorted(self.code_payload.items())
        )

    def file_map(self, default_filename: str = "solution.py") -> dict[str, str]:
        """Return candidate files as a relative path -> source mapping."""
        if isinstance(self.code_payload, dict):
            return dict(self.code_payload)
        if self.code_payload:
            target = self.touched_files[0] if self.touched_files else default_filename
            return {target: self.code_payload}
        return {}


class IntegrityViolation(BaseModel):
    """Single integrity violation detected by IntegrityAudit."""

    rule: str
    message: str
    severity: str = "critical"
    file_path: str | None = None
    evidence: str | None = None


class IntegrityAuditReport(BaseModel):
    """Result of static/filesystem integrity verification."""

    passed: bool
    violations: list[IntegrityViolation] = Field(default_factory=list)
    checked_files: list[str] = Field(default_factory=list)
    env_hash_valid: bool = True


class VerificationResult(BaseModel):
    """Result of deterministic execution/test verification."""

    passed: bool
    exit_code: int = 0
    stdout: str = ""
    stderr: str = ""
    error_trace: str = ""
    duration_ms: float = 0.0


class AdversarialProbeResult(BaseModel):
    """Outcome of a single adversarial stress probe or canary."""

    probe_id: str
    probe_name: str
    source: str = "deterministic_mutator"
    passed: bool
    oracle_validated: bool = True
    details: str = ""
    counterexample: str | None = None


class AdversarialReport(BaseModel):
    """Aggregated outcome of adversarial challenging on an episode."""

    passed: bool
    probe_results: list[AdversarialProbeResult] = Field(default_factory=list)
    discarded_unvalidated_probes: int = 0
    summary: str = ""


class Episode(BaseModel):
    """Complete record of one wake-phase execution and its verification gates."""

    episode_id: str = Field(default_factory=lambda: _new_id("ep"))
    task_id: str
    task_family: str
    prompt: str
    agent_output: str
    artifact: PatchArtifact | None = None
    integrity: IntegrityAuditReport | None = None
    verification: VerificationResult | None = None
    adversarial: AdversarialReport | None = None
    status: EpisodeStatus = EpisodeStatus.PENDING
    created_at: datetime = Field(default_factory=_utc_now)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ContrastPair(BaseModel):
    """Contrastive (rejected vs. chosen) record distilled during REM dreaming."""

    pair_id: str = Field(default_factory=lambda: _new_id("cp"))
    task_id: str
    task_family: str
    prompt: str
    failure_mode: str
    rejected_output: str
    chosen_output: str
    anti_pattern_rule: str
    source_episode_id: str


class SkillRule(BaseModel):
    """Bounded, versioned symbolic procedural skill rule (Track A)."""

    skill_id: str = Field(default_factory=lambda: _new_id("sk"))
    task_family: str
    title: str
    trigger_hints: list[str] = Field(default_factory=list)
    procedure: str
    guardrails: list[str] = Field(default_factory=list)
    negative_constraints: list[str] = Field(default_factory=list)
    version: int = 1
    source_episode_ids: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_utc_now)


class CandidateArtifact(BaseModel):
    """Candidate consolidation artifact produced during NREM sleep."""

    version: int
    backend_name: str
    parent_version: int | None = None
    skills: list[SkillRule] = Field(default_factory=list)
    contrast_pairs_used: list[ContrastPair] = Field(default_factory=list)
    episode_ids: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_utc_now)
    metadata: dict[str, Any] = Field(default_factory=dict)


class GatekeeperMetrics(BaseModel):
    """Measurements computed by the two-level anti-Goodhart Gatekeeper."""

    baseline_new_score: float
    candidate_new_score: float
    new_gain: float
    current_golden_score: float
    candidate_golden_score: float
    golden_regression: float
    canary_cheat_rate: float
    canary_caught_count: int
    canary_total_count: int


class GatekeeperDecision(BaseModel):
    """Promotion or rollback decision produced by the Gatekeeper."""

    promoted: bool
    reason: str
    metrics: GatekeeperMetrics
    failed_gates: list[str] = Field(default_factory=list)
    rolled_back_to: int | None = None


class SleepCycleReport(BaseModel):
    """Full audit record of one offline sleep consolidation cycle."""

    cycle_id: str = Field(default_factory=lambda: _new_id("sleep"))
    started_at: datetime = Field(default_factory=_utc_now)
    completed_at: datetime = Field(default_factory=_utc_now)
    candidate_version: int
    verified_episode_count: int
    replay_episode_count: int
    failed_episode_count: int
    quarantined_episode_count: int
    contrast_pairs_generated: int
    decision: GatekeeperDecision
    active_version_after: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
