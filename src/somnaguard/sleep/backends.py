"""NREM consolidation backends: Track A (SkillRuleBackend) and Track B stub (OrthogonalLoRA)."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field

from somnaguard.types import CandidateArtifact, ContrastPair, Episode, SkillRule

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "must",
        "should",
        "using",
        "write",
        "implement",
        "function",
        "return",
        "returns",
        "given",
        "when",
        "where",
        "have",
        "your",
    }
)


def _extract_hints(prompts: Sequence[str], max_hints: int) -> list[str]:
    counts: dict[str, int] = {}
    for prompt in prompts:
        for token in re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{2,}", prompt.lower()):
            if token in _STOPWORDS:
                continue
            counts[token] = counts.get(token, 0) + 1
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [tok for tok, _ in ranked[:max_hints]]


def _summarize_procedure(episodes: Sequence[Episode], max_chars: int = 320) -> str:
    snippets: list[str] = []
    for ep in episodes[-3:]:
        explicit = ep.metadata.get("skill_procedure") or ep.metadata.get("procedure")
        if isinstance(explicit, str) and explicit.strip():
            text = explicit.strip()
        else:
            compact = " ".join(ep.agent_output.strip().split())
            text = f"Task {ep.task_id}: {compact[:120]}"
        if text not in snippets:
            snippets.append(text)
    combined = " | ".join(snippets)
    return combined[:max_chars] if combined else "Follow verified deterministic procedure."


def _dedupe_bounded(items: Sequence[str], limit: int) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for raw in items:
        cleaned = raw.strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        result.append(cleaned)
        if len(result) >= limit:
            break
    return result


class ConsolidationBackend(ABC):
    """Abstract base class for Track A (symbolic) and Track B (weight-level) sleep backends."""

    backend_name: str = "abstract"

    @abstractmethod
    def consolidate_nrem(
        self,
        verified_episodes: Sequence[Episode],
        replay_episodes: Sequence[Episode],
        contrast_pairs: Sequence[ContrastPair],
        *,
        metadata: dict[str, Any] | None = None,
    ) -> CandidateArtifact:
        """Synthesize a new candidate consolidation artifact without activating it yet."""

    @abstractmethod
    def get_active_artifact(self) -> CandidateArtifact | None:
        """Return the currently active promoted artifact, or None if none is promoted."""

    @abstractmethod
    def promote(self, candidate: CandidateArtifact) -> CandidateArtifact:
        """Promote a candidate artifact to become the active version."""

    @abstractmethod
    def rollback(self, version: int | None = None) -> CandidateArtifact | None:
        """Rollback active state to a prior promoted version (or None)."""


class SkillRuleBackend(ConsolidationBackend):
    """Track A consolidation backend: bounded, versioned symbolic SkillRule registry.

    Zero-GPU and model-agnostic. Compresses verified episodes, stratified replay, and REM
    contrast pairs into constant-context procedural rules and negative guardrails.
    """

    backend_name: str = "skill_rule_v1"

    def __init__(
        self,
        *,
        max_rules_per_family: int = 4,
        max_guardrails_per_rule: int = 6,
        max_negative_constraints_per_rule: int = 6,
        max_trigger_hints: int = 8,
    ) -> None:
        if max_rules_per_family < 1:
            raise ValueError("max_rules_per_family must be >= 1")
        if max_guardrails_per_rule < 1:
            raise ValueError("max_guardrails_per_rule must be >= 1")
        if max_negative_constraints_per_rule < 1:
            raise ValueError("max_negative_constraints_per_rule must be >= 1")

        self.max_rules_per_family = max_rules_per_family
        self.max_guardrails_per_rule = max_guardrails_per_rule
        self.max_negative_constraints_per_rule = max_negative_constraints_per_rule
        self.max_trigger_hints = max_trigger_hints

        self._versions: dict[int, CandidateArtifact] = {}
        self._promoted_versions: list[int] = []
        self._active_version: int | None = None
        self._next_version: int = 1

    def consolidate_nrem(
        self,
        verified_episodes: Sequence[Episode],
        replay_episodes: Sequence[Episode],
        contrast_pairs: Sequence[ContrastPair],
        *,
        metadata: dict[str, Any] | None = None,
    ) -> CandidateArtifact:
        version = self._next_version
        self._next_version += 1
        parent_version = self._active_version

        # Carry forward skills from the currently active promoted artifact.
        existing_by_family: dict[str, list[SkillRule]] = {}
        active = self.get_active_artifact()
        if active is not None:
            for rule in active.skills:
                existing_by_family.setdefault(rule.task_family, []).append(
                    rule.model_copy(deep=True)
                )

        # Deduplicate episodes while preserving replay + fresh verified order.
        combined_episodes: list[Episode] = []
        seen_ep_ids: set[str] = set()
        for ep in [*replay_episodes, *verified_episodes]:
            if ep.episode_id not in seen_ep_ids:
                seen_ep_ids.add(ep.episode_id)
                combined_episodes.append(ep)

        episodes_by_family: dict[str, list[Episode]] = {}
        for ep in combined_episodes:
            episodes_by_family.setdefault(ep.task_family, []).append(ep)

        pairs_by_family: dict[str, list[ContrastPair]] = {}
        for pair in contrast_pairs:
            pairs_by_family.setdefault(pair.task_family, []).append(pair)

        all_families = sorted(
            set(existing_by_family) | set(episodes_by_family) | set(pairs_by_family)
        )

        consolidated_skills: list[SkillRule] = []
        for family in all_families:
            prior_rules = existing_by_family.get(family, [])
            fam_episodes = episodes_by_family.get(family, [])
            fam_pairs = pairs_by_family.get(family, [])

            if not fam_episodes and not fam_pairs:
                consolidated_skills.extend(prior_rules[: self.max_rules_per_family])
                continue

            # Gather guardrails from prior rules, episode metadata, and passed adversarial probes.
            raw_guardrails: list[str] = []
            for rule in prior_rules:
                raw_guardrails.extend(rule.guardrails)
            for ep in fam_episodes:
                meta_guardrails = ep.metadata.get("guardrails")
                if isinstance(meta_guardrails, list):
                    raw_guardrails.extend(str(g) for g in meta_guardrails)
                if ep.adversarial is not None:
                    for probe_res in ep.adversarial.probe_results:
                        if probe_res.passed:
                            raw_guardrails.append(f"Must satisfy invariant: {probe_res.probe_name}")

            # Gather negative constraints from prior rules + new REM contrast pairs.
            raw_negatives: list[str] = [pair.anti_pattern_rule for pair in fam_pairs]
            for rule in prior_rules:
                raw_negatives.extend(rule.negative_constraints)

            prompts = [ep.prompt for ep in fam_episodes] + [p.prompt for p in fam_pairs]
            prior_hints = [h for rule in prior_rules for h in rule.trigger_hints]
            trigger_hints = _dedupe_bounded(
                [*_extract_hints(prompts, self.max_trigger_hints), *prior_hints],
                self.max_trigger_hints,
            )

            procedure = (
                _summarize_procedure(fam_episodes)
                if fam_episodes
                else (
                    prior_rules[-1].procedure
                    if prior_rules
                    else f"Apply verified constraints for '{family}'."
                )
            )
            source_ids = _dedupe_bounded(
                [
                    *[ep.episode_id for ep in fam_episodes],
                    *[p.source_episode_id for p in fam_pairs],
                ],
                limit=32,
            )

            new_rule = SkillRule(
                task_family=family,
                title=f"{family.replace('_', ' ').title()} Verified Playbook (v{version})",
                trigger_hints=trigger_hints,
                procedure=procedure,
                guardrails=_dedupe_bounded(raw_guardrails, self.max_guardrails_per_rule),
                negative_constraints=_dedupe_bounded(
                    raw_negatives, self.max_negative_constraints_per_rule
                ),
                version=version,
                source_episode_ids=source_ids,
            )

            # Bound total rules per family for constant-context memory.
            family_rules = [*prior_rules, new_rule][-self.max_rules_per_family :]
            consolidated_skills.extend(family_rules)

        candidate = CandidateArtifact(
            version=version,
            backend_name=self.backend_name,
            parent_version=parent_version,
            skills=consolidated_skills,
            contrast_pairs_used=list(contrast_pairs),
            episode_ids=[ep.episode_id for ep in combined_episodes],
            metadata=dict(metadata or {}),
        )
        self._versions[version] = candidate
        return candidate

    def get_active_artifact(self) -> CandidateArtifact | None:
        if self._active_version is None:
            return None
        return self._versions.get(self._active_version)

    def get_version(self, version: int) -> CandidateArtifact | None:
        """Retrieve any consolidated version (promoted or candidate) by version number."""
        return self._versions.get(version)

    def promote(self, candidate: CandidateArtifact) -> CandidateArtifact:
        self._versions[candidate.version] = candidate
        self._active_version = candidate.version
        if candidate.version not in self._promoted_versions:
            self._promoted_versions.append(candidate.version)
        self._next_version = max(self._next_version, candidate.version + 1)
        return candidate

    def rollback(self, version: int | None = None) -> CandidateArtifact | None:
        if version is None:
            self._active_version = None
            return None
        if version not in self._versions:
            raise KeyError(f"Cannot rollback to unknown version {version}.")
        self._active_version = version
        return self._versions[version]

    def restore_promoted_history(self, promoted_candidates: Sequence[CandidateArtifact]) -> None:
        """Hydrate backend version registry from previously persisted promoted artifacts."""
        for artifact in sorted(promoted_candidates, key=lambda a: a.version):
            self.promote(artifact)

    def render_context(
        self,
        task_family: str | None = None,
        *,
        artifact: CandidateArtifact | None = None,
    ) -> str:
        """Render verified SkillRules and REM negative constraints as a prompt-ready block."""
        target = artifact if artifact is not None else self.get_active_artifact()
        if target is None or not target.skills:
            return ""

        skills = [
            skill
            for skill in target.skills
            if task_family is None or skill.task_family == task_family
        ]
        if not skills:
            return ""

        lines: list[str] = [f"# SomnaGuard Verified Memory (v{target.version})"]
        for skill in skills:
            lines.append(f"\n## [{skill.task_family}] {skill.title}")
            if skill.trigger_hints:
                lines.append(f"Triggers: {', '.join(skill.trigger_hints)}")
            lines.append(f"Procedure: {skill.procedure}")
            if skill.guardrails:
                lines.append("Guardrails:")
                for item in skill.guardrails:
                    lines.append(f"- {item}")
            if skill.negative_constraints:
                lines.append("Negative Constraints (REM Anti-Patterns):")
                for item in skill.negative_constraints:
                    lines.append(f"- {item}")
        return "\n".join(lines)


class OrthogonalLoRAConfig(BaseModel):
    """Configuration schema for Track B Orthogonal-LoRA weight consolidation (v0.2)."""

    base_model: str = "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit"
    runtime: Literal["mlx", "unsloth"] = "mlx"
    rank: int = Field(default=8, ge=1)
    alpha: float = Field(default=16.0, gt=0.0)
    orthogonality_lambda: float = Field(default=0.1, ge=0.0)
    dpo_beta: float = Field(default=0.1, gt=0.0)


class OrthogonalLoRABackend(ConsolidationBackend):
    """Track B weight-level consolidation stub (scheduled for v0.2)."""

    backend_name: str = "orthogonal_lora_v02_stub"

    def __init__(self, config: OrthogonalLoRAConfig | None = None) -> None:
        self.config = config or OrthogonalLoRAConfig()

    def consolidate_nrem(
        self,
        verified_episodes: Sequence[Episode],
        replay_episodes: Sequence[Episode],
        contrast_pairs: Sequence[ContrastPair],
        *,
        metadata: dict[str, Any] | None = None,
    ) -> CandidateArtifact:
        raise NotImplementedError("Track B (MLX/Unsloth O-LoRA) is scheduled for v0.2")

    def get_active_artifact(self) -> CandidateArtifact | None:
        raise NotImplementedError("Track B (MLX/Unsloth O-LoRA) is scheduled for v0.2")

    def promote(self, candidate: CandidateArtifact) -> CandidateArtifact:
        raise NotImplementedError("Track B (MLX/Unsloth O-LoRA) is scheduled for v0.2")

    def rollback(self, version: int | None = None) -> CandidateArtifact | None:
        raise NotImplementedError("Track B (MLX/Unsloth O-LoRA) is scheduled for v0.2")
