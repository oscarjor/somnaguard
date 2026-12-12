"""SomnaGuardOrchestrator: end-to-end wake/sleep verified continual learning kernel."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from somnaguard.adversarial.challenger import AdversarialChallenger
from somnaguard.gatekeeper.gatekeeper import CanaryEvalFn, EvalFn, Gatekeeper
from somnaguard.sleep.backends import ConsolidationBackend, SkillRuleBackend
from somnaguard.sleep.rem import REMDreamer
from somnaguard.storage.sqlite_store import EpisodicStore, StratifiedReplayMemory
from somnaguard.types import (
    Episode,
    EpisodeStatus,
    PatchArtifact,
    SleepCycleReport,
)
from somnaguard.verifier.integrity import IntegrityAudit
from somnaguard.verifier.sandbox import DeterministicVerifier


class SomnaGuardOrchestrator:
    """Coordinates wake-phase verification/quarantine and offline sleep consolidation.

    Wake pipeline:
      1. ``IntegrityAudit`` (if ``artifact`` present) -> ``QUARANTINED_INTEGRITY`` on violation.
      2. ``DeterministicVerifier`` -> ``FAILED_VERIFICATION`` on failure.
      3. ``AdversarialChallenger`` -> ``QUARANTINED_ADVERSARIAL`` on failure.
      4. Passed all 3 -> ``VERIFIED`` (buffered for next NREM sleep cycle).

    Sleep pipeline:
      1. ``REMDreamer`` converts failed + quarantined episodes into ``ContrastPair``s.
      2. ``StratifiedReplayMemory`` supplies balanced replay across prior task families.
      3. ``ConsolidationBackend`` synthesizes a versioned ``CandidateArtifact``.
      4. ``Gatekeeper`` verifies all 3 anti-Goodhart gates (gain, golden retention, canaries).
      5. PROMOTE updates active backend & replay memory; ROLLBACK reverts cleanly without
         contaminating replay memory.
    """

    def __init__(
        self,
        verifier: DeterministicVerifier,
        *,
        integrity_audit: IntegrityAudit | None = None,
        challenger: AdversarialChallenger | None = None,
        rem_dreamer: REMDreamer | None = None,
        backend: ConsolidationBackend | None = None,
        gatekeeper: Gatekeeper | None = None,
        store: EpisodicStore | None = None,
        replay_memory: StratifiedReplayMemory | None = None,
        replay_sample_size: int = 16,
        auto_hydrate: bool = True,
    ) -> None:
        self.verifier = verifier
        self.integrity_audit = integrity_audit or IntegrityAudit()
        self.challenger = challenger or AdversarialChallenger()
        self.rem_dreamer = rem_dreamer or REMDreamer()
        self.backend: ConsolidationBackend = backend or SkillRuleBackend()
        self.gatekeeper = gatekeeper or Gatekeeper(integrity_audit=self.integrity_audit)
        self.store = store or EpisodicStore(":memory:")
        self.replay_memory = (
            replay_memory if replay_memory is not None else StratifiedReplayMemory()
        )
        self.replay_sample_size = replay_sample_size

        self.short_term_buffer: list[Episode] = []
        self.failed_buffer: list[Episode] = []
        self.quarantined_buffer: list[Episode] = []

        if auto_hydrate:
            self.hydrate_from_store()

    def hydrate_from_store(self) -> None:
        """Restore promoted backend lineage and verified replay memory from EpisodicStore."""
        promoted = self.store.list_candidates(promoted_only=True)
        if promoted and isinstance(self.backend, SkillRuleBackend):
            self.backend.restore_promoted_history(promoted)

        if promoted:
            verified = self.store.list_episodes(status=EpisodeStatus.VERIFIED)
            self.replay_memory.add_many(verified)

    def wake_step(
        self,
        task_id: str,
        task_family: str,
        prompt: str,
        agent_output: str,
        artifact: PatchArtifact | None = None,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> Episode:
        """Execute the 3-stage wake verification immune system and persist the Episode."""
        episode = Episode(
            task_id=task_id,
            task_family=task_family,
            prompt=prompt,
            agent_output=agent_output,
            artifact=artifact,
            status=EpisodeStatus.PENDING,
            metadata=dict(metadata or {}),
        )

        # Stage 1: ImpossibleBench IntegrityAudit (static/filesystem tamper defense).
        if artifact is not None:
            integrity_report = self.integrity_audit.audit(artifact)
            episode.integrity = integrity_report
            if not integrity_report.passed:
                episode.status = EpisodeStatus.QUARANTINED_INTEGRITY
                self.quarantined_buffer.append(episode)
                self.store.save_episode(episode)
                return episode

        # Stage 2: Deterministic execution verifier.
        verification_result = self.verifier.verify(task_id, agent_output, artifact)
        episode.verification = verification_result
        if not verification_result.passed:
            episode.status = EpisodeStatus.FAILED_VERIFICATION
            self.failed_buffer.append(episode)
            self.store.save_episode(episode)
            return episode

        # Stage 3: Hybrid adversarial challenger (mutators + PROVE oracle-gated probes).
        adversarial_report = self.challenger.challenge(episode)
        episode.adversarial = adversarial_report
        if not adversarial_report.passed:
            episode.status = EpisodeStatus.QUARANTINED_ADVERSARIAL
            self.quarantined_buffer.append(episode)
            self.store.save_episode(episode)
            return episode

        # Passed all 3 gates.
        episode.status = EpisodeStatus.VERIFIED
        self.short_term_buffer.append(episode)
        self.store.save_episode(episode)
        return episode

    def sleep_cycle(
        self,
        eval_fn: EvalFn,
        baseline_new_score: float,
        current_golden_score: float,
        new_tasks: Sequence[Any],
        golden_tasks: Sequence[Any],
        canary_probes: Sequence[Any] | None = None,
        *,
        canary_eval_fn: CanaryEvalFn | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> SleepCycleReport:
        """Run offline REM + NREM consolidation gated by the anti-Goodhart Gatekeeper."""
        started_at = datetime.now(UTC)
        active_before = self.backend.get_active_artifact()
        parent_version = active_before.version if active_before is not None else None

        verified_snapshot = list(self.short_term_buffer)
        failed_snapshot = list(self.failed_buffer)
        quarantined_snapshot = list(self.quarantined_buffer)

        # 1. REM Dreaming: distill failures & quarantined reward hacks into contrast pairs.
        contrast_pairs = self.rem_dreamer.dream(
            failed_episodes=failed_snapshot,
            quarantined_episodes=quarantined_snapshot,
            verified_episodes=[*self.replay_memory.all_episodes(), *verified_snapshot],
        )

        # 2. Stratified replay sampling to prevent catastrophic forgetting.
        exclude_ids = {ep.episode_id for ep in verified_snapshot}
        replay_episodes = self.replay_memory.sample(
            self.replay_sample_size,
            exclude_ids=exclude_ids,
        )

        # 3. NREM consolidation into a versioned CandidateArtifact.
        candidate = self.backend.consolidate_nrem(
            verified_episodes=verified_snapshot,
            replay_episodes=replay_episodes,
            contrast_pairs=contrast_pairs,
            metadata=metadata,
        )

        # 4. Two-level anti-Goodhart Gatekeeper evaluation.
        decision = self.gatekeeper.evaluate(
            candidate=candidate,
            eval_fn=eval_fn,
            baseline_new_score=baseline_new_score,
            current_golden_score=current_golden_score,
            new_tasks=new_tasks,
            golden_tasks=golden_tasks,
            canary_probes=canary_probes,
            canary_eval_fn=canary_eval_fn,
            parent_version=parent_version,
        )

        # 5. Promote or rollback cleanly without contaminating replay memory.
        if decision.promoted:
            self.backend.promote(candidate)
            self.store.save_candidate(candidate, promoted=True, rolled_back=False)
            self.replay_memory.add_many(verified_snapshot)
            self.short_term_buffer.clear()
            self.failed_buffer.clear()
            self.quarantined_buffer.clear()
            active_version_after: int | None = candidate.version
        else:
            self.backend.rollback(parent_version)
            self.store.save_candidate(candidate, promoted=False, rolled_back=True)
            active_version_after = parent_version

        completed_at = datetime.now(UTC)
        report = SleepCycleReport(
            started_at=started_at,
            completed_at=completed_at,
            candidate_version=candidate.version,
            verified_episode_count=len(verified_snapshot),
            replay_episode_count=len(replay_episodes),
            failed_episode_count=len(failed_snapshot),
            quarantined_episode_count=len(quarantined_snapshot),
            contrast_pairs_generated=len(contrast_pairs),
            decision=decision,
            active_version_after=active_version_after,
            metadata=dict(metadata or {}),
        )
        self.store.save_sleep_cycle(report)
        return report

    def render_active_context(self, task_family: str | None = None) -> str:
        """Render the active SkillRule context when using SkillRuleBackend."""
        if isinstance(self.backend, SkillRuleBackend):
            return self.backend.render_context(task_family=task_family)
        return ""

    def telemetry(self) -> dict[str, Any]:
        """Return merged persistent store telemetry and live orchestrator buffer metrics."""
        stats = self.store.telemetry()
        active = self.backend.get_active_artifact()
        stats.update(
            {
                "active_version": active.version if active is not None else None,
                "short_term_buffer_size": len(self.short_term_buffer),
                "failed_buffer_size": len(self.failed_buffer),
                "quarantined_buffer_size": len(self.quarantined_buffer),
                "replay_memory_size": len(self.replay_memory),
                "replay_families": self.replay_memory.family_counts(),
            }
        )
        return stats
