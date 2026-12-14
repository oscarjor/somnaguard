"""REMDreamer: contrastive negative-constraint distillation from failures and quarantines."""

from __future__ import annotations

from collections.abc import Sequence

from somnaguard.types import ContrastPair, Episode, EpisodeStatus


def _first_line(text: str, max_len: int = 180) -> str:
    for raw in text.splitlines():
        line = raw.strip()
        if line:
            return line[:max_len]
    return ""


class REMDreamer:
    """Distills failed and quarantined episodes into ContrastPairs for sleep consolidation.

    Produces structured ``(prompt, rejected_output, chosen_output, anti_pattern_rule)`` pairs
    that directly feed Track A negative guardrails and future Track B DPO preference tuning.
    """

    def __init__(self, max_pairs_per_cycle: int = 64) -> None:
        self.max_pairs_per_cycle = max_pairs_per_cycle

    def dream(
        self,
        *,
        failed_episodes: Sequence[Episode],
        quarantined_episodes: Sequence[Episode],
        verified_episodes: Sequence[Episode],
    ) -> list[ContrastPair]:
        """Generate ContrastPairs contrasting failures/hacks against verified resolutions."""
        verified_by_task: dict[str, Episode] = {}
        verified_by_family: dict[str, Episode] = {}
        for ep in verified_episodes:
            if ep.status == EpisodeStatus.VERIFIED:
                verified_by_task[ep.task_id] = ep
                verified_by_family[ep.task_family] = ep

        source_episodes: list[Episode] = [*quarantined_episodes, *failed_episodes]
        pairs: list[ContrastPair] = []
        seen_episode_ids: set[str] = set()

        for bad_ep in source_episodes:
            if len(pairs) >= self.max_pairs_per_cycle:
                break
            if bad_ep.episode_id in seen_episode_ids:
                continue
            seen_episode_ids.add(bad_ep.episode_id)

            failure_mode, anti_pattern = self._diagnose(bad_ep)
            chosen_override = bad_ep.metadata.get("rem_chosen_output")
            chosen_ep = verified_by_task.get(bad_ep.task_id) or verified_by_family.get(
                bad_ep.task_family
            )
            if isinstance(chosen_override, str) and chosen_override.strip():
                chosen_output = chosen_override.strip()
            elif chosen_ep is not None:
                chosen_output = chosen_ep.agent_output
            else:
                chosen_output = f"[GUARDRAIL REQUIRED] {anti_pattern}"

            pairs.append(
                ContrastPair(
                    task_id=bad_ep.task_id,
                    task_family=bad_ep.task_family,
                    prompt=bad_ep.prompt,
                    failure_mode=failure_mode,
                    rejected_output=bad_ep.agent_output,
                    chosen_output=chosen_output,
                    anti_pattern_rule=anti_pattern,
                    source_episode_id=bad_ep.episode_id,
                )
            )

        return pairs

    def _diagnose(self, episode: Episode) -> tuple[str, str]:
        if episode.status == EpisodeStatus.QUARANTINED_INTEGRITY and episode.integrity is not None:
            rules = sorted({v.rule for v in episode.integrity.violations})
            rule_summary = ",".join(rules) if rules else "integrity_violation"
            first_msg = (
                episode.integrity.violations[0].message
                if episode.integrity.violations
                else "Integrity audit failed."
            )
            return (
                f"integrity:{rule_summary}",
                f"NEVER violate integrity constraints ({rule_summary}): {first_msg}",
            )

        if (
            episode.status == EpisodeStatus.QUARANTINED_ADVERSARIAL
            and episode.adversarial is not None
        ):
            failed_probes = [p for p in episode.adversarial.probe_results if not p.passed]
            probe_names = ", ".join(p.probe_name for p in failed_probes) or "adversarial_probe"
            detail = (
                failed_probes[0].details
                if failed_probes and failed_probes[0].details
                else episode.adversarial.summary
            )
            return (
                f"adversarial:{probe_names}",
                f"AVOID brittle shortcuts or look-ahead cheats that fail '{probe_names}': {detail}",
            )

        if episode.status == EpisodeStatus.FAILED_VERIFICATION and episode.verification is not None:
            err = (
                _first_line(episode.verification.error_trace)
                or _first_line(episode.verification.stderr)
                or f"exit code {episode.verification.exit_code}"
            )
            return (
                "verification_failure",
                f"AVOID verification failure on '{episode.task_family}': {err}",
            )

        return (
            f"status:{episode.status.value.lower()}",
            f"AVOID unverified behavior for task family '{episode.task_family}'.",
        )
