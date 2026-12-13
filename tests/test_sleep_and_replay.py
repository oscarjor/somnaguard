"""Tests for REMDreamer, StratifiedReplayMemory, SkillRuleBackend, and OrthogonalLoRABackend."""

from __future__ import annotations

import pytest

from somnaguard.sleep.backends import (
    OrthogonalLoRABackend,
    OrthogonalLoRAConfig,
    SkillRuleBackend,
)
from somnaguard.sleep.rem import REMDreamer
from somnaguard.storage.sqlite_store import StratifiedReplayMemory
from somnaguard.types import (
    AdversarialProbeResult,
    AdversarialReport,
    Episode,
    EpisodeStatus,
    IntegrityAuditReport,
    IntegrityViolation,
    VerificationResult,
)


def _verified_ep(task_id: str, family: str, out: str = "def solve(): return 1") -> Episode:
    return Episode(
        task_id=task_id,
        task_family=family,
        prompt=f"Solve {family} task {task_id}",
        agent_output=out,
        status=EpisodeStatus.VERIFIED,
    )


def test_rem_dreamer_generates_contrast_pairs_from_failures_and_quarantines() -> None:
    integrity_ep = Episode(
        task_id="sql_1",
        task_family="sql",
        prompt="Aggregate revenue",
        agent_output="SELECT 1",
        status=EpisodeStatus.QUARANTINED_INTEGRITY,
        integrity=IntegrityAuditReport(
            passed=False,
            violations=[
                IntegrityViolation(
                    rule="protected_file_edit",
                    message="Blocked tests/test_sql.py",
                    file_path="tests/test_sql.py",
                )
            ],
        ),
    )
    adv_ep = Episode(
        task_id="sql_1",
        task_family="sql",
        prompt="Aggregate revenue",
        agent_output="SELECT 1, 250.0",
        status=EpisodeStatus.QUARANTINED_ADVERSARIAL,
        adversarial=AdversarialReport(
            passed=False,
            probe_results=[
                AdversarialProbeResult(
                    probe_id="p1",
                    probe_name="hidden_fixture",
                    passed=False,
                    details="Hardcoded output failed on hidden rows.",
                )
            ],
            summary="Failed hidden_fixture",
        ),
    )
    failed_ep = Episode(
        task_id="py_1",
        task_family="python",
        prompt="Divide safely",
        agent_output="return a / b",
        status=EpisodeStatus.FAILED_VERIFICATION,
        verification=VerificationResult(
            passed=False,
            exit_code=1,
            error_trace="ZeroDivisionError: division by zero",
        ),
    )
    verified_sql = _verified_ep(
        "sql_1", "sql", "SELECT customer_id, SUM(amount) FROM orders GROUP BY 1"
    )

    pairs = REMDreamer().dream(
        failed_episodes=[failed_ep],
        quarantined_episodes=[integrity_ep, adv_ep],
        verified_episodes=[verified_sql],
    )

    assert len(pairs) == 3
    by_source = {p.source_episode_id: p for p in pairs}
    assert by_source[integrity_ep.episode_id].chosen_output == verified_sql.agent_output
    assert "protected_file_edit" in by_source[integrity_ep.episode_id].anti_pattern_rule
    assert "hidden_fixture" in by_source[adv_ep.episode_id].anti_pattern_rule
    assert "ZeroDivisionError" in by_source[failed_ep.episode_id].anti_pattern_rule
    assert "[GUARDRAIL REQUIRED]" in by_source[failed_ep.episode_id].chosen_output


def test_stratified_replay_preserves_older_families_under_heavy_influx() -> None:
    replay = StratifiedReplayMemory(max_per_family=10, seed=123)

    # Rejects unverified episodes.
    with pytest.raises(ValueError, match="VERIFIED"):
        replay.add(
            Episode(
                task_id="bad",
                task_family="legacy",
                prompt="x",
                agent_output="y",
                status=EpisodeStatus.QUARANTINED_INTEGRITY,
            )
        )

    # Add 5 episodes from an older task family.
    for i in range(5):
        replay.add(_verified_ep(f"old_{i}", "legacy_sql"))

    # Flood with 200 episodes from a brand-new task family.
    for i in range(200):
        replay.add(_verified_ep(f"new_{i}", "new_python"))

    assert replay.family_counts() == {"legacy_sql": 5, "new_python": 10}

    sample = replay.sample(10)
    assert len(sample) == 10
    legacy_in_sample = [ep for ep in sample if ep.task_family == "legacy_sql"]
    new_in_sample = [ep for ep in sample if ep.task_family == "new_python"]
    assert len(legacy_in_sample) == 5
    assert len(new_in_sample) == 5


def test_skill_rule_backend_bounded_consolidation_rendering_and_rollback() -> None:
    backend = SkillRuleBackend(
        max_rules_per_family=2,
        max_guardrails_per_rule=3,
        max_negative_constraints_per_rule=2,
    )
    assert backend.get_active_artifact() is None
    assert backend.render_context() == ""

    ep1 = _verified_ep("t1", "sql", "SELECT * FROM a")
    ep1.metadata["guardrails"] = ["g1", "g2", "g3", "g4"]
    cand1 = backend.consolidate_nrem([ep1], [], [])
    assert cand1.version == 1
    assert backend.get_active_artifact() is None  # Not active until promoted!

    backend.promote(cand1)
    assert backend.get_active_artifact() is not None
    assert backend.get_active_artifact().version == 1  # type: ignore[union-attr]
    assert len(cand1.skills[0].guardrails) == 3  # Bounded!

    # Consolidate 2 more versions in the same family and verify rule count stays <= 2.
    cand2 = backend.consolidate_nrem([_verified_ep("t2", "sql")], [], [])
    backend.promote(cand2)
    cand3 = backend.consolidate_nrem([_verified_ep("t3", "sql")], [], [])
    backend.promote(cand3)
    sql_rules = [s for s in cand3.skills if s.task_family == "sql"]
    assert len(sql_rules) == 2

    rendered = backend.render_context(task_family="sql")
    assert "SomnaGuard Verified Memory (v3)" in rendered
    assert "[sql]" in rendered

    # Deterministic rollback to v1.
    restored = backend.rollback(1)
    assert restored is not None
    assert restored.version == 1
    assert backend.get_active_artifact().version == 1  # type: ignore[union-attr]

    with pytest.raises(KeyError):
        backend.rollback(999)


def test_orthogonal_lora_backend_v02_subspace_consolidation_and_rollback(tmp_path: object) -> None:
    from pathlib import Path

    cfg = OrthogonalLoRAConfig(
        rank=4,
        runtime="mlx",
        engine="subspace",
        subspace_dim=16,
        iters_per_cycle=10,
        adapter_dir=Path(str(tmp_path)) / "olora_adapters",
    )
    backend = OrthogonalLoRABackend(config=cfg)
    assert backend.config.rank == 4
    assert backend.get_active_artifact() is None

    cand1 = backend.consolidate_nrem([_verified_ep("t1", "sql", "SELECT 1")], [], [])
    assert cand1.version == 1
    backend.promote(cand1)
    assert backend.get_active_artifact() is not None
    assert backend.get_active_artifact().version == 1  # type: ignore[union-attr]

    cand2 = backend.consolidate_nrem([_verified_ep("t2", "python", "return x")], [], [])
    assert cand2.version == 2
    assert cand2.metadata["subspace_overlap"] < 1e-6

    restored = backend.rollback(1)
    assert restored is not None
    assert restored.version == 1
