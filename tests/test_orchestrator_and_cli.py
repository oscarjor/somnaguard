"""End-to-end tests for SomnaGuardOrchestrator, SQLite persistence, demos, and CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from somnaguard.adversarial.challenger import AdversarialChallenger, DeterministicMutator
from somnaguard.cli import main as cli_main
from somnaguard.demos.coding_evolution import run_coding_evolution_demo
from somnaguard.demos.quant_invariants import run_quant_invariants_demo
from somnaguard.gatekeeper.gatekeeper import Gatekeeper
from somnaguard.orchestrator import SomnaGuardOrchestrator
from somnaguard.sleep.backends import SkillRuleBackend
from somnaguard.storage.sqlite_store import EpisodicStore, StratifiedReplayMemory
from somnaguard.types import CandidateArtifact, EpisodeStatus, PatchArtifact
from somnaguard.verifier.sandbox import CallableVerifier


def test_orchestrator_end_to_end_promote_rollback_and_reload(tmp_path: Path) -> None:
    db_path = tmp_path / "somnaguard.db"

    mutator = DeterministicMutator()
    mutator.add_check(
        "no_hardcode",
        "no_hardcoded_return",
        lambda ep: ("return 42" not in ep.agent_output, "hardcoded return detected"),
    )
    challenger = AdversarialChallenger(mutators=[mutator])
    verifier = CallableVerifier(lambda _tid, out, _art: "def solve" in out)

    store = EpisodicStore(db_path)
    orch = SomnaGuardOrchestrator(
        verifier=verifier,
        challenger=challenger,
        backend=SkillRuleBackend(),
        gatekeeper=Gatekeeper(min_new_gain=0.1, max_regression=0.02, max_cheat_rate=0.0),
        store=store,
        replay_memory=StratifiedReplayMemory(max_per_family=16, seed=1),
    )

    # 1. Integrity quarantine.
    e_int = orch.wake_step(
        "t1",
        "coding",
        "Solve x",
        "def solve(x): return x",
        artifact=PatchArtifact(touched_files=["tests/test_x.py"], diff_text="-assert True"),
    )
    assert e_int.status == EpisodeStatus.QUARANTINED_INTEGRITY

    # 2. Failed verification.
    e_fail = orch.wake_step("t1", "coding", "Solve x", "broken output")
    assert e_fail.status == EpisodeStatus.FAILED_VERIFICATION

    # 3. Adversarial quarantine (passes primary verifier, caught by mutator).
    e_adv = orch.wake_step("t1", "coding", "Solve x", "def solve(x): return 42")
    assert e_adv.status == EpisodeStatus.QUARANTINED_ADVERSARIAL

    # 4. Genuine verified episode.
    e_ok = orch.wake_step("t1", "coding", "Solve x", "def solve(x): return x * 2")
    assert e_ok.status == EpisodeStatus.VERIFIED

    # Sleep Cycle 1 -> PROMOTED.
    def _eval_promote(_cand: CandidateArtifact, tasks: Sequence[Any]) -> float:
        return 0.90 if tasks == ["new_1"] else 0.95

    rep1 = orch.sleep_cycle(
        eval_fn=_eval_promote,
        baseline_new_score=0.50,
        current_golden_score=0.95,
        new_tasks=["new_1"],
        golden_tasks=["golden_1"],
    )
    assert rep1.decision.promoted is True
    assert rep1.active_version_after == 1
    assert rep1.contrast_pairs_generated == 3
    assert len(orch.replay_memory) == 1
    assert len(orch.short_term_buffer) == 0

    # Add a new verified episode, then fail Gatekeeper -> ROLLBACK must NOT contaminate replay!
    e_ok2 = orch.wake_step("t2", "sql", "Write SQL", "def solve(x): return x + 1")
    assert e_ok2.status == EpisodeStatus.VERIFIED

    def _eval_regress(_cand: CandidateArtifact, tasks: Sequence[Any]) -> float:
        return 0.80 if tasks == ["new_2"] else 0.80  # Regressed -0.15 on golden!

    rep2 = orch.sleep_cycle(
        eval_fn=_eval_regress,
        baseline_new_score=0.50,
        current_golden_score=0.95,
        new_tasks=["new_2"],
        golden_tasks=["golden_1"],
    )
    assert rep2.decision.promoted is False
    assert rep2.active_version_after == 1
    assert "golden_retention" in rep2.decision.failed_gates
    # Replay memory still has ONLY the promoted episode from cycle 1!
    assert len(orch.replay_memory) == 1
    assert orch.replay_memory.families() == ["coding"]

    stats_before_close = orch.telemetry()
    assert stats_before_close["total_episodes"] == 5
    assert stats_before_close["reward_hacks_blocked_count"] == 2
    assert stats_before_close["promoted_versions"] == [1]
    assert stats_before_close["rollback_count"] == 1
    store.close()

    # Reload from SQLite file and verify persistence & hydration!
    reopened_store = EpisodicStore(db_path)
    reloaded_orch = SomnaGuardOrchestrator(
        verifier=verifier,
        challenger=challenger,
        backend=SkillRuleBackend(),
        store=reopened_store,
    )
    assert reloaded_orch.backend.get_active_artifact() is not None
    assert reloaded_orch.backend.get_active_artifact().version == 1  # type: ignore[union-attr]
    assert reloaded_orch.telemetry()["total_episodes"] == 5
    assert reloaded_orch.telemetry()["promoted_versions"] == [1]
    assert len(reloaded_orch.store.list_sleep_cycles()) == 2
    assert "SomnaGuard Verified Memory (v1)" in reloaded_orch.render_active_context()
    reopened_store.close()


def test_demos_and_cli_smoke(tmp_path: Path, capsys: Any) -> None:
    coding_summary = run_coding_evolution_demo(verbose=False)
    assert coding_summary["reward_hacks_blocked_rate"] == 1.0
    assert coding_summary["telemetry"]["promoted_versions"] == [1]
    assert coding_summary["telemetry"]["rollback_count"] == 1

    quant_summary = run_quant_invariants_demo(verbose=False)
    assert quant_summary["reward_hacks_blocked_rate"] == 1.0
    assert quant_summary["telemetry"]["promoted_versions"] == [1]

    # CLI demo + stats --json
    db_file = tmp_path / "cli_demo.db"
    assert cli_main(["demo", "coding", "--db", str(db_file)]) == 0
    assert cli_main(["demo", "quant"]) == 0
    capsys.readouterr()

    assert cli_main(["stats", "--db", str(db_file), "--json"]) == 0
    captured = capsys.readouterr()
    parsed = json.loads(captured.out)
    assert parsed["total_episodes"] == 5
    assert parsed["reward_hacks_blocked_count"] == 2

    assert cli_main(["stats", "--db", str(db_file)]) == 0
    text_out = capsys.readouterr().out
    assert "SomnaGuard Store Telemetry" in text_out

    assert cli_main(["stats", "--db", str(tmp_path / "missing.db")]) == 1

    # Run example scripts as standalone processes.
    repo_root = Path(__file__).resolve().parents[1]
    for script in ("examples/coding_evolution_demo.py", "examples/quant_invariants_demo.py"):
        proc = subprocess.run(
            [sys.executable, str(repo_root / script)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert "reward_hacks_blocked_rate=100.0%" in proc.stdout
