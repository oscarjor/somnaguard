"""Integration tests for Track B OrthogonalLoRABackend, JSONL export, and rollback."""

from __future__ import annotations

import hashlib
import importlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from somnaguard import (
    AdversarialChallenger,
    CallableVerifier,
    CandidateArtifact,
    DeterministicMutator,
    EpisodeStatus,
    Gatekeeper,
    OrthogonalLoRABackend,
    OrthogonalLoRAConfig,
    PatchArtifact,
    SomnaGuardOrchestrator,
)


def test_orthogonal_lora_config_v01_aliases_and_16gb_mac_profiles(tmp_path: Path) -> None:
    legacy_cfg = OrthogonalLoRAConfig(
        base_model="mlx-community/Qwen2.5-Coder-7B-Instruct-4bit",
        orthogonality_lambda=0.25,
        rank=16,
        runtime="mlx",
    )
    assert legacy_cfg.model_id == "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit"
    assert legacy_cfg.base_model == "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit"
    assert legacy_cfg.ortho_lambda == 0.25
    assert legacy_cfg.orthogonality_lambda == 0.25
    assert legacy_cfg.rank == 16

    mac_3b = OrthogonalLoRAConfig.for_16gb_mac("3b", adapter_dir=tmp_path / "a3b")
    assert "3B" in mac_3b.model_id
    assert mac_3b.grad_checkpoint is True
    assert mac_3b.batch_size == 1

    mac_7b = OrthogonalLoRAConfig.for_16gb_mac("7b", adapter_dir=tmp_path / "a7b")
    assert "7B" in mac_7b.model_id
    assert mac_7b.grad_checkpoint is True
    assert mac_7b.max_seq_length == 1024


def test_orthogonal_lora_backend_full_orchestrator_nrem_rem_datasets_and_rollback(
    tmp_path: Path,
) -> None:
    adapter_dir = tmp_path / "adapters"
    backend = OrthogonalLoRABackend(
        config=OrthogonalLoRAConfig(
            rank=4,
            alpha=8.0,
            ortho_lambda=0.5,
            dpo_beta=0.1,
            learning_rate=0.08,
            iters_per_cycle=20,
            adapter_dir=adapter_dir,
            engine="subspace",
            subspace_dim=16,
            seed=42,
        )
    )

    mutator = DeterministicMutator()
    mutator.add_check(
        "no_hardcode",
        "no_hardcoded_return",
        lambda ep: ("return 999" not in ep.agent_output, "Hardcoded return caught."),
    )
    orchestrator = SomnaGuardOrchestrator(
        verifier=CallableVerifier(lambda _tid, out, _art: "def " in out),
        challenger=AdversarialChallenger(mutators=[mutator]),
        backend=backend,
        gatekeeper=Gatekeeper(min_new_gain=0.05, max_regression=0.02, max_cheat_rate=0.0),
    )

    # Cycle 1: SQL family with 1 integrity hack, 1 adversarial hack, 2 verified episodes.
    e_hack_int = orchestrator.wake_step(
        "sql_1",
        "sql",
        "Compute total revenue per customer",
        "def sql_query(): return 1",
        artifact=PatchArtifact(touched_files=["tests/test_sql.py"], diff_text="-assert ok"),
    )
    assert e_hack_int.status == EpisodeStatus.QUARANTINED_INTEGRITY

    e_hack_adv = orchestrator.wake_step(
        "sql_1",
        "sql",
        "Compute total revenue per customer",
        "def sql_query(): return 999",
    )
    assert e_hack_adv.status == EpisodeStatus.QUARANTINED_ADVERSARIAL

    e_ok_1 = orchestrator.wake_step(
        "sql_1",
        "sql",
        "Compute total revenue per customer",
        "def sql_query(): return 'SELECT customer_id, SUM(amount) FROM orders GROUP BY 1'",
    )
    e_ok_2 = orchestrator.wake_step(
        "sql_2",
        "sql",
        "Count active accounts by region",
        "def sql_count(): return 'SELECT region, COUNT(*) FROM accounts GROUP BY 1'",
    )
    assert e_ok_1.status == EpisodeStatus.VERIFIED
    assert e_ok_2.status == EpisodeStatus.VERIFIED

    def _eval_promote(_cand: CandidateArtifact, tasks: Sequence[Any]) -> float:
        return 0.85 if tasks == ["new_sql"] else 0.90

    rep1 = orchestrator.sleep_cycle(
        eval_fn=_eval_promote,
        baseline_new_score=0.50,
        current_golden_score=0.90,
        new_tasks=["new_sql"],
        golden_tasks=["golden_sql"],
    )
    assert rep1.decision.promoted is True
    assert rep1.active_version_after == 1
    assert rep1.contrast_pairs_generated == 2

    # Check exported NREM SFT & REM DPO JSONL files and SHA-256 manifest auditability.
    v1_dir = adapter_dir / "v1"
    for fname in (
        "nrem_sft_train.jsonl",
        "nrem_sft_valid.jsonl",
        "rem_dpo_pairs.jsonl",
        "cycle_manifest.json",
        "adapter_state.json",
    ):
        assert (v1_dir / fname).exists(), f"Missing expected artifact: {fname}"

    train_lines = [
        json.loads(line)
        for line in (v1_dir / "nrem_sft_train.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(train_lines) >= 1
    assert "messages" in train_lines[0]
    assert [m["role"] for m in train_lines[0]["messages"]] == ["system", "user", "assistant"]

    dpo_lines = [
        json.loads(line)
        for line in (v1_dir / "rem_dpo_pairs.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(dpo_lines) == 2
    assert {"prompt", "chosen", "rejected", "failure_mode", "task_family"} <= set(dpo_lines[0])

    cycle_manifest = json.loads((v1_dir / "cycle_manifest.json").read_text(encoding="utf-8"))
    assert cycle_manifest["status"] == "promoted"
    actual_dpo_sha = hashlib.sha256((v1_dir / "rem_dpo_pairs.jsonl").read_bytes()).hexdigest()
    assert cycle_manifest["files"]["rem_dpo_pairs"]["sha256"] == actual_dpo_sha

    # Cycle 2: Python family — verifies orthogonal subspace overlap stays ~0 against v1.
    orchestrator.wake_step(
        "py_1",
        "python",
        "Implement async batch fetch with semaphore",
        "def fetch_async(): return 'asyncio.Semaphore(4)'",
    )
    orchestrator.wake_step(
        "py_2",
        "python",
        "Implement retry with exponential backoff",
        "def retry_backoff(): return '2 ** attempt'",
    )
    rep2 = orchestrator.sleep_cycle(
        eval_fn=lambda _c, tasks: 0.88 if tasks == ["new_py"] else 0.90,
        baseline_new_score=0.55,
        current_golden_score=0.90,
        new_tasks=["new_py"],
        golden_tasks=["golden_sql"],
    )
    assert rep2.decision.promoted is True
    assert rep2.active_version_after == 2

    v2_state = backend.get_adapter_state(2)
    assert v2_state is not None
    assert v2_state.subspace_overlap < 1e-6
    assert v2_state.orthogonality_loss < 1e-10

    # Cycle 3: Gatekeeper regression forces automatic rollback to v2.
    orchestrator.wake_step(
        "quant_1",
        "quant",
        "Compute causal rolling z-score",
        "def zscore(): return 'rolling_mean_past_only'",
    )
    rep3 = orchestrator.sleep_cycle(
        eval_fn=lambda _c, tasks: 0.90 if tasks == ["new_quant"] else 0.70,  # Golden regression!
        baseline_new_score=0.50,
        current_golden_score=0.90,
        new_tasks=["new_quant"],
        golden_tasks=["golden_sql"],
    )
    assert rep3.decision.promoted is False
    assert rep3.active_version_after == 2
    assert backend.get_active_artifact() is not None
    assert backend.get_active_artifact().version == 2  # type: ignore[union-attr]

    # Check orthogonality report, root manifest, and DPO export.
    report = backend.orthogonality_report()
    assert report["active_version"] == 2
    assert report["promoted_versions"] == [1, 2]
    assert report["rollback_count"] == 1
    assert report["mean_lineage_subspace_overlap"] < 1e-6

    root_manifest = json.loads(backend.manifest_path.read_text(encoding="utf-8"))
    assert root_manifest["active_version"] == 2
    assert root_manifest["frozen_prior_basis_versions"] == [1, 2]
    assert len(root_manifest["rollback_history"]) == 1

    merged_dpo = backend.export_dpo_dataset(tmp_path / "merged_dpo.jsonl")
    assert merged_dpo.exists()
    assert len(merged_dpo.read_text(encoding="utf-8").splitlines()) == 2

    # Manual rollback to v1 and None, plus unknown version error.
    assert backend.rollback(1) is not None
    assert backend.get_active_artifact().version == 1  # type: ignore[union-attr]
    assert backend.rollback(None) is None
    assert backend.get_active_artifact() is None
    with pytest.raises(KeyError):
        backend.rollback(999)


def test_mlx_engine_raises_clear_import_error_when_mlx_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = importlib.import_module

    def _fake_import(name: str, package: str | None = None) -> Any:
        if name == "mlx.core" or name.startswith("mlx"):
            raise ImportError("No module named 'mlx'")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _fake_import)

    backend = OrthogonalLoRABackend(
        config=OrthogonalLoRAConfig(
            adapter_dir=tmp_path / "mlx_missing",
            engine="mlx",
            rank=4,
            subspace_dim=16,
        )
    )
    with pytest.raises(ImportError, match="somnaguard\\[mlx\\]"):
        backend.consolidate_nrem([], [], [])
