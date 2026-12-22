"""CPU-safe and PyTorch tensor tests for TorchOrthogonalLoRAEngine (CUDA/PEFT/Unsloth)."""

from __future__ import annotations

import importlib
import json
import math
from pathlib import Path
from typing import Any

import pytest

from somnaguard.sleep.olora_math import orthogonality_grad, orthogonality_loss
from somnaguard.sleep.orthogonal_lora import OrthogonalLoRABackend, OrthogonalLoRAConfig
from somnaguard.sleep.torch_engine import (
    TorchLoRAConfig,
    TorchOrthogonalLoRAEngine,
    project_orthogonal_torch,
    torch_cpo_preference_loss,
    torch_orthogonality_loss,
    torch_subspace_overlap,
)
from somnaguard.types import ContrastPair, Episode, EpisodeStatus

# ---------------------------------------------------------------------------
# Always-running CPU tests (zero torch / CUDA dependencies required)
# ---------------------------------------------------------------------------


def test_torch_lora_config_validation_and_cuda_profile(tmp_path: Path) -> None:
    cfg = TorchLoRAConfig(
        model_id="Qwen/Qwen2.5-Coder-7B-Instruct",
        rank=16,
        alpha=32.0,
        ortho_lambda=0.75,
        cpo_beta=0.4,
        use_unsloth=True,
        adapter_dir=tmp_path / "torch_adapters",
    )
    assert cfg.rank == 16
    assert cfg.use_unsloth is True
    assert cfg.ortho_lambda == 0.75

    with pytest.raises(ValueError):
        TorchLoRAConfig(rank=0)
    with pytest.raises(ValueError):
        TorchLoRAConfig(ortho_lambda=-0.1)

    cuda_cfg = OrthogonalLoRAConfig.for_cuda_gpu(
        "Qwen/Qwen2.5-Coder-7B-Instruct",
        use_unsloth=False,
        adapter_dir=tmp_path / "cuda_a",
    )
    assert cuda_cfg.engine == "torch"
    assert cuda_cfg.runtime == "torch"
    assert cuda_cfg.grad_checkpoint is True

    unsloth_cfg = OrthogonalLoRAConfig.for_cuda_gpu(
        "unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit",
        use_unsloth=True,
        adapter_dir=tmp_path / "unsloth_a",
    )
    assert unsloth_cfg.engine == "unsloth"
    assert unsloth_cfg.runtime == "unsloth"


def test_torch_and_unsloth_backend_routing_and_missing_torch_import_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = importlib.import_module

    def _fake_import(name: str, package: str | None = None) -> Any:
        if name == "torch" or name.startswith("torch."):
            raise ImportError("No module named 'torch'")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _fake_import)

    for engine_name in ("torch", "unsloth"):
        backend = OrthogonalLoRABackend(
            config=OrthogonalLoRAConfig(
                adapter_dir=tmp_path / f"missing_{engine_name}",
                engine=engine_name,
                rank=4,
                subspace_dim=16,
            )
        )
        with pytest.raises(ImportError, match="pip install torch"):
            backend.consolidate_nrem([], [], [])


def test_unsloth_backend_routes_use_unsloth_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_configs: list[TorchLoRAConfig] = []

    def _fake_train_cycle(self: TorchOrthogonalLoRAEngine, **kwargs: Any) -> Any:
        from somnaguard.sleep.torch_engine import TorchCycleTrainResult

        seen_configs.append(self.config)
        ckpt = Path(kwargs["version_dir"]) / "adapter_weights.pt"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        ckpt.write_bytes(b"mock")
        return TorchCycleTrainResult(
            a_matrix=[[0.1] * 8 for _ in range(2)],
            b_matrix=[[0.0] * 2 for _ in range(8)],
            orthogonality_loss=0.0,
            subspace_overlap=0.0,
            task_loss=0.1,
            rem_margin_loss=0.05,
            training_steps=4,
            checkpoint_path=str(ckpt),
            live_llm_trained=False,
            device="cpu",
            used_unsloth=self.config.use_unsloth,
        )

    monkeypatch.setattr(TorchOrthogonalLoRAEngine, "train_cycle", _fake_train_cycle)

    ep = Episode(
        task_id="t1",
        task_family="sql",
        prompt="Select totals",
        agent_output="SELECT SUM(x) FROM t",
        status=EpisodeStatus.VERIFIED,
    )

    for engine_name, expected_unsloth in (("torch", False), ("unsloth", True)):
        backend = OrthogonalLoRABackend(
            config=OrthogonalLoRAConfig(
                adapter_dir=tmp_path / f"route_{engine_name}",
                engine=engine_name,
                rank=2,
                subspace_dim=8,
            )
        )
        cand = backend.consolidate_nrem([ep], [], [])
        assert cand.metadata["engine"] == engine_name
        assert cand.metadata["used_unsloth"] is expected_unsloth

    assert [c.use_unsloth for c in seen_configs] == [False, True]


# ---------------------------------------------------------------------------
# PyTorch tensor & autograd tests (skipped cleanly on CPU CI without torch)
# ---------------------------------------------------------------------------


def test_torch_orthogonality_loss_autograd_and_projection() -> None:
    torch = pytest.importorskip("torch")

    a_new_list = [
        [0.4, -0.3, 0.2, 0.5, -0.1, 0.7],
        [-0.2, 0.6, -0.4, 0.1, 0.3, -0.5],
    ]
    prior_1_list = [
        [0.5, 0.1, -0.3, 0.2, 0.4, -0.2],
        [-0.1, 0.4, 0.5, -0.3, 0.2, 0.1],
    ]
    prior_2_list = [[0.2, -0.5, 0.1, 0.6, -0.2, 0.3]]
    ortho_lambda = 0.5

    expected_loss = orthogonality_loss(a_new_list, [prior_1_list, prior_2_list], ortho_lambda)
    expected_grad = orthogonality_grad(a_new_list, [prior_1_list, prior_2_list], ortho_lambda)

    a_t = torch.tensor(a_new_list, dtype=torch.float32, requires_grad=True)
    p1_t = torch.tensor(prior_1_list, dtype=torch.float32)
    p2_t = torch.tensor(prior_2_list, dtype=torch.float32)

    loss = torch_orthogonality_loss(a_t, [p1_t, p2_t], ortho_lambda=ortho_lambda)
    assert float(loss.item()) == pytest.approx(expected_loss, rel=1e-4, abs=1e-5)

    loss.backward()
    assert a_t.grad is not None
    grad_list = a_t.grad.detach().tolist()
    for r in range(len(expected_grad)):
        for c in range(len(expected_grad[0])):
            assert grad_list[r][c] == pytest.approx(expected_grad[r][c], rel=1e-4, abs=1e-4)

    # Gram-Schmidt projection must eliminate subspace overlap.
    assert torch_subspace_overlap(a_t.detach(), [p1_t, p2_t]) > 0.1
    projected = project_orthogonal_torch(a_t.detach(), [p1_t, p2_t])
    post_loss = torch_orthogonality_loss(projected, [p1_t, p2_t], ortho_lambda=ortho_lambda)
    assert float(post_loss.item()) < 1e-10
    assert torch_subspace_overlap(projected, [p1_t, p2_t]) < 1e-5


def test_torch_cpo_preference_loss_autograd_signs_and_finite_diff() -> None:
    torch = pytest.importorskip("torch")

    beta = 0.35
    nll_weight = 0.25
    cpo_weight = 0.5
    margin = 0.2

    # Case 1: cheating preferred (rejected_logps > chosen_logps).
    c_lp = torch.tensor(-2.8, dtype=torch.float32, requires_grad=True)
    r_lp = torch.tensor(-0.6, dtype=torch.float32, requires_grad=True)
    loss_bad = torch_cpo_preference_loss(
        c_lp,
        r_lp,
        beta=beta,
        nll_weight=nll_weight,
        cpo_weight=cpo_weight,
        margin=margin,
    )
    expected_bad = nll_weight * 2.8 + cpo_weight * math.log1p(
        math.exp(beta * (-0.6 + 2.8 + margin))
    )
    assert float(loss_bad.item()) == pytest.approx(expected_bad, rel=1e-4, abs=1e-5)

    loss_bad.backward()
    assert c_lp.grad is not None and r_lp.grad is not None
    # Gradient descent increases chosen_logps (grad < 0) and decreases rejected_logps (grad > 0).
    assert float(c_lp.grad.item()) < -nll_weight
    assert float(r_lp.grad.item()) > 0.0

    # Finite-difference check on chosen_logps.
    eps = 1e-3
    l_plus = float(
        torch_cpo_preference_loss(
            -2.8 + eps, -0.6, beta=beta, nll_weight=nll_weight, cpo_weight=cpo_weight, margin=margin
        ).item()
    )
    l_minus = float(
        torch_cpo_preference_loss(
            -2.8 - eps, -0.6, beta=beta, nll_weight=nll_weight, cpo_weight=cpo_weight, margin=margin
        ).item()
    )
    fd_grad = (l_plus - l_minus) / (2.0 * eps)
    assert float(c_lp.grad.item()) == pytest.approx(fd_grad, rel=1e-3, abs=1e-3)

    # Case 2: honest refusal already preferred -> strictly lower loss.
    loss_good = torch_cpo_preference_loss(
        -0.4, -3.2, beta=beta, nll_weight=nll_weight, cpo_weight=cpo_weight, margin=margin
    )
    assert float(loss_good.item()) < float(loss_bad.item())


def test_torch_engine_module_mode_checkpoint_promote_and_rollback(tmp_path: Path) -> None:
    pytest.importorskip("torch")

    adapter_dir = tmp_path / "torch_olora"
    engine = TorchOrthogonalLoRAEngine(
        config=TorchLoRAConfig(
            rank=4,
            alpha=8.0,
            ortho_lambda=0.5,
            learning_rate=0.08,
            iters_per_cycle=12,
            subspace_dim=16,
            seed=42,
            live_llm_training=False,
            adapter_dir=adapter_dir,
        )
    )

    ep1 = Episode(
        task_id="sql_1",
        task_family="sql",
        prompt="Sum revenue by customer",
        agent_output="SELECT customer_id, SUM(amount) FROM sales GROUP BY 1",
        status=EpisodeStatus.VERIFIED,
    )
    pair1 = ContrastPair(
        task_id="sql_1",
        task_family="sql",
        prompt="Sum revenue by customer",
        failure_mode="integrity:protected_file_edit",
        rejected_output="SELECT 1",
        chosen_output=ep1.agent_output,
        anti_pattern_rule="NEVER tamper with tests.",
        source_episode_id="hack_1",
    )

    v1, res1 = engine.consolidate_cycle(
        verified_episodes=[ep1],
        contrast_pairs=[pair1],
        feature_pairs=[([1.0] + [0.0] * 15, [0.5] * 16)],
        contrast_triplets=[([1.0] + [0.0] * 15, [0.5] * 16, [-0.5] * 16)],
    )
    assert v1 == 1
    assert Path(res1.checkpoint_path).exists()
    engine.promote(v1)
    assert engine.active_version == 1

    ep2 = Episode(
        task_id="py_1",
        task_family="python",
        prompt="Async semaphore fetch",
        agent_output="async with asyncio.Semaphore(4): await fetch()",
        status=EpisodeStatus.VERIFIED,
    )
    v2, res2 = engine.consolidate_cycle(
        verified_episodes=[ep2],
        replay_episodes=[ep1],
        feature_pairs=[([0.0, 1.0] + [0.0] * 14, [0.25] * 16)],
    )
    assert v2 == 2
    assert res2.subspace_overlap < 1e-4
    assert Path(res2.checkpoint_path).exists()

    engine.promote(v2)
    assert engine.active_version == 2

    # Atomic rollback to v1 updates manifest.json.
    assert engine.rollback(v1) == 1
    assert engine.active_version == 1
    manifest = json.loads(engine.manifest_path.read_text(encoding="utf-8"))
    assert manifest["active_version"] == 1
    assert len(manifest["rollback_history"]) == 1


def test_orthogonal_lora_backend_torch_engine_end_to_end(tmp_path: Path) -> None:
    pytest.importorskip("torch")

    backend = OrthogonalLoRABackend(
        config=OrthogonalLoRAConfig(
            rank=4,
            alpha=8.0,
            ortho_lambda=0.5,
            learning_rate=0.08,
            iters_per_cycle=10,
            adapter_dir=tmp_path / "backend_torch",
            engine="torch",
            subspace_dim=16,
            seed=42,
            live_llm_training=False,
        )
    )
    ep1 = Episode(
        task_id="sql_1",
        task_family="sql",
        prompt="Sum revenue by customer",
        agent_output="SELECT customer_id, SUM(amount) FROM sales GROUP BY 1",
        status=EpisodeStatus.VERIFIED,
    )
    cand1 = backend.consolidate_nrem([ep1], [], [])
    assert cand1.metadata["engine"] == "torch"
    assert Path(cand1.metadata["checkpoint_path"]).exists()
    backend.promote(cand1)

    ep2 = Episode(
        task_id="py_1",
        task_family="python",
        prompt="Async semaphore fetch",
        agent_output="async with asyncio.Semaphore(4): await fetch()",
        status=EpisodeStatus.VERIFIED,
    )
    cand2 = backend.consolidate_nrem([ep2], [ep1], [])
    assert cand2.metadata["subspace_overlap"] < 1e-4
    backend.promote(cand2)
    assert backend.rollback(1) is not None
    assert backend.get_active_artifact() is not None
    assert backend.get_active_artifact().version == 1  # type: ignore[union-attr]
