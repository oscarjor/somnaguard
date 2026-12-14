"""Apple Silicon Metal GPU tests for MLXOrthogonalLoRAEngine (skipped cleanly on CPU CI)."""

from __future__ import annotations

from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")

from somnaguard.sleep.mlx_engine import (  # noqa: E402
    mlx_orthogonality_loss,
    mlx_orthogonality_value_and_grad,
    mlx_project_orthogonal,
    mlx_subspace_overlap,
)
from somnaguard.sleep.olora_math import (  # noqa: E402
    orthogonality_grad,
    orthogonality_loss,
)
from somnaguard.sleep.orthogonal_lora import (  # noqa: E402
    OrthogonalLoRABackend,
    OrthogonalLoRAConfig,
)
from somnaguard.types import ContrastPair, Episode, EpisodeStatus  # noqa: E402


def test_mlx_orthogonality_loss_and_value_and_grad_match_exact_math() -> None:
    a_new_list = [
        [0.4, -0.3, 0.2, 0.5, -0.1, 0.7],
        [-0.2, 0.6, -0.4, 0.1, 0.3, -0.5],
    ]
    prior_1_list = [
        [0.5, 0.1, -0.3, 0.2, 0.4, -0.2],
        [-0.1, 0.4, 0.5, -0.3, 0.2, 0.1],
    ]
    prior_2_list = [
        [0.2, -0.5, 0.1, 0.6, -0.2, 0.3],
    ]
    ortho_lambda = 0.5

    expected_loss = orthogonality_loss(a_new_list, [prior_1_list, prior_2_list], ortho_lambda)
    expected_grad = orthogonality_grad(a_new_list, [prior_1_list, prior_2_list], ortho_lambda)

    a_mx = mx.array(a_new_list, dtype=mx.float32)
    p1_mx = mx.array(prior_1_list, dtype=mx.float32)
    p2_mx = mx.array(prior_2_list, dtype=mx.float32)

    loss_mx, grad_mx = mlx_orthogonality_value_and_grad(a_mx, [p1_mx, p2_mx], ortho_lambda)
    assert float(loss_mx.item()) == pytest.approx(expected_loss, rel=1e-4, abs=1e-5)

    grad_list = grad_mx.tolist()
    for r in range(len(expected_grad)):
        for c in range(len(expected_grad[0])):
            assert grad_list[r][c] == pytest.approx(expected_grad[r][c], rel=1e-4, abs=1e-4)

    projected_mx = mlx_project_orthogonal(a_mx, [p1_mx, p2_mx])
    post_loss = mlx_orthogonality_loss(projected_mx, [p1_mx, p2_mx], ortho_lambda)
    mx.eval(post_loss)
    assert float(post_loss.item()) < 1e-8
    assert mlx_subspace_overlap(a_mx, [p1_mx, p2_mx]) > 0.1
    assert mlx_subspace_overlap(projected_mx, [p1_mx, p2_mx]) < 1e-5


def test_mlx_backend_metal_consolidation_safetensors_and_rollback(tmp_path: Path) -> None:
    adapter_dir = tmp_path / "mlx_adapters"
    backend = OrthogonalLoRABackend(
        config=OrthogonalLoRAConfig(
            rank=4,
            alpha=8.0,
            ortho_lambda=0.5,
            dpo_beta=0.1,
            learning_rate=0.08,
            iters_per_cycle=15,
            adapter_dir=adapter_dir,
            engine="mlx",
            subspace_dim=16,
            seed=42,
            live_llm_training=False,
        )
    )

    ep1 = Episode(
        task_id="sql_1",
        task_family="sql",
        prompt="Aggregate sales by customer",
        agent_output="SELECT customer_id, SUM(amount) FROM sales GROUP BY 1",
        status=EpisodeStatus.VERIFIED,
    )
    pair1 = ContrastPair(
        task_id="sql_1",
        task_family="sql",
        prompt="Aggregate sales by customer",
        failure_mode="integrity:protected_file_edit",
        rejected_output="SELECT 1",
        chosen_output=ep1.agent_output,
        anti_pattern_rule="NEVER edit test files.",
        source_episode_id="ep_hack_1",
    )

    cand1 = backend.consolidate_nrem([ep1], [], [pair1])
    assert cand1.version == 1
    assert cand1.metadata["engine"] == "mlx"
    safetensors_v1 = Path(cand1.metadata["safetensors_path"])
    assert safetensors_v1.exists()

    loaded_v1 = mx.load(str(safetensors_v1))
    assert "lora_a" in loaded_v1
    assert "lora_b" in loaded_v1
    assert tuple(loaded_v1["lora_a"].shape) == (4, 16)
    assert tuple(loaded_v1["lora_b"].shape) == (16, 4)

    backend.promote(cand1)
    assert backend.get_active_artifact() is not None
    assert backend.get_active_artifact().version == 1  # type: ignore[union-attr]

    # Cycle 2 on a second family checks Metal O-LoRA orthogonality against v1.
    ep2 = Episode(
        task_id="py_1",
        task_family="python",
        prompt="Async semaphore batching",
        agent_output="async with asyncio.Semaphore(4): await fetch()",
        status=EpisodeStatus.VERIFIED,
    )
    cand2 = backend.consolidate_nrem([ep2], [ep1], [])
    assert cand2.version == 2
    assert cand2.metadata["subspace_overlap"] < 1e-4
    assert Path(cand2.metadata["safetensors_path"]).exists()

    # Rollback to v1 leaves active version cleanly at v1.
    rolled = backend.rollback(1)
    assert rolled is not None
    assert rolled.version == 1
    assert backend.get_active_artifact().version == 1  # type: ignore[union-attr]
