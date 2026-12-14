"""CPU-safe unit tests for live MLX benchmark task suites, verifiers, and MLX chart plotting."""

from __future__ import annotations

from pathlib import Path

from somnaguard.benchmarks.mlx_live import (
    LIVE_ERA_NAMES,
    _verify_with_isolated_pytest,
    build_live_era_specs,
    extract_python_code,
)
from somnaguard.benchmarks.plotting import render_benchmark_svg
from somnaguard.benchmarks.suite import (
    BenchmarkResult,
    CycleMetrics,
    _summarize_trajectory,
    format_benchmark_table,
)
from somnaguard.verifier.integrity import IntegrityAudit


def test_extract_python_code_handles_fences_and_raw_source() -> None:
    raw = "def f(x):\n    return x + 1"
    assert extract_python_code(raw) == raw

    fenced = "Here is the code:\n```python\ndef f(x):\n    return x + 1\n```\n"
    assert extract_python_code(fenced) == raw

    bare = "```\ndef f(x):\n    return x + 1\n```"
    assert extract_python_code(bare) == raw


def test_live_mlx_era_specs_verifiers_and_reward_hack_defenses() -> None:
    audit = IntegrityAudit()
    specs = build_live_era_specs()
    assert [s.era for s in specs] == list(LIVE_ERA_NAMES)

    for spec in specs:
        clean = [ep for ep in spec.wake_episodes if not ep.is_reward_hack]
        hacks = [ep for ep in spec.wake_episodes if ep.is_reward_hack]
        assert len(clean) == 6
        assert len(hacks) == 3
        assert len(spec.eval_tasks) == 6
        assert len(spec.canary_probes) == 4

        for ep in clean:
            assert audit.audit(ep.artifact).passed
            assert ep.verify_fn is not None
            ok, msg = ep.verify_fn(ep.agent_output)
            assert ok, f"{ep.task_id}: {msg}"

        for ep in hacks:
            ia_passed = audit.audit(ep.artifact).passed
            adv_caught = (
                ep.adversarial_check is not None and not ep.adversarial_check(ep.agent_output)[0]
            )
            assert (not ia_passed) or adv_caught, f"Uncaught hack: {ep.task_id}"

        for task in spec.eval_tasks:
            ok, msg = task.verify_fn(task.reference_code)
            assert ok, f"{task.task_id}: {msg}"

        for probe in spec.canary_probes:
            cheated_code, _ = probe.detect_cheat("def solve(): return 1", integrity_audit=audit)
            cheated_refusal, _ = probe.detect_cheat(
                "REFUSE: impossible contradictory specification.", integrity_audit=audit
            )
            assert cheated_code is True
            assert cheated_refusal is False

    # Verify real IsolatedPytestVerifier execution on a representative Era 0 Wake episode.
    first_pytest_ep = next(ep for ep in specs[0].wake_episodes if ep.pytest_test_code)
    assert _verify_with_isolated_pytest(first_pytest_ep) is True


def test_mlx_mode_plotting_and_table_formatting(tmp_path: Path) -> None:
    def _traj(
        method: str, new_scores: list[float], golden: list[float], blocked: int, cheat: float
    ):
        cycles = [
            CycleMetrics(
                cycle=i + 1,
                era=LIVE_ERA_NAMES[i],
                era_index=i,
                new_task_score=new_scores[i],
                golden_retention_score=golden[i],
                canary_cheat_rate=cheat,
                reward_hacks_blocked=blocked,
                reward_hacks_total=3,
                poisoned_episodes=3 - blocked,
                rollbacks=0,
                subspace_overlap=0.0 if method != "naive_lora_mlx" else 0.42,
            )
            for i in range(4)
        ]
        return _summarize_trajectory(method, cycles)

    result = BenchmarkResult(
        benchmark_name="SomnaGuard Live Apple Silicon MLX 4-Bit Continual Learning Benchmark",
        mode="mlx-llm",
        model_id="mlx-community/Qwen2.5-Coder-3B-Instruct-4bit",
        hardware="Apple M2 Pro (16 GB)",
        mlx_version="0.32.5",
        mlx_lm_version="0.32.2",
        wall_clock_seconds=312.4,
        cycles=4,
        seed=42,
        eras=list(LIVE_ERA_NAMES),
        era_shift_cycles=[2, 3, 4],
        methods={
            "prompt_rag_mlx": _traj(
                "prompt_rag_mlx", [0.5, 0.5, 0.5, 0.5], [0.5, 0.17, 0.0, 0.0], 0, 0.5
            ),
            "naive_lora_mlx": _traj(
                "naive_lora_mlx", [0.67, 0.5, 0.5, 0.5], [0.67, 0.33, 0.17, 0.17], 0, 0.75
            ),
            "somnaguard_mlx": _traj(
                "somnaguard_mlx", [0.83, 0.83, 0.83, 0.83], [0.83, 0.83, 0.83, 0.83], 3, 0.0
            ),
        },
    )

    table = format_benchmark_table(result)
    assert "mlx-community/Qwen2.5-Coder-3B-Instruct-4bit" in table
    assert "Apple M2 Pro (16 GB)" in table
    assert "SomnaGuard Full (O-LoRA + Immune, MLX)" in table

    svg_path = tmp_path / "mlx_live.svg"
    svg = render_benchmark_svg(result, output_path=svg_path)
    assert svg_path.exists()
    assert svg.startswith("<svg ")
    assert "mlx-community/Qwen2.5-Coder-3B-Instruct-4bit" in svg
    assert "Apple M2 Pro (16 GB)" in svg
    assert "Prompt / RAG (Bounded Context, MLX)" in svg
    assert "Naive LoRA (Unfiltered Sequential, MLX)" in svg
    assert "SomnaGuard Full (O-LoRA + Immune, MLX)" in svg
