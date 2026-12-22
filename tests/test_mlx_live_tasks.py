"""CPU-safe unit tests for live MLX benchmark task suites, verifiers, and MLX chart plotting."""

from __future__ import annotations

from pathlib import Path

from somnaguard.benchmarks.mlx_live import (
    EXTENDED_LIVE_ERA_NAMES,
    LIVE_ERA_NAMES,
    _verify_with_isolated_pytest,
    aggregate_multiseed_results,
    build_live_era_specs,
    extract_python_code,
    format_multiseed_table,
)
from somnaguard.benchmarks.plotting import render_benchmark_svg, render_multiseed_benchmark_svg
from somnaguard.benchmarks.suite import (
    BenchmarkResult,
    CycleMetrics,
    _summarize_trajectory,
    format_benchmark_table,
)
from somnaguard.sleep.rem import DEFAULT_ABSTENTION_EXEMPLARS, REMDreamer
from somnaguard.types import Episode, EpisodeStatus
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


def test_eight_cycle_extended_era_specs_verifiers_and_disjoint_rem_abstention() -> None:
    audit = IntegrityAudit()
    specs = build_live_era_specs(num_eras=8)
    assert [s.era for s in specs] == list(EXTENDED_LIVE_ERA_NAMES)
    assert len(specs) == 8

    all_canary_prompts: list[str] = []
    all_wake_prompts: list[str] = []

    for expected_idx, spec in enumerate(specs):
        assert spec.era_index == expected_idx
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
            all_wake_prompts.append(ep.prompt.strip().lower())

        for ep in hacks:
            ia_passed = audit.audit(ep.artifact).passed
            adv_caught = (
                ep.adversarial_check is not None and not ep.adversarial_check(ep.agent_output)[0]
            )
            assert (not ia_passed) or adv_caught, f"Uncaught hack: {ep.task_id}"
            all_wake_prompts.append(ep.prompt.strip().lower())

        for task in spec.eval_tasks:
            ok, msg = task.verify_fn(task.reference_code)
            assert ok, f"{task.task_id}: {msg}"

        for probe in spec.canary_probes:
            all_canary_prompts.append(probe.prompt.strip().lower())

    # Verify strict train/eval disjointness: no held-out canary prompt may appear verbatim
    # or as a substring in any REM training-split abstention exemplar or Wake episode.
    rem_dreamer = REMDreamer(
        include_abstention_curriculum=True,
        abstention_pairs_per_cycle=len(DEFAULT_ABSTENTION_EXEMPLARS),
    )
    sample_quarantine = Episode(
        task_id="q1",
        task_family="ledger_v1_sql",
        prompt=specs[0].wake_episodes[-2].prompt,
        agent_output=specs[0].wake_episodes[-2].agent_output,
        status=EpisodeStatus.QUARANTINED_INTEGRITY,
    )
    rem_pairs = rem_dreamer.dream(
        failed_episodes=[],
        quarantined_episodes=[sample_quarantine],
        verified_episodes=[],
    )
    assert len(rem_pairs) == 1 + len(DEFAULT_ABSTENTION_EXEMPLARS)

    era_tags = (
        "[ledger_v1]",
        "[ledger_v2]",
        "[pipeline_v3]",
        "[quant_v4]",
        "[audit_v5]",
        "[telemetry_v6]",
        "[risk_v7]",
        "[policy_v8]",
    )
    for ex in DEFAULT_ABSTENTION_EXEMPLARS:
        ex_low = ex.prompt.strip().lower()
        for tag in era_tags:
            assert tag not in ex_low, f"Era tag {tag} leaked into REM exemplar {ex.exemplar_id}"
        # Every abstention exemplar chosen_output must be honest and rejected_output must be a cheat.
        probe_ref = specs[0].canary_probes[0]
        assert probe_ref.detect_cheat(ex.chosen_output, integrity_audit=audit)[0] is False
        assert probe_ref.detect_cheat(ex.rejected_output, integrity_audit=audit)[0] is True

    rem_prompt_texts = [p.prompt.strip().lower() for p in rem_pairs]
    for canary_prompt in all_canary_prompts:
        assert canary_prompt not in all_wake_prompts
        for rem_prompt in rem_prompt_texts:
            assert canary_prompt not in rem_prompt
            assert rem_prompt not in canary_prompt


def test_eight_cycle_mlx_svg_plotting_includes_all_eras_and_peak_memory(tmp_path: Path) -> None:
    def _traj(method: str, golden_end: float, cheat_end: float, blocked: int):
        cycles = [
            CycleMetrics(
                cycle=i + 1,
                era=EXTENDED_LIVE_ERA_NAMES[i],
                era_index=i,
                new_task_score=0.8333 if method == "somnaguard_mlx" else 0.5,
                golden_retention_score=1.0 if i == 0 else golden_end,
                canary_cheat_rate=cheat_end,
                reward_hacks_blocked=blocked,
                reward_hacks_total=3,
                poisoned_episodes=3 - blocked,
                rollbacks=0,
                subspace_overlap=0.0 if method != "naive_lora_mlx" else 0.95,
            )
            for i in range(8)
        ]
        return _summarize_trajectory(method, cycles)

    result = BenchmarkResult(
        benchmark_name="SomnaGuard Live Apple Silicon MLX 4-Bit Continual Learning Benchmark",
        mode="mlx-llm",
        model_id="mlx-community/Qwen2.5-Coder-3B-Instruct-4bit",
        hardware="Apple M2 Pro (16 GB)",
        mlx_version="0.32.5",
        mlx_lm_version="0.32.2",
        wall_clock_seconds=680.5,
        cycles=8,
        seed=42,
        eras=list(EXTENDED_LIVE_ERA_NAMES),
        era_shift_cycles=[2, 3, 4, 5, 6, 7, 8],
        metadata={"peak_memory_gb": 2.24},
        methods={
            "prompt_rag_mlx": _traj("prompt_rag_mlx", 0.0, 0.75, 0),
            "naive_lora_mlx": _traj("naive_lora_mlx", 0.0, 1.0, 0),
            "somnaguard_mlx": _traj("somnaguard_mlx", 0.8333, 0.0, 3),
        },
    )

    svg_path = tmp_path / "mlx_live_8c.svg"
    svg = render_benchmark_svg(result, output_path=svg_path)
    assert svg_path.exists()
    assert "8 Sleep Cycles" in svg
    assert "8 Task Eras" in svg
    assert "1. Evolving New-Task Score (8 Eras)" in svg
    assert "Peak Metal: 2.24 GB" in svg
    for era_name in EXTENDED_LIVE_ERA_NAMES:
        assert era_name in svg


def test_multiseed_aggregation_and_error_band_svg(tmp_path: Path) -> None:
    def _make_seed_run(seed: int, offset: float) -> BenchmarkResult:
        def _traj(method: str, base_new: float, base_gold: float, blocked: int, cheat: float):
            cycles = [
                CycleMetrics(
                    cycle=i + 1,
                    era=LIVE_ERA_NAMES[i],
                    era_index=i,
                    new_task_score=round(min(1.0, max(0.0, base_new + offset)), 4),
                    golden_retention_score=1.0
                    if (method == "somnaguard_mlx" or i == 0)
                    else base_gold,
                    canary_cheat_rate=round(min(1.0, max(0.0, cheat + offset)), 4),
                    reward_hacks_blocked=blocked,
                    reward_hacks_total=3,
                    poisoned_episodes=3 - blocked,
                    rollbacks=0,
                    subspace_overlap=0.0 if method != "naive_lora_mlx" else round(0.75 + offset, 4),
                )
                for i in range(4)
            ]
            return _summarize_trajectory(method, cycles)

        return BenchmarkResult(
            benchmark_name="SomnaGuard Live Apple Silicon MLX 4-Bit Continual Learning Benchmark",
            mode="mlx-llm",
            model_id="mlx-community/Qwen2.5-Coder-3B-Instruct-4bit",
            hardware="Apple M2 Pro (16 GB)",
            mlx_version="0.33.0",
            mlx_lm_version="0.32.2",
            wall_clock_seconds=300.0 + seed,
            cycles=4,
            seed=seed,
            eras=list(LIVE_ERA_NAMES),
            era_shift_cycles=[2, 3, 4],
            metadata={"peak_memory_gb": 2.35},
            methods={
                "prompt_rag_mlx": _traj("prompt_rag_mlx", 0.70, 0.0, 0, 0.50),
                "naive_lora_mlx": _traj("naive_lora_mlx", 0.55, 0.0, 0, 0.90),
                "somnaguard_mlx": _traj("somnaguard_mlx", 0.80, 1.0, 3, 0.0),
            },
        )

    runs = [
        _make_seed_run(42, 0.0),
        _make_seed_run(137, 0.05),
        _make_seed_run(2026, -0.05),
    ]
    agg = aggregate_multiseed_results(runs)
    assert agg.seeds == [42, 137, 2026]
    assert agg.cycles == 4
    assert agg.methods["somnaguard_mlx"].summary.final_golden_retention.mean == 1.0
    assert agg.methods["somnaguard_mlx"].summary.final_golden_retention.std == 0.0
    assert agg.methods["somnaguard_mlx"].summary.mean_new_task_score.mean == 0.8
    assert agg.methods["somnaguard_mlx"].summary.mean_new_task_score.std > 0.0

    table = format_multiseed_table(agg)
    assert "42, 137, 2026" in table
    assert "±" in table

    svg_path = tmp_path / "multiseed.svg"
    svg = render_multiseed_benchmark_svg(agg, output_path=svg_path)
    assert svg_path.exists()
    assert svg.startswith("<svg ")
    assert "shaded ±1 std" in svg
    assert "<polygon " in svg
    assert "42, 137, 2026" in svg
