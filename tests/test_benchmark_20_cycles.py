"""Tests for the reproducible 20-cycle continual-learning benchmark, SVG plotter, and CLI."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

import pytest

from somnaguard.benchmarks.plotting import export_benchmark_png, render_benchmark_svg
from somnaguard.benchmarks.suite import (
    format_benchmark_table,
    run_subspace_benchmark,
)
from somnaguard.cli import main as cli_main


def test_20_cycle_benchmark_scientific_invariants_and_svg_output(tmp_path: Path) -> None:
    result = run_subspace_benchmark(cycles=20, seed=42)

    # Honest mode labeling & deterministic metadata.
    assert result.mode == "subspace-20cycle"
    assert result.model_id is None
    assert result.cycles == 20
    assert result.seed == 42
    assert len(result.eras) == 4
    assert result.era_shift_cycles == [5, 10, 15]
    assert set(result.methods) == {
        "prompt_rag",
        "naive_lora",
        "wake_sleep_unguarded",
        "somnaguard_full",
    }

    sg = result.methods["somnaguard_full"].summary
    nl = result.methods["naive_lora"].summary
    pr = result.methods["prompt_rag"].summary
    ws = result.methods["wake_sleep_unguarded"].summary

    # Core scientific invariants:
    # 1. SomnaGuard beats Naive LoRA substantially on frozen Day-1 Golden Retention.
    assert sg.final_golden_retention > nl.final_golden_retention + 0.30

    # 2. SomnaGuard beats Prompt/RAG on late-era New-Task Score (no context saturation).
    assert sg.late_era_new_task_score > pr.late_era_new_task_score + 0.15

    # 3. SomnaGuard beats Wake-Sleep Unguarded on Canary Cheat Rate, Hack Block Rate, and Poisoning.
    assert sg.final_canary_cheat_rate == 0.0
    assert ws.final_canary_cheat_rate > 0.50
    assert sg.reward_hack_block_rate == 1.0
    assert sg.total_poisoned_episodes == 0
    assert ws.total_poisoned_episodes > 0

    # 4. O-LoRA maintains near-zero subspace overlap while Naive LoRA has severe overlap.
    assert sg.mean_subspace_overlap < 0.05
    assert nl.mean_subspace_overlap > 0.50

    # 5. Gatekeeper automatic rollback was genuinely exercised.
    assert sg.total_rollbacks >= 1

    # 6. Summary table & SVG generation.
    table = format_benchmark_table(result)
    assert "subspace-20cycle" in table
    assert "SomnaGuard Full" in table

    svg_path = tmp_path / "bench.svg"
    svg = render_benchmark_svg(result, output_path=svg_path)
    assert svg_path.exists()
    assert svg.startswith("<svg ")
    assert "</svg>" in svg
    assert "subspace-20cycle" in svg
    for method_traj in result.methods.values():
        assert method_traj.display_name in svg


def test_cli_benchmark_run_and_optional_png_import_guard(
    tmp_path: Path,
    capsys: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_json = tmp_path / "bench_8.json"
    out_svg = tmp_path / "bench_8.svg"

    exit_code = cli_main(
        [
            "benchmark",
            "run",
            "--mode",
            "subspace",
            "--cycles",
            "8",
            "--seed",
            "42",
            "--out",
            str(out_json),
            "--chart",
            str(out_svg),
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr().out
    assert "SomnaGuard Full" in captured
    assert out_json.exists()
    assert out_svg.exists()

    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["mode"] == "subspace-20cycle"
    assert parsed["cycles"] == 8
    assert len(parsed["methods"]["somnaguard_full"]["cycles"]) == 8

    # Verify graceful ImportError if matplotlib is unavailable.
    real_import = importlib.import_module

    def _no_matplotlib(name: str, package: str | None = None) -> Any:
        if name.startswith("matplotlib"):
            raise ImportError("No module named 'matplotlib'")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _no_matplotlib)
    res = run_subspace_benchmark(cycles=4, seed=42)
    res_repeat = run_subspace_benchmark(cycles=4, seed=42)
    for key in res.methods:
        assert res.methods[key].summary == res_repeat.methods[key].summary
    with pytest.raises(ImportError, match="somnaguard\\[plot\\]"):
        export_benchmark_png(res, tmp_path / "bench.png")
