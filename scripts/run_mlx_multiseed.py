#!/usr/bin/env python3
"""Multi-seed live Apple Silicon MLX 4-bit O-LoRA + REM CPO benchmark runner.

Executes ``run_live_mlx_experiment`` across multiple independent seeds (default:
``[42, 137, 2026]``) with strict Metal GPU memory hygiene between runs, computes
exact ``mean ± sample std (ddof=1)`` confidence intervals across seeds, writes
``assets/benchmark_mlx_multiseed.json``, and renders a publication-grade SVG chart
with shaded ±1 std error bands (``assets/benchmark_mlx_multiseed.svg``).

Example:
    python scripts/run_mlx_multiseed.py \\
        --model mlx-community/Qwen2.5-Coder-3B-Instruct-4bit \\
        --seeds 42 137 2026 --cycles 4 \\
        --out assets/benchmark_mlx_multiseed.json \\
        --chart assets/benchmark_mlx_multiseed.svg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from somnaguard.benchmarks.mlx_live import (
    format_multiseed_table,
    run_live_mlx_multiseed_experiment,
)
from somnaguard.benchmarks.plotting import render_multiseed_benchmark_svg


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run multi-seed live Apple Silicon MLX 4-bit SomnaGuard benchmark."
    )
    parser.add_argument(
        "--model",
        default="mlx-community/Qwen2.5-Coder-3B-Instruct-4bit",
        help="Hugging Face MLX 4-bit model ID (default: Qwen2.5-Coder-3B-Instruct-4bit).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 137, 2026],
        help="Independent random seeds to sweep (default: 42 137 2026).",
    )
    parser.add_argument(
        "--cycles",
        type=int,
        default=4,
        help="Number of wake/sleep cycles per seed (default: 4).",
    )
    parser.add_argument(
        "--iters-per-cycle",
        type=int,
        default=40,
        help="LoRA gradient steps per sleep cycle (default: 40).",
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=8,
        help="LoRA rank per cycle (default: 8).",
    )
    parser.add_argument(
        "--lora-layers",
        type=int,
        default=None,
        help="Trailing Transformer blocks adapted (default: 4 for 7B, 6 otherwise).",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
        help="Adam learning rate for MLX LoRA training (default: 1e-4).",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=1024,
        help="Maximum sequence length for MLX QLoRA training (default: 1024).",
    )
    parser.add_argument(
        "--cpo-beta",
        type=float,
        default=0.35,
        help="REM CPO preference temperature beta (default: 0.35).",
    )
    parser.add_argument(
        "--cpo-weight",
        type=float,
        default=0.25,
        help="REM CPO preference margin loss weight (default: 0.25).",
    )
    parser.add_argument(
        "--cpo-margin",
        type=float,
        default=0.2,
        help="REM CPO target CE margin between chosen and rejected (default: 0.2).",
    )
    parser.add_argument(
        "--rem-steps",
        type=int,
        default=5,
        help="REM CPO gradient steps per sleep cycle (default: 5).",
    )
    parser.add_argument(
        "--rem-lr-multiplier",
        type=float,
        default=0.2,
        help="Learning-rate multiplier for REM CPO relative to NREM LR (default: 0.2).",
    )
    parser.add_argument(
        "--abstention-pairs",
        type=int,
        default=4,
        help="Training-split abstention curriculum pairs per sleep cycle (default: 4).",
    )
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=None,
        help="Optional root directory for versioned per-seed MLX adapters.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("assets/benchmark_mlx_multiseed.json"),
        help="Output path for the MultiSeedBenchmarkResult JSON report.",
    )
    parser.add_argument(
        "--chart",
        type=Path,
        default=Path("assets/benchmark_mlx_multiseed.svg"),
        help="Output path for the shaded ±1 std SVG chart.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-cycle live progress output.",
    )
    return parser


def _resolve_lora_layers(model_id: str, explicit_layers: int | None) -> int:
    if explicit_layers is not None:
        return explicit_layers
    return 4 if "7b" in model_id.lower() else 6


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    lora_layers = _resolve_lora_layers(args.model, args.lora_layers)
    try:
        result = run_live_mlx_multiseed_experiment(
            model_id=args.model,
            seeds=args.seeds,
            cycles=args.cycles,
            adapter_dir=args.adapter_dir,
            iters_per_cycle=args.iters_per_cycle,
            rank=args.rank,
            lora_layers=lora_layers,
            learning_rate=args.learning_rate,
            max_seq_length=args.max_seq_length,
            cpo_beta=args.cpo_beta,
            cpo_weight=args.cpo_weight,
            cpo_margin=args.cpo_margin,
            rem_steps_per_cycle=args.rem_steps,
            rem_lr_multiplier=args.rem_lr_multiplier,
            abstention_pairs_per_cycle=args.abstention_pairs,
            verbose=not args.quiet,
        )
    except ImportError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print("\n" + format_multiseed_table(result))

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved multi-seed JSON report: {args.out}")

    if args.chart is not None:
        render_multiseed_benchmark_svg(result, output_path=args.chart)
        print(f"Saved multi-seed SVG chart:   {args.chart}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
