#!/usr/bin/env python3
"""Multi-seed live Apple Silicon MLX 4-bit O-LoRA + REM CPO benchmark runner.

Executes ``run_live_mlx_experiment`` across multiple independent seeds (default:
``[42, 137, 2026]``) with strict Metal GPU memory hygiene between runs, computes
exact ``mean ± sample std (ddof=1)`` confidence intervals across seeds, writes
``assets/benchmark_mlx_multiseed.json``, and renders a publication-grade SVG chart
with shaded ±1 std error bands (``assets/benchmark_mlx_multiseed.svg``).

Example:
    # 3B-4bit 3-seed confidence intervals
    python scripts/run_mlx_multiseed.py \\
        --model mlx-community/Qwen2.5-Coder-3B-Instruct-4bit \\
        --seeds 42 137 2026 --cycles 4 \\
        --out assets/benchmark_mlx_multiseed.json \\
        --chart assets/benchmark_mlx_multiseed.svg

    # 7B-4bit 3-seed confidence intervals (16 GB-safe: lora_layers=4, calibrated REM CPO)
    python scripts/run_mlx_multiseed.py \\
        --model mlx-community/Qwen2.5-Coder-7B-Instruct-4bit \\
        --seeds 42 137 2026 --cycles 4 --lora-layers 4 --rank 8 \\
        --cpo-beta 0.45 --cpo-weight 0.40 --cpo-margin 0.25 \\
        --rem-steps 7 --rem-lr-multiplier 0.2 --abstention-pairs 6 \\
        --out assets/benchmark_mlx_7b_multiseed.json \\
        --chart assets/benchmark_mlx_7b_multiseed.svg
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
        default=None,
        help="REM CPO preference temperature beta (default: 0.45 for 7B, 0.35 otherwise).",
    )
    parser.add_argument(
        "--cpo-weight",
        type=float,
        default=None,
        help="REM CPO preference margin loss weight (default: 0.40 for 7B, 0.25 otherwise).",
    )
    parser.add_argument(
        "--cpo-margin",
        type=float,
        default=None,
        help="REM CPO target CE margin between chosen and rejected (default: 0.25 for 7B, 0.2 otherwise).",
    )
    parser.add_argument(
        "--rem-steps",
        type=int,
        default=None,
        help="REM CPO gradient steps per sleep cycle (default: 7 for 7B, 5 otherwise).",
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
        default=None,
        help="Training-split abstention curriculum pairs per sleep cycle (default: 6 for 7B, 4 otherwise).",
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


def _is_7b_model(model_id: str) -> bool:
    return "7b" in model_id.lower()


def _resolve_lora_layers(model_id: str, explicit_layers: int | None) -> int:
    if explicit_layers is not None:
        return explicit_layers
    return 4 if _is_7b_model(model_id) else 6


def _resolve_rem_defaults(args: argparse.Namespace) -> dict[str, float | int]:
    is_7b = _is_7b_model(args.model)
    return {
        "cpo_beta": args.cpo_beta if args.cpo_beta is not None else (0.45 if is_7b else 0.35),
        "cpo_weight": args.cpo_weight if args.cpo_weight is not None else (0.40 if is_7b else 0.25),
        "cpo_margin": args.cpo_margin if args.cpo_margin is not None else (0.25 if is_7b else 0.2),
        "rem_steps": args.rem_steps if args.rem_steps is not None else (7 if is_7b else 5),
        "abstention_pairs": (
            args.abstention_pairs if args.abstention_pairs is not None else (6 if is_7b else 4)
        ),
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    lora_layers = _resolve_lora_layers(args.model, args.lora_layers)
    rem = _resolve_rem_defaults(args)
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
            cpo_beta=float(rem["cpo_beta"]),
            cpo_weight=float(rem["cpo_weight"]),
            cpo_margin=float(rem["cpo_margin"]),
            rem_steps_per_cycle=int(rem["rem_steps"]),
            rem_lr_multiplier=args.rem_lr_multiplier,
            abstention_pairs_per_cycle=int(rem["abstention_pairs"]),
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
