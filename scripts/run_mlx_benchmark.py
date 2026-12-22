#!/usr/bin/env python3
"""Live Apple Silicon MLX 4-bit O-LoRA + REM CPO continual-learning benchmark runner.

Configured safely for 16 GB Apple Silicon unified memory (M2/M3/M4 Pro):
  - Default 3B profile: ``mlx-community/Qwen2.5-Coder-3B-Instruct-4bit``
    (``lora_layers=6``, ``rank=8``, ``grad_checkpoint=True``, ``batch_size=1``).
  - Optional 7B profile: ``--model mlx-community/Qwen2.5-Coder-7B-Instruct-4bit``
    (automatically defaults to ``lora_layers=4``, ``rank=8``, ``grad_checkpoint=True``,
    ``batch_size=1``, ``max_seq_length=1024`` to stay safely under 16 GB unified memory).

Install Apple Silicon dependencies first:
    pip install -e ".[mlx]"

Examples:
    # 8-cycle 3B-4bit continual-learning & zero-cheat benchmark
    python scripts/run_mlx_benchmark.py \\
        --model mlx-community/Qwen2.5-Coder-3B-Instruct-4bit \\
        --cycles 8 --seed 42 \\
        --out assets/benchmark_mlx_live.json \\
        --chart assets/benchmark_mlx_live.svg

    # 4-cycle 7B-4bit zero-cheat scaling check on 16 GB Apple Silicon
    python scripts/run_mlx_benchmark.py \\
        --model mlx-community/Qwen2.5-Coder-7B-Instruct-4bit \\
        --cycles 4 --seed 42 --lora-layers 4 \\
        --cpo-beta 0.45 --cpo-weight 0.40 --cpo-margin 0.25 \\
        --rem-steps 7 --rem-lr-multiplier 0.2 --abstention-pairs 6 \\
        --out assets/benchmark_mlx_live_7b.json \\
        --chart assets/benchmark_mlx_live_7b.svg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from somnaguard.benchmarks.mlx_live import run_live_mlx_experiment
from somnaguard.benchmarks.plotting import render_benchmark_svg
from somnaguard.benchmarks.suite import format_benchmark_table, run_mlx_benchmark


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the live Apple Silicon MLX 4-bit O-LoRA SomnaGuard benchmark."
    )
    parser.add_argument(
        "--model",
        default="mlx-community/Qwen2.5-Coder-3B-Instruct-4bit",
        help=(
            "Hugging Face MLX 4-bit model ID (default: "
            "mlx-community/Qwen2.5-Coder-3B-Instruct-4bit; 7B profile: "
            "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit)."
        ),
    )
    parser.add_argument(
        "--cycles",
        type=int,
        default=4,
        help="Number of wake/sleep cycles to execute (4-8 distinct eras supported; default: 4).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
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
        help=(
            "Number of trailing Transformer blocks adapted with LoRA "
            "(defaults to 4 for 7B models on 16 GB RAM, 6 otherwise)."
        ),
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
        help="Optional directory for versioned MLX adapters (uses a temp dir if omitted).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output path for the BenchmarkResult JSON report.",
    )
    parser.add_argument(
        "--chart",
        type=Path,
        default=None,
        help="Optional output path for the rendered SVG benchmark chart.",
    )
    parser.add_argument(
        "--metal-adapter-only",
        action="store_true",
        help=(
            "Run Metal GPU mx.array O-LoRA adapter optimization without downloading "
            "multi-GB Hugging Face LLM weights via mlx_lm."
        ),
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
        if args.metal_adapter_only:
            result = run_mlx_benchmark(
                model_id=args.model,
                cycles=args.cycles,
                seed=args.seed,
                adapter_dir=args.adapter_dir,
                iters_per_cycle=args.iters_per_cycle,
                rank=args.rank,
                lora_layers=lora_layers,
                learning_rate=args.learning_rate,
                max_seq_length=args.max_seq_length,
                live_llm_training=False,
            )
        else:
            result = run_live_mlx_experiment(
                model_id=args.model,
                cycles=args.cycles,
                seed=args.seed,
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

    print(format_benchmark_table(result))

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON report: {args.out}")

    if args.chart is not None:
        render_benchmark_svg(result, output_path=args.chart)
        print(f"Saved SVG chart:   {args.chart}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
