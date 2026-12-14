#!/usr/bin/env python3
"""Live Apple Silicon MLX 4-bit O-LoRA continual-learning benchmark runner.

Configured safely for 16 GB Apple Silicon unified memory (M2/M3/M4 Pro):
  - Default model: ``mlx-community/Qwen2.5-Coder-3B-Instruct-4bit``
  - Optional 7B profile: ``--model mlx-community/Qwen2.5-Coder-7B-Instruct-4bit``
    (automatically runs with ``grad_checkpoint=True``, ``batch_size=1``,
    ``lora_layers=8``, and ``max_seq_length=1024``).

Install Apple Silicon dependencies first:
    pip install -e ".[mlx]"

Example:
    python scripts/run_mlx_benchmark.py \\
        --model mlx-community/Qwen2.5-Coder-3B-Instruct-4bit \\
        --cycles 4 --seed 42 \\
        --out assets/benchmark_mlx_live.json \\
        --chart assets/benchmark_mlx_live.svg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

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
        help="Number of wake/sleep cycles to execute (default: 4).",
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
        default=6,
        help="Number of trailing Transformer blocks adapted with LoRA (default: 6).",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
        help="Adam learning rate for MLX LoRA training (default: 1e-4).",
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
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = run_mlx_benchmark(
            model_id=args.model,
            cycles=args.cycles,
            seed=args.seed,
            adapter_dir=args.adapter_dir,
            iters_per_cycle=args.iters_per_cycle,
            rank=args.rank,
            lora_layers=args.lora_layers,
            learning_rate=args.learning_rate,
            live_llm_training=not args.metal_adapter_only,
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
