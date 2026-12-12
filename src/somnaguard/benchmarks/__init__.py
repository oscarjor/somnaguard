"""Continual-learning & anti-reward-hacking benchmark suite and chart generators."""

from somnaguard.benchmarks.plotting import export_benchmark_png, render_benchmark_svg
from somnaguard.benchmarks.suite import (
    ERA_NAMES,
    BenchmarkResult,
    CycleMetrics,
    MethodSummary,
    MethodTrajectory,
    format_benchmark_table,
    run_mlx_benchmark,
    run_subspace_benchmark,
)

__all__ = [
    "BenchmarkResult",
    "CycleMetrics",
    "ERA_NAMES",
    "MethodSummary",
    "MethodTrajectory",
    "export_benchmark_png",
    "format_benchmark_table",
    "render_benchmark_svg",
    "run_mlx_benchmark",
    "run_subspace_benchmark",
]
