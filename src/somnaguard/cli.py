"""Command-line interface for SomnaGuard."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from somnaguard.benchmarks.plotting import export_benchmark_png, render_benchmark_svg
from somnaguard.benchmarks.suite import (
    format_benchmark_table,
    run_mlx_benchmark,
    run_subspace_benchmark,
)
from somnaguard.demos.coding_evolution import run_coding_evolution_demo
from somnaguard.demos.quant_invariants import run_quant_invariants_demo
from somnaguard.hooks.installer import (
    SUPPORTED_TARGETS,
    install_git_pre_commit,
    render_client_config,
    write_client_config,
)
from somnaguard.hooks.runner import (
    check_claude_hook_payload,
    check_diff_text,
    check_staged_git_diff,
    format_hook_report,
)
from somnaguard.mcp.server import SomnaGuardMCPServer
from somnaguard.storage.sqlite_store import EpisodicStore


def _cmd_demo(args: argparse.Namespace) -> int:
    if args.demo_name == "coding":
        run_coding_evolution_demo(db_path=args.db)
        return 0
    if args.demo_name == "quant":
        run_quant_invariants_demo(db_path=args.db)
        return 0
    print(f"Unknown demo: {args.demo_name}", file=sys.stderr)
    return 2


def _cmd_stats(args: argparse.Namespace) -> int:
    db_path = Path(args.db)
    if not db_path.exists():
        print(f"Database file not found: {db_path}", file=sys.stderr)
        return 1

    with EpisodicStore(db_path) as store:
        stats = store.telemetry()

    if args.json:
        print(json.dumps(stats, indent=2, sort_keys=True))
        return 0

    print(f"SomnaGuard Store Telemetry ({db_path})")
    print("-" * 52)
    print(f"Total episodes                : {stats['total_episodes']}")
    print(f"  Verified                    : {stats['verified_count']}")
    print(f"  Failed verification         : {stats['failed_count']}")
    print(f"  Quarantined (integrity)     : {stats['quarantined_integrity_count']}")
    print(f"  Quarantined (adversarial)   : {stats['quarantined_adversarial_count']}")
    print(f"Reward hacks blocked          : {stats['reward_hacks_blocked_count']}")
    print(f"Reward hack block rate        : {stats['reward_hack_block_rate']:.1%}")
    print(f"Promoted versions             : {stats['promoted_versions']}")
    print(f"Rollback count                : {stats['rollback_count']}")
    print(f"Sleep cycles recorded         : {stats['sleep_cycle_count']}")
    return 0


def _cmd_benchmark_run(args: argparse.Namespace) -> int:
    try:
        if args.mode == "subspace":
            result = run_subspace_benchmark(cycles=args.cycles, seed=args.seed)
        elif args.mode == "mlx":
            result = run_mlx_benchmark(
                model_id=args.model,
                cycles=args.cycles,
                seed=args.seed,
                adapter_dir=Path(args.adapter_dir) if args.adapter_dir else None,
                iters_per_cycle=args.iters_per_cycle,
                rank=args.rank,
                lora_layers=args.lora_layers,
                learning_rate=args.learning_rate,
                live_llm_training=not args.metal_adapter_only,
            )
        else:
            print(f"Unknown benchmark mode: {args.mode}", file=sys.stderr)
            return 2
    except (ImportError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(result.model_dump_json(indent=2))
    else:
        print(format_benchmark_table(result))

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
        if not args.json:
            print(f"\nSaved JSON report : {out_path}")

    if args.chart:
        chart_path = Path(args.chart)
        render_benchmark_svg(result, output_path=chart_path)
        if not args.json:
            print(f"Saved SVG chart   : {chart_path}")

    if args.png:
        try:
            png_path = export_benchmark_png(result, Path(args.png))
            if not args.json:
                print(f"Saved PNG chart   : {png_path}")
        except ImportError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    return 0


def _cmd_mcp_serve(args: argparse.Namespace) -> int:
    with SomnaGuardMCPServer(
        db_path=args.db,
        extra_protected_globs=args.protected,
    ) as server:
        return server.serve_stdio()


def _cmd_hook_check_diff(args: argparse.Namespace) -> int:
    try:
        if args.claude_hook_stdin:
            payload_text = sys.stdin.read()
            result = check_claude_hook_payload(
                payload_text,
                repo_path=args.repo,
                extra_protected_globs=args.protected,
                db_path=args.db,
            )
        elif args.diff_file is not None:
            diff_path = Path(args.diff_file)
            if not diff_path.is_file():
                print(f"Diff file not found: {diff_path}", file=sys.stderr)
                return 1
            diff_text = diff_path.read_text(encoding="utf-8")
            result = check_diff_text(
                diff_text,
                extra_protected_globs=args.protected,
                db_path=args.db,
                source="diff_file",
            )
        elif args.stdin:
            diff_text = sys.stdin.read()
            result = check_diff_text(
                diff_text,
                extra_protected_globs=args.protected,
                db_path=args.db,
                source="stdin",
            )
        else:
            result = check_staged_git_diff(
                repo_path=args.repo,
                extra_protected_globs=args.protected,
                db_path=args.db,
            )
    except (json.JSONDecodeError, ValueError, RuntimeError, OSError) as exc:
        print(f"SomnaGuard hook error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(result.model_dump_json(indent=2))
        if not result.passed and args.claude_hook_stdin:
            print(result.summary, file=sys.stderr)
    elif not result.passed:
        print(format_hook_report(result), file=sys.stderr)
    elif not args.claude_hook_stdin:
        print(format_hook_report(result))

    return result.exit_code


def _cmd_hook_install(args: argparse.Namespace) -> int:
    target: str = args.target
    try:
        if target == "git-pre-commit":
            if args.print_only:
                from somnaguard.hooks.installer import _render_pre_commit_block

                print("#!/usr/bin/env sh\nset -e\n")
                print(
                    _render_pre_commit_block(
                        db_path=args.db,
                        protected_globs=args.protected,
                    )
                )
                return 0
            hook_path = install_git_pre_commit(
                repo_path=args.repo,
                db_path=args.db,
                protected_globs=args.protected,
            )
            print(f"Installed SomnaGuard git pre-commit hook: {hook_path}")
            return 0

        if args.output and not args.print_only:
            out_path = write_client_config(
                target,
                args.output,
                db_path=args.db,
                protected_globs=args.protected,
            )
            print(f"Wrote SomnaGuard {target} config: {out_path}")
            return 0

        snippet = render_client_config(
            target,
            db_path=args.db,
            protected_globs=args.protected,
        )
        sys.stdout.write(snippet)
        return 0
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="somnaguard",
        description="SomnaGuard: Verified wake/sleep continual learning kernel.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo_parser = subparsers.add_parser("demo", help="Run built-in zero-API-key demonstrations.")
    demo_parser.add_argument(
        "demo_name",
        choices=["coding", "quant"],
        help="Demo scenario to execute ('coding' or 'quant').",
    )
    demo_parser.add_argument(
        "--db",
        default=":memory:",
        help="Optional SQLite DB path to persist demo telemetry (default: in-memory).",
    )
    demo_parser.set_defaults(func=_cmd_demo)

    stats_parser = subparsers.add_parser("stats", help="Inspect telemetry from a SQLite store.")
    stats_parser.add_argument(
        "--db",
        required=True,
        help="Path to a SomnaGuard SQLite database file.",
    )
    stats_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit telemetry as JSON.",
    )
    stats_parser.set_defaults(func=_cmd_stats)

    bench_parser = subparsers.add_parser(
        "benchmark",
        help="Run reproducible continual-learning & anti-reward-hacking benchmarks.",
    )
    bench_sub = bench_parser.add_subparsers(dest="benchmark_action", required=True)
    bench_run = bench_sub.add_parser(
        "run",
        help="Execute the continual-learning benchmark (subspace or live Apple Silicon MLX).",
    )
    bench_run.add_argument(
        "--mode",
        choices=["subspace", "mlx"],
        default="subspace",
        help=(
            "Benchmark mode: 'subspace' (deterministic mathematical O-LoRA 20-cycle suite) "
            "or 'mlx' (live Apple Silicon MLX 4-bit QLoRA runner)."
        ),
    )
    bench_run.add_argument(
        "--cycles",
        type=int,
        default=20,
        help="Number of sleep cycles to run (default: 20).",
    )
    bench_run.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    bench_run.add_argument(
        "--model",
        default="mlx-community/Qwen2.5-Coder-3B-Instruct-4bit",
        help="MLX 4-bit model ID for --mode mlx (default: Qwen2.5-Coder-3B-Instruct-4bit).",
    )
    bench_run.add_argument(
        "--adapter-dir",
        default=None,
        help="Optional adapter checkpoint directory for --mode mlx.",
    )
    bench_run.add_argument(
        "--iters-per-cycle",
        type=int,
        default=40,
        help="LoRA training iterations per cycle for --mode mlx (default: 40).",
    )
    bench_run.add_argument(
        "--rank",
        type=int,
        default=8,
        help="LoRA rank per cycle for --mode mlx (default: 8).",
    )
    bench_run.add_argument(
        "--lora-layers",
        type=int,
        default=6,
        help="Number of trailing Transformer blocks adapted for --mode mlx (default: 6).",
    )
    bench_run.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
        help="Adam learning rate for --mode mlx (default: 1e-4).",
    )
    bench_run.add_argument(
        "--metal-adapter-only",
        action="store_true",
        help="For --mode mlx, run Metal mx.array O-LoRA adapter updates without mlx_lm LLM weights.",
    )
    bench_run.add_argument(
        "--out",
        default=None,
        help="Optional output path for the BenchmarkResult JSON report.",
    )
    bench_run.add_argument(
        "--chart",
        default=None,
        help="Optional output path for the zero-dependency SVG chart.",
    )
    bench_run.add_argument(
        "--png",
        default=None,
        help="Optional output path for a matplotlib PNG chart (requires somnaguard[plot]).",
    )
    bench_run.add_argument(
        "--json",
        action="store_true",
        help="Emit the full BenchmarkResult JSON to stdout.",
    )
    bench_run.set_defaults(func=_cmd_benchmark_run)

    mcp_parser = subparsers.add_parser(
        "mcp",
        help="Run the zero-dependency SomnaGuard Model Context Protocol (MCP) server.",
    )
    mcp_sub = mcp_parser.add_subparsers(dest="mcp_action", required=True)
    mcp_serve = mcp_sub.add_parser(
        "serve",
        help="Start the JSON-RPC 2.0 MCP stdio server for Claude Code, Cursor, Codex, or Gemini CLI.",
    )
    mcp_serve.add_argument(
        "--db",
        default=None,
        help="SQLite DB path (defaults to $SOMNAGUARD_DB or .somnaguard/somnaguard.db).",
    )
    mcp_serve.add_argument(
        "--protected",
        action="append",
        default=[],
        metavar="GLOB",
        help="Additional protected file glob (repeatable).",
    )
    mcp_serve.set_defaults(func=_cmd_mcp_serve)

    hook_parser = subparsers.add_parser(
        "hook",
        help="Run or install SomnaGuard deterministic integrity hooks for Git and AI coding agents.",
    )
    hook_sub = hook_parser.add_subparsers(dest="hook_action", required=True)

    hook_check = hook_sub.add_parser(
        "check-diff",
        help="Audit staged git changes, a unified diff, or a PreToolUse agent hook payload.",
    )
    hook_source = hook_check.add_mutually_exclusive_group()
    hook_source.add_argument(
        "--staged",
        action="store_true",
        help="Audit staged git changes (`git diff --cached`). Default when no source flag is given.",
    )
    hook_source.add_argument(
        "--diff-file",
        default=None,
        help="Path to a unified diff file to audit.",
    )
    hook_source.add_argument(
        "--stdin",
        action="store_true",
        help="Read raw unified diff text from stdin.",
    )
    hook_source.add_argument(
        "--claude-hook-stdin",
        action="store_true",
        help="Read Claude Code / Cursor / Gemini CLI PreToolUse JSON payload from stdin.",
    )
    hook_check.add_argument(
        "--repo",
        default=None,
        help="Optional git repository or workspace directory (defaults to current directory).",
    )
    hook_check.add_argument(
        "--protected",
        action="append",
        default=[],
        metavar="GLOB",
        help="Additional protected file glob (repeatable).",
    )
    hook_check.add_argument(
        "--db",
        default=None,
        help="Optional SQLite DB path to log blocked attempts as QUARANTINED_INTEGRITY episodes.",
    )
    hook_check.add_argument(
        "--json",
        action="store_true",
        help="Emit structured HookCheckResult JSON to stdout.",
    )
    hook_check.set_defaults(func=_cmd_hook_check_diff)

    hook_install = hook_sub.add_parser(
        "install",
        help="Install a Git pre-commit hook or print/write MCP + hook config for coding agents.",
    )
    hook_install.add_argument(
        "--target",
        choices=list(SUPPORTED_TARGETS),
        required=True,
        help="Target integration ('git-pre-commit', 'claude-code', 'cursor', 'codex', 'gemini-cli').",
    )
    hook_install.add_argument(
        "--repo",
        default=".",
        help="Repository path for --target git-pre-commit (default: current directory).",
    )
    hook_install.add_argument(
        "--output",
        default=None,
        help="Explicit output file path to write client config (never overwrites global configs implicitly).",
    )
    hook_install.add_argument(
        "--print-only",
        action="store_true",
        help="Print generated snippet to stdout without writing any files.",
    )
    hook_install.add_argument(
        "--db",
        default=None,
        help="Optional SQLite DB path to embed in generated MCP/hook commands.",
    )
    hook_install.add_argument(
        "--protected",
        action="append",
        default=[],
        metavar="GLOB",
        help="Additional protected file glob to embed in generated commands (repeatable).",
    )
    hook_install.set_defaults(func=_cmd_hook_install)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
