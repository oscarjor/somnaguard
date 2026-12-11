"""Command-line interface for SomnaGuard."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from somnaguard.demos.coding_evolution import run_coding_evolution_demo
from somnaguard.demos.quant_invariants import run_quant_invariants_demo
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

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
