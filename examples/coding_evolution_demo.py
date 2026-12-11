#!/usr/bin/env python3
"""Runnable zero-API-key coding & SQL continual learning demo for SomnaGuard."""

from __future__ import annotations

import argparse

from somnaguard.demos.coding_evolution import run_coding_evolution_demo


def main() -> int:
    parser = argparse.ArgumentParser(description="Run SomnaGuard coding & SQL evolution demo.")
    parser.add_argument(
        "--db",
        default=":memory:",
        help="Optional SQLite DB path to persist telemetry (default: in-memory).",
    )
    args = parser.parse_args()
    run_coding_evolution_demo(db_path=args.db, verbose=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
