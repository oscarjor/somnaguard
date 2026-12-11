#!/usr/bin/env python3
"""Runnable zero-API-key quantitative strategy anti-look-ahead demo for SomnaGuard."""

from __future__ import annotations

import argparse

from somnaguard.demos.quant_invariants import run_quant_invariants_demo


def main() -> int:
    parser = argparse.ArgumentParser(description="Run SomnaGuard quant look-ahead invariant demo.")
    parser.add_argument(
        "--db",
        default=":memory:",
        help="Optional SQLite DB path to persist telemetry (default: in-memory).",
    )
    args = parser.parse_args()
    run_quant_invariants_demo(db_path=args.db, verbose=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
