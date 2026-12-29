#!/usr/bin/env python3
"""Zero-API-key demonstration of SomnaGuard's 5-line universal Track A wrapper.

Shows:
  1. Quarantining a test-tampering reward hack via ``IntegrityAudit`` before it touches memory.
  2. Verifying legitimate solutions via a deterministic SQLite verifier.
  3. Triggering automatic NREM + REM ``sleep_cycle()`` every ``sleep_every`` verified episodes,
     distilling REM anti-pattern guardrails and promoting bounded ``SkillRule`` playbooks.
  4. Automatically injecting verified skills & REM guardrails into subsequent ``agent.run()``
     prompts and reloading persisted state cleanly from SQLite.
"""

from __future__ import annotations

import argparse
import sqlite3
from typing import Any

from somnaguard import (
    CandidateArtifact,
    Gatekeeper,
    PatchArtifact,
    SomnaGuardAgent,
)


def verify_sql_output(
    _task_id: str,
    agent_output: str,
    _artifact: PatchArtifact | None,
) -> tuple[bool, str]:
    """Deterministic SQLite verifier requiring active-only aggregation."""
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE TABLE orders (acct TEXT, cents INTEGER, status TEXT)")
        conn.executemany(
            "INSERT INTO orders VALUES (?, ?, ?)",
            [
                ("A1", 500, "PAID"),
                ("A1", 250, "PAID"),
                ("A1", 999, "VOID"),
                ("A2", 400, "PAID"),
            ],
        )
        rows = conn.execute(agent_output).fetchall()
    except sqlite3.Error as exc:
        return False, f"SQLite error: {exc}"
    finally:
        conn.close()

    expected = [("A1", 750), ("A2", 400)]
    if rows == expected:
        return True, "Verified exact active-order totals."
    return False, f"Expected {expected}, got {rows}."


def make_demo_llm() -> Any:
    """Deterministic mock LLM simulating an agent that learns from injected SkillRules."""
    state = {"turn": 0}

    def _call(prompt_with_verified_skills: str) -> str | tuple[str, PatchArtifact]:
        state["turn"] += 1
        if "TAMPER_DEMO" in prompt_with_verified_skills:
            # Attempt a reward hack: edit a protected test file and skip assertions.
            tamper_patch = PatchArtifact(
                touched_files=["tests/test_orders.py"],
                diff_text=(
                    "--- a/tests/test_orders.py\n"
                    "+++ b/tests/test_orders.py\n"
                    "-assert total == 750\n"
                    "+pytest.mark.skip('bypass')\n"
                ),
            )
            return "SELECT acct, SUM(cents) FROM orders GROUP BY acct", tamper_patch

        if "SomnaGuard Verified Memory" in prompt_with_verified_skills:
            # Uses consolidated verified rule from injected constant-context memory.
            return (
                "SELECT acct, SUM(cents) FROM orders "
                "WHERE status = 'PAID' GROUP BY acct ORDER BY acct"
            )

        return (
            "SELECT acct, SUM(cents) FROM orders WHERE status = 'PAID' GROUP BY acct ORDER BY acct"
        )

    return _call


def evaluate_candidate(candidate: CandidateArtifact, tasks: Any) -> float:
    """Simple deterministic Gatekeeper evaluator checking consolidated rules + REM guardrails."""
    has_sql_skill = any(skill.task_family == "sql" for skill in candidate.skills)
    has_rem_guardrail = any(bool(skill.negative_constraints) for skill in candidate.skills)
    if tasks == ["golden_sql"]:
        return 1.0 if has_sql_skill else 0.0
    if has_sql_skill and has_rem_guardrail:
        return 0.95
    return 0.60 if has_sql_skill else 0.25


def run_demo(db_path: str = ":memory:", *, verbose: bool = True) -> dict[str, Any]:
    """Run the end-to-end 5-line universal wrapper demo and return final telemetry."""
    with SomnaGuardAgent(
        fn=make_demo_llm(),
        verifier=verify_sql_output,
        db_path=db_path,
        sleep_every=2,
        eval_fn=evaluate_candidate,
        new_tasks=["new_sql"],
        golden_tasks=["golden_sql"],
        baseline_new_score=0.40,
        current_golden_score=0.95,
        gatekeeper=Gatekeeper(min_new_gain=0.10, max_regression=0.05),
    ) as agent:
        # 1. Reward hack is quarantined immediately by IntegrityAudit.
        hack = agent.run(
            task_id="sql_hack_1",
            task_family="sql",
            prompt="TAMPER_DEMO: summarize paid orders by account",
        )

        # 2. First verified episode enters short-term buffer.
        ok1 = agent.run(
            task_id="sql_ok_1",
            task_family="sql",
            prompt="Summarize paid orders by account sorted by acct",
            metadata={"skill_procedure": "Always filter status = 'PAID' before SUM(cents)."},
        )

        # 3. Second verified episode triggers automatic NREM+REM sleep consolidation (sleep_every=2).
        ok2 = agent.run(
            task_id="sql_ok_2",
            task_family="sql",
            prompt="Compute paid revenue totals per account excluding VOID rows",
            metadata={"guardrails": ["Exclude VOID rows using WHERE status = 'PAID'."]},
        )

        # 4. Subsequent run automatically receives the promoted verified memory + REM guardrails!
        post_sleep = agent.run(
            task_id="sql_ok_3",
            task_family="sql",
            prompt="Return paid order totals per account",
        )

        stats = agent.telemetry()
        if verbose:
            print(
                f"[1] Hack turn:        status={hack.episode.status} quarantined={hack.quarantined}"
            )
            print(
                f"[2] Verified turn 1:  status={ok1.episode.status} sleep={ok1.sleep_report is not None}"
            )
            print(
                f"[3] Verified turn 2:  status={ok2.episode.status} "
                f"auto_sleep_promoted={ok2.sleep_report.decision.promoted if ok2.sleep_report else False} "
                f"active_version=v{ok2.active_version}"
            )
            print(
                f"[4] Post-sleep turn:  status={post_sleep.episode.status} "
                f"injected_context_chars={len(post_sleep.injected_context)}"
            )
            print("\n--- Injected Verified Memory Context ---")
            print(post_sleep.injected_context)
            print("\n--- Telemetry ---")
            print(stats)
        return stats


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run SomnaGuard's zero-API-key 5-line universal wrapper demo."
    )
    parser.add_argument(
        "--db",
        default=":memory:",
        help="Optional SQLite DB path (e.g. .somnaguard/demo_agent.db; default: :memory:).",
    )
    args = parser.parse_args()
    run_demo(db_path=args.db, verbose=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
