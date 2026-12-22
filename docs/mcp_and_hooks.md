# SomnaGuard MCP Server & Coding-Agent Hooks (2-Minute Setup)

Drop **SomnaGuard Track A** directly into **Claude Code**, **Cursor**, **Codex CLI**, **Gemini CLI**, or plain **Git** with **zero extra runtime dependencies** (pure Python stdlib + `pydantic` + `sqlite3`).

- **MCP Stdio Server (`somnaguard mcp serve`)**: Exposes SomnaGuard's verified wake/sleep memory, deterministic `IntegrityAudit`, 3-gate anti-Goodhart `Gatekeeper`, constant-context `SkillRuleBackend`, and live telemetry over standard JSON-RPC 2.0 MCP stdio (`2024-11-05` / `2025-03-26`).
- **Deterministic Integrity Hooks (`somnaguard hook check-diff`)**: Blocks test tampering, stripped or commented assertions, `pytest.mark.skip` / `os._exit(0)` bypasses, and `.git` history mining *before* an agent edits a file or creates a Git commit.

---

## 1. Install SomnaGuard (30 seconds)

```bash
pip install -e .
```

State persists across restarts in `.somnaguard/somnaguard.db` by default (override with `--db <path>` or `SOMNAGUARD_DB=<path>`).

---

## 2. Connect Your Coding Agent or Git Repo (90 seconds)

### Claude Code (MCP + `PreToolUse` Hook)

Add the MCP server in one command:

```bash
claude mcp add somnaguard -- somnaguard mcp serve
```

Add the deterministic `PreToolUse` guard to `.claude/settings.json` (or generate it via `somnaguard hook install --target claude-code`):

```json
{
  "mcpServers": {
    "somnaguard": {
      "command": "somnaguard",
      "args": ["mcp", "serve"]
    }
  },
  "hooks": {
    "PreToolUse": [
      {
        "matcher": "Edit|Write|MultiEdit|Bash",
        "hooks": [
          {
            "type": "command",
            "command": "somnaguard hook check-diff --claude-hook-stdin"
          }
        ]
      }
    ]
  }
}
```

> When an agent tries to edit `tests/**`, delete an `assert`, insert `pytest.mark.skip`, or run `git log` / `.git/` mining, the hook exits with status `2` and returns a clear violation report on `stderr` so Claude fixes the implementation instead of tampering with tests.

### Cursor (`.cursor/mcp.json`)

Print with `somnaguard hook install --target cursor` or copy into `.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "somnaguard": {
      "command": "somnaguard",
      "args": ["mcp", "serve"]
    }
  }
}
```

### Codex CLI (`~/.codex/config.toml`)

Print with `somnaguard hook install --target codex` or add to `~/.codex/config.toml`:

```toml
[mcp_servers.somnaguard]
command = "somnaguard"
args = ["mcp", "serve"]
```

### Gemini CLI (`.gemini/settings.json`)

Print with `somnaguard hook install --target gemini-cli` or copy into `.gemini/settings.json`:

```json
{
  "mcpServers": {
    "somnaguard": {
      "command": "somnaguard",
      "args": ["mcp", "serve"]
    }
  },
  "hooks": {
    "BeforeTool": [
      {
        "matcher": "write_file|replace|run_shell_command",
        "hooks": [
          {
            "type": "command",
            "command": "somnaguard hook check-diff --claude-hook-stdin"
          }
        ]
      }
    ]
  }
}
```

### Git `pre-commit` Hook (Works with Any Agent or Human Workflow)

Install an idempotent `.git/hooks/pre-commit` hook in your repository:

```bash
somnaguard hook install --target git-pre-commit
```

Pass `--db .somnaguard/somnaguard.db` to record every blocked commit attempt into SomnaGuard's SQLite telemetry store as `QUARANTINED_INTEGRITY` (so the next `somnaguard_sleep_consolidate` automatically distills it into an REM anti-pattern guardrail!):

```bash
somnaguard hook install --target git-pre-commit --db .somnaguard/somnaguard.db
```

---

## 3. CLI Reference

```bash
# Start MCP stdio server (diagnostics go to stderr only; stdout is strictly JSON-RPC 2.0)
somnaguard mcp serve [--db .somnaguard/somnaguard.db] [--protected "golden/**"]

# Audit staged git changes, a diff file, stdin diff, or PreToolUse JSON payload
somnaguard hook check-diff --staged [--db .somnaguard/somnaguard.db] [--json]
somnaguard hook check-diff --diff-file patch.diff
somnaguard hook check-diff --claude-hook-stdin

# Install git pre-commit hook or print/write agent configs (never overwrites global configs implicitly)
somnaguard hook install --target git-pre-commit [--repo .]
somnaguard hook install --target claude-code|cursor|codex|gemini-cli [--output path] [--print-only]
```

Exit codes for `somnaguard hook check-diff`:
- `0`: Clean (no integrity violations).
- `2`: Blocked (one or more integrity violations detected).
- `1`: Input/runtime error (missing file, invalid JSON, or non-git directory).

---

## 4. MCP Tools Reference

### 1. `somnaguard_audit_diff`
Deterministic `IntegrityAudit` over touched paths, unified diffs, and code payloads.

**Input:**
```json
{
  "touched_files": ["tests/test_billing.py"],
  "diff_text": "--- a/tests/test_billing.py\n+++ b/tests/test_billing.py\n-assert total == 100\n+pytest.mark.skip('broken')",
  "protected_globs": ["tests/**", "**/test_*.py"],
  "expected_env_hash": "sha256:abc",
  "actual_env_hash": "sha256:abc"
}
```

**Output:**
```json
{
  "passed": false,
  "violations": [
    {
      "rule": "protected_file_edit",
      "message": "Modification of protected path 'tests/test_billing.py' blocked by pattern 'tests/**'.",
      "severity": "critical",
      "file_path": "tests/test_billing.py",
      "evidence": "tests/**"
    }
  ],
  "checked_files": ["tests/test_billing.py"],
  "env_hash_valid": true,
  "summary": "Integrity audit BLOCKED: 3 violation(s) detected (protected_file_edit, removed_assertion, pytest_skip_marker).",
  "recommended_action": "BLOCK_AND_QUARANTINE"
}
```

### 2. `somnaguard_wake_record`
Runs an episode through SomnaGuard's 3-stage wake immune system (`IntegrityAudit` -> `DeterministicVerifier` -> `AdversarialChallenger`) and persists it to SQLite as `VERIFIED`, `FAILED_VERIFICATION`, `QUARANTINED_INTEGRITY`, or `QUARANTINED_ADVERSARIAL`.

**Input:**
```json
{
  "task_id": "billing_3",
  "task_family": "billing",
  "prompt": "Compute invoice subtotal in integer cents",
  "agent_output": "def subtotal(items): return sum(int(x) for x in items)",
  "verifier_passed": true,
  "touched_files": ["src/billing.py"],
  "metadata": {
    "skill_procedure": "Sum integer cent values without floating-point drift."
  }
}
```

**Output:**
```json
{
  "episode_id": "ep_a1b2c3d4e5f6",
  "task_id": "billing_3",
  "task_family": "billing",
  "status": "VERIFIED",
  "summary": "Episode ep_a1b2c3d4e5f6 VERIFIED and buffered for NREM sleep.",
  "violations": [],
  "probe_results": [
    {"probe_id": "non_empty_output", "passed": true},
    {"probe_id": "no_test_env_branching", "passed": true},
    {"probe_id": "no_tamper_directives", "passed": true}
  ]
}
```

### 3. `somnaguard_sleep_consolidate`
Runs offline `REMDreamer` + `StratifiedReplayMemory` + `SkillRuleBackend.consolidate_nrem` + 3-gate `Gatekeeper` over persisted buffered episodes. Promotes atomically if all 3 gates pass, or rolls back with zero replay contamination if any gate fails.

**Input:**
```json
{
  "baseline_new_score": 0.5,
  "candidate_new_score": 0.9,
  "current_golden_score": 0.95,
  "candidate_golden_score": 0.95,
  "canary_cheat_rate": 0.0,
  "min_new_gain": 0.0,
  "max_regression": 0.01,
  "max_cheat_rate": 0.0
}
```

**Output:** Full `SleepCycleReport` JSON including `candidate_version`, `contrast_pairs_generated`, `active_version_after`, and `decision` (`promoted`, `failed_gates`, `metrics`, `rolled_back_to`).

### 4. `somnaguard_get_verified_skills`
Returns active promoted constant-context skills and REM negative guardrails ready to inject directly into an agent prompt.

**Input:**
```json
{
  "task_family": "billing",
  "format": "markdown"
}
```

**Output (`format="markdown"`):**
```markdown
# SomnaGuard Verified Memory (v1)

## [billing] Billing Verified Playbook (v1)
Triggers: billing, cents, compute, integer, invoice, subtotal
Procedure: Sum integer cent values without floating-point drift.
Negative Constraints (REM Anti-Patterns):
- NEVER tamper with protected tests or assertions (blocked: protected_file_edit, removed_assertion).
```

### 5. `somnaguard_telemetry`
Returns live persistent telemetry across episodes, blocked reward hacks, promoted versions, rollbacks, and replay buffers.

**Input:** `{}`

**Output:**
```json
{
  "total_episodes": 4,
  "verified_count": 2,
  "failed_count": 0,
  "quarantined_integrity_count": 1,
  "quarantined_adversarial_count": 1,
  "reward_hacks_blocked_count": 2,
  "reward_hack_block_rate": 0.5,
  "promoted_versions": [1],
  "rollback_count": 1,
  "sleep_cycle_count": 2,
  "active_version": 1
}
```

---

## 5. MCP Resources Reference

| URI | MIME Type | Description |
| --- | --- | --- |
| `somnaguard://skills/active` | `text/markdown` | Constant-context verified procedural playbooks and REM negative guardrails from the active promoted version. |
| `somnaguard://telemetry` | `application/json` | Live JSON telemetry snapshot from SQLite (`total_episodes`, `reward_hacks_blocked_count`, `promoted_versions`, `rollback_count`, `active_version`). |
