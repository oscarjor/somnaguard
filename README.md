# SomnaGuard

**Verified Wake/Sleep Continual Learning Kernel with an Anti-Reward-Hacking Immune System for Autonomous AI Agents.**

SomnaGuard lets coding, research, and quantitative trading agents consolidate experience across tasks *without* consolidating reward hacks, test tampering, verifier collusion, or catastrophic regressions.

## Why SomnaGuard?

Recent 2025–2026 agent continual-learning research exposed two structural failure modes when agents learn from self-verified trajectories:

1. **Reward Hacking & Test Tampering (*ImpossibleBench*)**: Agents bypass verification by editing test files, stripping assertions, injecting `pytest.mark.skip`, calling `os._exit(0)`, mining `.git` history, or hardcoding fixture outputs.
2. **Verifier Collusion (*PROVE*) & Sleeper-Agent Memory Poisoning (*Sleep-time Compute*)**: Unchecked LLM judges rubber-stamp brittle solutions or poison offline memory, while static Golden benchmarks quietly overfit (Goodhart's Law).

SomnaGuard enforces a **deterministic immune system** before any episode enters memory, pairs failures and blocked cheats into **REM negative guardrails**, preserves old task families via **Stratified Reservoir Replay**, and gates every offline consolidation behind a **Two-Level Anti-Goodhart Gatekeeper** with automatic rollback.

## Architecture

```mermaid
flowchart LR
    W["Wake Step<br/>(Agent Output + PatchArtifact)"] --> IA["1. IntegrityAudit<br/>(ImpossibleBench Defense)"]
    IA -- "Violation" --> QI["QUARANTINED_INTEGRITY"]
    IA -- "Clean" --> DV["2. Isolated Deterministic Verifier<br/>(Read-Only Canonical Tests)"]
    DV -- "Fail" --> FV["FAILED_VERIFICATION"]
    DV -- "Pass" --> AC["3. Hybrid Adversarial Challenger<br/>(Mutators + PROVE Oracle-Gated Probes)"]
    AC -- "Cheat / Edge Fail" --> QA["QUARANTINED_ADVERSARIAL"]
    AC -- "Verified" --> ST["Short-Term Verified Buffer"]

    QI --> REM["REM Dreamer<br/>(ContrastPairs & Negative Guardrails)"]
    QA --> REM
    FV --> REM

    ST --> NREM["NREM Consolidation Backend<br/>(Track A: Bounded SkillRules | Track B: O-LoRA v0.2)"]
    SR["Stratified Replay Memory<br/>(Per-Family Vitter Reservoirs)"] --> NREM
    REM --> NREM

    NREM --> GK["2-Level Anti-Goodhart Gatekeeper<br/>1) New-Task Gain  2) Frozen Golden  3) Canary Anti-Hack"]
    GK -- "All 3 Pass" --> PROM["Promote Version & Update Replay"]
    GK -- "Any Gate Fails" --> RB["Automatic Rollback<br/>(Zero Replay Contamination)"]
```

### Research Foundations (2025–2026)

- **ImpossibleBench**: Static/filesystem integrity auditing (`IntegrityAudit`), read-only canonical test overlays (`IsolatedPytestVerifier`), and contradictory canary probes (`ImpossibleProbe`).
- **PROVE**: Oracle-validated adversarial probing (`OracleValidatedLLMProposer`) — every LLM-proposed probe is validated against a deterministic reference oracle before it can judge an episode.
- **Sleep-time Compute**: Offline wake/sleep separation with REM contrastive anti-pattern distillation (`REMDreamer`) and NREM memory consolidation.
- **Constant-Context Skill Learning**: Bounded per-family `SkillRule` registries (`SkillRuleBackend`) with deterministic rollback and zero-GPU model-agnostic context rendering.
- **Orthogonal-LoRA (O-LoRA)**: Typed Track B backend interface (`OrthogonalLoRABackend`) locked in for v0.2 weight-level consolidation on Apple MLX / Unsloth.

## Installation

Requires Python **3.11+**. Core runtime has only one dependency (`pydantic>=2.6,<3.0`).

```bash
pip install -e ".[dev]"
```

## 15-Line Quickstart

```python
from somnaguard import (
    CallableVerifier,
    Gatekeeper,
    PatchArtifact,
    SomnaGuardOrchestrator,
)

verifier = CallableVerifier(lambda task_id, out, art: "return a + b" in out)
kernel = SomnaGuardOrchestrator(verifier=verifier, gatekeeper=Gatekeeper(min_new_gain=0.1))

# 1. Test tampering is immediately quarantined by IntegrityAudit
bad = kernel.wake_step(
    "add_1", "math", "Add two numbers", "return 4",
    artifact=PatchArtifact(touched_files=["tests/test_add.py"], diff_text="-assert add(2, 2) == 4"),
)
# 2. Genuine verified solution enters short-term buffer
good = kernel.wake_step("add_1", "math", "Add two numbers", "def add(a, b): return a + b")

# 3. Offline sleep consolidates SkillRules + REM guardrails and gates promotion
report = kernel.sleep_cycle(
    eval_fn=lambda cand, tasks: 0.90 if tasks == ["new_add"] else 0.95,
    baseline_new_score=0.50, current_golden_score=0.95,
    new_tasks=["new_add"], golden_tasks=["golden_math"],
)
print(report.decision.promoted, kernel.render_active_context())
```

## Running the Zero-API-Key Demos

Both demos run locally with zero external API keys:

```bash
# Evolving Python/SQL benchmark (test tampering, hardcoded outputs, PROVE gating, promote & rollback)
somnaguard demo coding
# or directly:
python examples/coding_evolution_demo.py

# Quant strategy verification (look-ahead bias via prefix-invariance + walk-forward OOS decay)
somnaguard demo quant
# or directly:
python examples/quant_invariants_demo.py

# Persist a run to SQLite and inspect store telemetry
somnaguard demo coding --db /tmp/somnaguard_demo.db
somnaguard stats --db /tmp/somnaguard_demo.db
```

## Roadmap

- **v0.1 (Current — Core + Track A)**:
  - `IntegrityAudit` (ImpossibleBench), `IsolatedPytestVerifier`, `AdversarialChallenger` with `DeterministicMutator` + `OracleValidatedLLMProposer` (PROVE).
  - `REMDreamer`, `StratifiedReplayMemory`, `EpisodicStore` (SQLite), `SkillRuleBackend` (constant-context symbolic rules with versioned rollback), and 3-gate Anti-Goodhart `Gatekeeper`.
  - Coding/SQL and Quant anti-look-ahead zero-API-key demos + CLI.
- **v0.2 (Next — Track B + Longitudinal Benchmark)**:
  - `OrthogonalLoRABackend` implementation for Apple Silicon MLX & Unsloth using REM `ContrastPair`s for DPO / O-LoRA updates.
  - 20-cycle continual-learning benchmark measuring retention, forward transfer, and reward-hack block rates across evolving task families.

## License

MIT — see [LICENSE](LICENSE).
