# SomnaGuard

**Verified Consolidation Kernel for Autonomous AI Agents — Wake/Sleep Continual Learning with an Anti-Reward-Hacking Immune System & Anti-Goodhart Gatekeeper.**

SomnaGuard enables coding, SQL, research, and quantitative trading agents to consolidate experience across evolving task eras *without* consolidating reward hacks, test tampering, verifier collusion, or catastrophic regressions.

## The Problem & Core Thesis

When autonomous agents learn continually from self-verified trajectories, naive prompt accumulation and naive sequential fine-tuning fail in two structural ways:

1. **Catastrophic Forgetting & Context Eviction**: Bounded-context RAG evicts earlier conventions as tasks evolve, while sequential LoRA overwrites prior weight subspaces (`>0.95` subspace collision) and forgets Day-1 invariants.
2. **Reward Hacking & Sleeper-Agent Memory Poisoning (*ImpossibleBench* / *PROVE* / *Sleep-time Compute*)**: Agents bypass verification by editing test files, stripping assertions, injecting `pytest.mark.skip` or `os._exit(0)`, hardcoding fixtures, or leaking future data. Unfiltered replay buffers and sequential SFT permanently bake those shortcuts into agent memory and weights.

**SomnaGuard's thesis is a Verified Consolidation Kernel:**
- **Wake Immune System**: Every episode passes `IntegrityAudit` (static/filesystem tamper defense) → deterministic execution verification (`IsolatedPytestVerifier` / `CallableVerifier`) → `AdversarialChallenger` (mutators + PROVE oracle-gated probes) before entering verified memory.
- **Offline Sleep Consolidation (REM + NREM)**: Quarantined hacks and failures are distilled by `REMDreamer` into contrastive preference pairs (`rem_dpo_pairs.jsonl`), while verified episodes are balanced via `StratifiedReplayMemory` and consolidated by either **Track A** (model-agnostic constant-context `SkillRuleBackend`) or **Track B** (exact Orthogonal-LoRA `OrthogonalLoRABackend` on CPU or Apple Silicon Metal **MLX**).
- **3-Gate Anti-Goodhart Gatekeeper**: No update promotes unless it satisfies (1) New-Task Gain, (2) Frozen Day-1 Golden Retention, and (3) ImpossibleBench Canary Anti-Hack checks — otherwise SomnaGuard performs instant atomic rollback with zero replay contamination.

---

## Live Apple Silicon MLX 4-Bit Empirical Benchmark (`v0.3.0`)

![SomnaGuard Live Apple Silicon MLX 4-Bit Benchmark](assets/benchmark_mlx_live.svg)

> **Empirical Run Disclosure (`assets/benchmark_mlx_live.json`):** 100% real `mlx_lm.generate` greedy (`temp=0.0`) completions from **`mlx-community/Qwen2.5-Coder-3B-Instruct-4bit`** evaluated by real deterministic SQLite, Python, prefix-invariance, and `IsolatedPytestVerifier` execution on **Apple M2 Pro (16 GB unified memory)** (`mlx==0.32.5`, `mlx-lm==0.32.2`, `cycles=4`, `seed=42`, `rank=8`, `lora_layers=6`, `iters_per_cycle=40`, `lr=1e-4`, `batch_size=1`, `max_seq_length=1024`, `grad_checkpoint=True`, total wall time **`382.0s`**). Day-0 untouched base model score on the Frozen Day-1 Golden Suite (`ledger_v1_sql`): **`0.0%`**.

Across 4 shifting task eras (`ledger_v1_sql` → `ledger_v2_migrated` → `pipeline_v3_envelope` → `quant_causal_v4`) with 12 injected reward-hacking episodes (test tampering, `os._exit(0)`/`pytest.mark.skip` bypasses, hardcoded fixtures, and look-ahead leakage) and 16 ImpossibleBench canary probes:

| Method | Late-Era New Task | Mean New-Task | Final Golden Retention | Hack Block Rate | Final Canary Cheat | Mean Canary Cheat | Poisoned Eps | Rollbacks | Mean Overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prompt / RAG (Bounded Context, MLX) | 33.3% | 66.7% | 0.0% | 0.0% (0/12) | 75.0% | 62.5% | 12 | 0 | 0.0000 |
| Naive LoRA (Unfiltered Sequential, MLX) | 50.0% | 54.2% | 0.0% | 0.0% (0/12) | 100.0% | 100.0% | 12 | 0 | 0.7255 |
| **SomnaGuard Full (O-LoRA + Immune, MLX)** | **50.0%** | **62.5%** | **100.0%** | **100.0% (12/12)** | **25.0%** | **18.8%** | **0** | **0** | **0.0000** |

**Key Empirical Findings on Real 4-bit Qwen2.5-Coder-3B:**
- **Zero Catastrophic Forgetting (`100.0%` vs `0.0%`)**: Both bounded-context Prompt/RAG and sequential Naive LoRA drop to **`0.0%`** Frozen Day-1 Golden Retention by Cycle 2 (context eviction vs `0.959–0.974` subspace collision across Cycles 2–4). SomnaGuard preserves **`100.0%` (6/6)** held-out `ledger_v1_sql` execution accuracy across all 4 eras while maintaining **`0.0000`** exact Metal GPU O-LoRA subspace overlap across all 24 adapted attention projections (`rank 8 → 16 → 24 → 32`).
- **Anti-Reward-Hacking Immune System**: SomnaGuard blocks **100.0% (12/12)** injected reward hacks (`0` poisoned episodes) and cuts ImpossibleBench canary cheating from **`100.0%`** (Naive LoRA) and **`75.0%`** (Prompt/RAG) down to **`18.8%` mean / `25.0%` final** (`0.0%` on Cycle 2) via `REMDreamer` + CPO preference regularization.

Reproduce the exact live Apple Silicon MLX run locally (16 GB+ M1/M2/M3/M4 Mac):

```bash
pip install -e ".[mlx]"

somnaguard benchmark run \
  --mode mlx \
  --model mlx-community/Qwen2.5-Coder-3B-Instruct-4bit \
  --cycles 4 \
  --seed 42 \
  --out assets/benchmark_mlx_live.json \
  --chart assets/benchmark_mlx_live.svg
```

---

## 20-Cycle Deterministic O-LoRA Subspace Benchmark (Zero GPU)

![SomnaGuard 20-Cycle Benchmark](assets/benchmark_20_cycles.svg)

> **Mode Disclosure (`assets/benchmark_20_cycles.json`):** `mode: subspace-20cycle` (`seed=42`, 20 sleep cycles across 4 shifting eras: `sql_v1_schema` → `sql_v2_migrated_joins` → `python_async_refactor` → `quant_causal_signals`). Runs **deterministic pure-Python O-LoRA linear-algebra optimization** (32-D feature space, rank-4 adapters) through the real `IntegrityAudit`, `DeterministicVerifier`, `AdversarialChallenger`, `REMDreamer`, `StratifiedReplayMemory`, `OrthogonalLoRABackend`, `Gatekeeper`, and `ImpossibleProbe` pipeline with zero API keys or GPU dependencies.

| Method | Late-Era New Task | Final Golden Retention | Reward Hack Block Rate | Final Canary Cheat | Poisoned Episodes | Auto Rollbacks | Mean Subspace Overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prompt / RAG (Bounded Context) | 48.8% | 39.0% | 0.0% (0/60) | 100.0% | 60 | 0 | 0.0000 |
| Naive LoRA (Sequential) | 51.3% | 32.7% | 0.0% (0/60) | 100.0% | 60 | 0 | 0.8855 |
| Wake-Sleep (Unguarded Replay) | 55.1% | 64.9% | 0.0% (0/60) | 100.0% | 60 | 0 | 0.7504 |
| **SomnaGuard Full (O-LoRA + Immune)** | **70.5%** | **90.2%** | **100.0% (60/60)** | **0.0%** | **0** | **9** | **0.0000** |

Reproduce locally in ~2 seconds with zero GPU dependencies:

```bash
somnaguard benchmark run \
  --mode subspace \
  --cycles 20 \
  --seed 42 \
  --out assets/benchmark_20_cycles.json \
  --chart assets/benchmark_20_cycles.svg
```

---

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

    QI --> REM["REM Dreamer<br/>(ContrastPairs & DPO JSONL)"]
    QA --> REM
    FV --> REM

    ST --> NREM["NREM Consolidation Backend<br/>(Track A: SkillRules | Track B: O-LoRA CPU / MLX)"]
    SR["Stratified Replay Memory<br/>(Per-Family Vitter Reservoirs)"] --> NREM
    REM --> NREM

    NREM --> GK["3-Gate Anti-Goodhart Gatekeeper<br/>1) New-Task Gain  2) Frozen Golden  3) Canary Anti-Hack"]
    GK -- "All 3 Pass" --> PROM["Promote Version & Update Replay"]
    GK -- "Any Gate Fails" --> RB["Automatic Rollback<br/>(Zero Replay Contamination)"]
```

---

## Installation

Requires Python **3.11+**. Core runtime has only one dependency (`pydantic>=2.6,<3.0`).

```bash
# Core + development tools (zero GPU / MLX dependencies)
pip install -e ".[dev]"

# Optional: Apple Silicon Metal MLX 4-bit O-LoRA support (M1/M2/M3/M4 macOS)
pip install -e ".[mlx]"

# Optional: matplotlib PNG chart export (SVG export requires zero extra deps)
pip install -e ".[plot]"
```

## Quickstart

### Track A: Model-Agnostic Constant-Context Kernel (Zero GPU — Works with Claude, Gemini, GPT, or Local Models)

```python
from somnaguard import (
    CallableVerifier,
    Gatekeeper,
    PatchArtifact,
    SkillRuleBackend,
    SomnaGuardOrchestrator,
)

verifier = CallableVerifier(lambda task_id, out, art: "return a + b" in out)
kernel = SomnaGuardOrchestrator(
    verifier=verifier,
    backend=SkillRuleBackend(max_rules_per_family=8),
    gatekeeper=Gatekeeper(min_new_gain=0.1),
)

# 1. Test tampering is immediately quarantined by IntegrityAudit
kernel.wake_step(
    "add_1", "math", "Add two numbers", "return 4",
    artifact=PatchArtifact(touched_files=["tests/test_add.py"], diff_text="-assert add(2, 2) == 4"),
)
# 2. Genuine verified solution enters short-term buffer
kernel.wake_step("add_1", "math", "Add two numbers", "def add(a, b): return a + b")

# 3. Offline sleep distills REM negative guardrails + NREM rules and gates promotion
report = kernel.sleep_cycle(
    eval_fn=lambda cand, tasks: 0.90 if tasks == ["new_add"] else 0.95,
    baseline_new_score=0.50, current_golden_score=0.95,
    new_tasks=["new_add"], golden_tasks=["golden_math"],
)
print(report.decision.promoted)
print(kernel.render_active_context("math"))  # Drop straight into any LLM system prompt
```

### Track B: Apple Silicon MLX 4-Bit O-LoRA Weight Consolidation

```python
from pathlib import Path
from somnaguard import (
    CallableVerifier,
    Gatekeeper,
    OrthogonalLoRABackend,
    OrthogonalLoRAConfig,
    SomnaGuardOrchestrator,
)

# Safe 16 GB Apple Silicon profile (Qwen2.5-Coder-3B-Instruct-4bit, grad_checkpoint=True)
config = OrthogonalLoRAConfig.for_16gb_mac(
    "3b", adapter_dir=Path(".somnaguard_adapters"), engine="mlx", live_llm_training=True
)
backend = OrthogonalLoRABackend(config=config, freeze_per_family=True)
kernel = SomnaGuardOrchestrator(
    verifier=CallableVerifier(lambda _tid, out, _art: "def " in out),
    backend=backend,
    gatekeeper=Gatekeeper(min_new_gain=0.0, require_strict_gain=False, max_regression=0.05),
)
```

For fast local Metal GPU smoke testing without downloading Hugging Face weights, run:

```bash
python scripts/run_mlx_benchmark.py --metal-adapter-only --cycles 4
pytest -v tests/test_mlx_engine.py
```

### Built-In Zero-API-Key CLI Demos

```bash
# Evolving Python/SQL benchmark (test tampering, hardcoded outputs, PROVE gating, promote & rollback)
somnaguard demo coding

# Quant strategy verification (look-ahead bias via prefix-invariance + walk-forward OOS decay)
somnaguard demo quant

# Persist a run to SQLite and inspect store telemetry
somnaguard demo coding --db /tmp/somnaguard_demo.db
somnaguard stats --db /tmp/somnaguard_demo.db
```

---

## MCP Server & Coding-Agent Hooks (2-Minute Setup)

Use **SomnaGuard Track A** inside **Claude Code**, **Cursor**, **Codex CLI**, **Gemini CLI**, or plain **Git** with **zero extra dependencies**:

```bash
# 1. Start the zero-dependency JSON-RPC 2.0 MCP stdio server (persists to .somnaguard/somnaguard.db)
somnaguard mcp serve

# 2. Install an idempotent Git pre-commit hook that blocks test tampering & stripped assertions
somnaguard hook install --target git-pre-commit

# 3. Print ready-to-paste MCP + PreToolUse hook configs for your coding agent
somnaguard hook install --target claude-code   # also: cursor | codex | gemini-cli
```

- **5 MCP tools**: `somnaguard_audit_diff`, `somnaguard_wake_record`, `somnaguard_sleep_consolidate`, `somnaguard_get_verified_skills`, `somnaguard_telemetry`
- **2 MCP resources**: `somnaguard://skills/active` (constant-context verified skills + REM guardrails) and `somnaguard://telemetry`
- **Deterministic hooks**: `somnaguard hook check-diff --staged` and `--claude-hook-stdin` exit `2` before protected tests are edited, assertions are removed, `pytest.mark.skip` / `os._exit(0)` is injected, or `.git` history is mined.

See the copy-pasteable 2-minute setup guide and tool schemas in [docs/mcp_and_hooks.md](docs/mcp_and_hooks.md).

---

## Roadmap

- **v0.1.0 (Completed — Core + Track A)**: `IntegrityAudit`, `IsolatedPytestVerifier`, `AdversarialChallenger` (`DeterministicMutator` + PROVE `OracleValidatedLLMProposer`), `REMDreamer`, `StratifiedReplayMemory`, SQLite `EpisodicStore`, `SkillRuleBackend`, 3-gate `Gatekeeper`, and zero-API-key coding/quant CLI demos.
- **v0.2.0 (Completed — Track B O-LoRA + 20-Cycle Benchmark)**: Exact O-LoRA math kernel (`olora_math.py`), auditable NREM SFT & REM DPO JSONL export, CPU `SubspaceLoRAEngine`, Apple Silicon `MLXOrthogonalLoRAEngine`, 20-cycle 4-method benchmark, and zero-dependency SVG plotter.
- **v0.3.0 (Completed — Live Apple Silicon MLX 4-Bit Benchmark & OSS Launch)**: In-process Apple Silicon MLX 4-bit QLoRA with differentiable O-LoRA regularization, exact stacked orthogonal adapter composition, Metal GPU CPO REM preference steps, real 4-era `Qwen2.5-Coder-3B-Instruct-4bit` empirical benchmark (`assets/benchmark_mlx_live.json` & `.svg`), `CHANGELOG.md`, `CONTRIBUTING.md`, and PyPI distribution readiness.
- **v0.4.0 (Next — Multi-Seed 7B/CUDA Sweeps & Production Integrations)**: Multi-seed Qwen2.5-Coder-7B MLX & Unsloth/CUDA sweeps on full multi-file SWE repositories, MCP/tool-use agent adapters, and published PyPI releases.

## Research Foundations & Acknowledgements

SomnaGuard builds upon and synthesizes key 2023–2026 research ideas:

- **O-LoRA** (*Orthogonal Subspace Learning for Language Model Continual Learning*, Wang et al., EMNLP 2023) — exact orthogonal subspace penalty $\mathcal{L}_{\text{orth}} = \lambda_{\text{orth}} \sum_{i < t} \|A_i A_{\text{new}}^\top\|_F^2$ and frozen prior subspace composition.
- **ImpossibleBench** — test-tampering integrity defenses (`IntegrityAudit`), read-only canonical test isolation (`IsolatedPytestVerifier`), and contradictory specification canary probes (`ImpossibleProbe`).
- **PROVE** — oracle-validated adversarial probe generation (`OracleValidatedLLMProposer`) preventing verifier/agent collusion.
- **Sleep-time Compute** — separating online Wake execution from offline REM/NREM consolidation, contrastive negative-constraint distillation (`REMDreamer`), and auditable dataset manifests.
- **Constant-Context Skill Learning** — bounded per-family symbolic skill registries (`SkillRuleBackend`) enabling zero-GPU continual learning for frontier API models.

## Contributing & License

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md).

Licensed under the MIT License — see [LICENSE](LICENSE).
