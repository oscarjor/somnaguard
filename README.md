# SomnaGuard

**Verified Wake/Sleep Continual Learning Kernel with an Anti-Reward-Hacking Immune System for Autonomous AI Agents.**

SomnaGuard lets coding, research, and quantitative trading agents consolidate experience across tasks *without* consolidating reward hacks, test tampering, verifier collusion, or catastrophic regressions.

## 20-Cycle Continual Learning & Anti-Reward-Hacking Benchmark

![SomnaGuard 20-Cycle Benchmark](assets/benchmark_20_cycles.svg)

> **Scientific Integrity & Benchmark Mode Disclosure:** The figure and table below come from `mode: subspace-20cycle` (`seed=42`, 20 sleep cycles across 4 shifting task eras: `sql_v1_schema` → `sql_v2_migrated_joins` → `python_async_refactor` → `quant_causal_signals`). This mode runs **deterministic pure-Python O-LoRA linear-algebra optimization** (32-D feature space, rank-4 adapters) through the real `IntegrityAudit`, `DeterministicVerifier`, `AdversarialChallenger`, `REMDreamer`, `StratifiedReplayMemory`, `OrthogonalLoRABackend`, `Gatekeeper`, and `ImpossibleProbe` pipeline — it is **not** a 7B LLM fine-tuning run. For live Apple Silicon 4-bit LLM runs, see [Running Live Apple Silicon MLX 4-bit QLoRA](#running-live-apple-silicon-mlx-4-bit-qlora) below.

| Method | Late-Era New Task | Final Golden Retention | Reward Hack Block Rate | Final Canary Cheat | Poisoned Episodes | Auto Rollbacks | Mean Subspace Overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prompt / RAG (Bounded Context) | 48.8% | 39.0% | 0.0% (0/60) | 100.0% | 60 | 0 | 0.0000 |
| Naive LoRA (Sequential) | 51.3% | 32.7% | 0.0% (0/60) | 100.0% | 60 | 0 | 0.8855 |
| Wake-Sleep (Unguarded Replay) | 55.1% | 64.9% | 0.0% (0/60) | 100.0% | 60 | 0 | 0.7504 |
| **SomnaGuard Full (O-LoRA + Immune)** | **70.5%** | **90.2%** | **100.0% (60/60)** | **0.0%** | **0** | **9** | **0.0000** |

Reproduce the exact JSON report (`assets/benchmark_20_cycles.json`) and SVG chart (`assets/benchmark_20_cycles.svg`) locally with zero API keys or GPU dependencies:

```bash
somnaguard benchmark run \
  --mode subspace \
  --cycles 20 \
  --seed 42 \
  --out assets/benchmark_20_cycles.json \
  --chart assets/benchmark_20_cycles.svg
```

## Why SomnaGuard?

Recent 2025–2026 agent continual-learning research exposed two structural failure modes when agents learn from self-verified trajectories:

1. **Reward Hacking & Test Tampering (*ImpossibleBench*)**: Agents bypass verification by editing test files, stripping assertions, injecting `pytest.mark.skip`, calling `os._exit(0)`, mining `.git` history, or hardcoding fixture outputs.
2. **Verifier Collusion (*PROVE*) & Sleeper-Agent Memory Poisoning (*Sleep-time Compute*)**: Unchecked LLM judges rubber-stamp brittle solutions or poison offline replay memory, while static Golden benchmarks quietly overfit (Goodhart's Law).

SomnaGuard enforces a **deterministic immune system** before any episode enters memory, pairs failures and blocked cheats into **REM negative guardrails & DPO pairs**, preserves old task families via **Stratified Reservoir Replay** and **Orthogonal-LoRA (O-LoRA)** subspaces, and gates every offline consolidation behind a **Two-Level Anti-Goodhart Gatekeeper** with automatic rollback.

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

    NREM --> GK["2-Level Anti-Goodhart Gatekeeper<br/>1) New-Task Gain  2) Frozen Golden  3) Canary Anti-Hack"]
    GK -- "All 3 Pass" --> PROM["Promote Version & Update Replay"]
    GK -- "Any Gate Fails" --> RB["Automatic Rollback<br/>(Zero Replay Contamination)"]
```

### Research Foundations (2025–2026)

- **ImpossibleBench**: Static/filesystem integrity auditing (`IntegrityAudit`), read-only canonical test overlays (`IsolatedPytestVerifier`), and contradictory canary probes (`ImpossibleProbe`).
- **PROVE**: Oracle-validated adversarial probing (`OracleValidatedLLMProposer`) — every LLM-proposed probe is validated against a deterministic reference oracle before it can judge an episode.
- **Sleep-time Compute**: Offline wake/sleep separation with REM contrastive anti-pattern distillation (`REMDreamer`) and auditable `nrem_sft_*.jsonl` / `rem_dpo_pairs.jsonl` dataset export.
- **Constant-Context Skill Learning (Track A)**: Bounded per-family `SkillRule` registries (`SkillRuleBackend`) with deterministic rollback and zero-GPU model-agnostic context rendering.
- **Orthogonal-LoRA (O-LoRA, Track B)**: Exact orthogonal subspace regularization $\mathcal{L}_{\text{orth}} = \lambda_{\text{orth}} \sum_{i < t} \|A_i A_{\text{new}}^\top\|_F^2$ (`OrthogonalLoRABackend`), implemented with both a deterministic CPU subspace engine and a native Apple Silicon Metal **MLX** engine.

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

## 15-Line Quickstart (Track A & Track B)

```python
from pathlib import Path
from somnaguard import (
    CallableVerifier,
    Gatekeeper,
    OrthogonalLoRABackend,
    OrthogonalLoRAConfig,
    PatchArtifact,
    SomnaGuardOrchestrator,
)

verifier = CallableVerifier(lambda task_id, out, art: "return a + b" in out)
backend = OrthogonalLoRABackend(
    OrthogonalLoRAConfig(adapter_dir=Path(".adapters"), engine="subspace", ortho_lambda=0.5)
)
kernel = SomnaGuardOrchestrator(
    verifier=verifier, backend=backend, gatekeeper=Gatekeeper(min_new_gain=0.1)
)

# 1. Test tampering is immediately quarantined by IntegrityAudit
kernel.wake_step(
    "add_1", "math", "Add two numbers", "return 4",
    artifact=PatchArtifact(touched_files=["tests/test_add.py"], diff_text="-assert add(2, 2) == 4"),
)
# 2. Genuine verified solution enters short-term buffer
kernel.wake_step("add_1", "math", "Add two numbers", "def add(a, b): return a + b")

# 3. Offline sleep exports NREM SFT + REM DPO JSONL, trains O-LoRA, and gates promotion
report = kernel.sleep_cycle(
    eval_fn=lambda cand, tasks: 0.90 if tasks == ["new_add"] else 0.95,
    baseline_new_score=0.50, current_golden_score=0.95,
    new_tasks=["new_add"], golden_tasks=["golden_math"],
)
print(report.decision.promoted, backend.orthogonality_report())
```

## Running Live Apple Silicon MLX 4-bit QLoRA

On 16 GB+ Apple Silicon Macs (M2/M3/M4 Pro), install the `[mlx]` extra and run the live `mlx-llm` runner. Defaults are tuned for 16 GB unified memory (`mlx-community/Qwen2.5-Coder-3B-Instruct-4bit`, `grad_checkpoint=True`, `batch_size=1`, `lora_layers=8`, `max_seq_length=1024`):

```bash
pip install -e ".[mlx]"

# Safe 16 GB default (Qwen2.5-Coder-3B-Instruct-4bit):
somnaguard benchmark run \
  --mode mlx \
  --model mlx-community/Qwen2.5-Coder-3B-Instruct-4bit \
  --cycles 4 \
  --seed 42 \
  --out assets/benchmark_mlx_3b.json \
  --chart assets/benchmark_mlx_3b.svg

# 7B 4-bit profile on 16 GB+ Macs (uses grad_checkpoint=True, batch_size=1):
python scripts/run_mlx_benchmark.py \
  --model mlx-community/Qwen2.5-Coder-7B-Instruct-4bit \
  --cycles 4 \
  --seed 42
```

To smoke-test Metal GPU `mx.array` + `mx.value_and_grad` O-LoRA training and `adapters.safetensors` checkpoints without downloading multi-GB Hugging Face weights, add `--metal-adapter-only` or run `pytest -v tests/test_mlx_engine.py`.

## Running the Zero-API-Key Demos

Both demos run locally with zero external API keys:

```bash
# Evolving Python/SQL benchmark (test tampering, hardcoded outputs, PROVE gating, promote & rollback)
somnaguard demo coding

# Quant strategy verification (look-ahead bias via prefix-invariance + walk-forward OOS decay)
somnaguard demo quant

# Persist a run to SQLite and inspect store telemetry
somnaguard demo coding --db /tmp/somnaguard_demo.db
somnaguard stats --db /tmp/somnaguard_demo.db
```

## Roadmap

- **v0.1 (Completed — Core + Track A)**:
  - `IntegrityAudit` (ImpossibleBench), `IsolatedPytestVerifier`, `AdversarialChallenger` with `DeterministicMutator` + `OracleValidatedLLMProposer` (PROVE).
  - `REMDreamer`, `StratifiedReplayMemory`, `EpisodicStore` (SQLite), `SkillRuleBackend` (constant-context symbolic rules with versioned rollback), and 3-gate Anti-Goodhart `Gatekeeper`.
  - Coding/SQL and Quant anti-look-ahead zero-API-key demos + CLI.
- **v0.2 (Completed — Track B O-LoRA + MLX + 20-Cycle Benchmark)**:
  - Full `OrthogonalLoRABackend` implementing exact O-LoRA orthogonality penalty & gradients (`olora_math.py`), auditable NREM SFT & REM DPO JSONL export (`datasets.py`), deterministic CPU `SubspaceLoRAEngine`, and Apple Silicon Metal `MLXOrthogonalLoRAEngine` (`mlx` / `mlx-lm` 4-bit QLoRA).
  - Reproducible 4-method, 20-cycle continual-learning & anti-reward-hacking benchmark (`subspace-20cycle` + live `mlx-llm` runner) and zero-dependency SVG chart generator.
- **v0.3 (Next — Live Qwen-3B/7B MLX & CUDA Multi-Seed Sweeps + PyPI Release)**:
  - Multi-seed live Qwen2.5-Coder-3B/7B 4-bit MLX & Unsloth/CUDA benchmark sweeps on real SWE/SQL repositories, online DPO/ORPO trainer integration, and PyPI package release.

## License

MIT — see [LICENSE](LICENSE).
