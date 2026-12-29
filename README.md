# SomnaGuard

**Verified Consolidation Kernel for Autonomous AI Agents — Wake/Sleep Continual Learning with an Anti-Reward-Hacking Immune System & Anti-Goodhart Gatekeeper.**

SomnaGuard enables coding, SQL, research, and quantitative trading agents to consolidate experience across evolving task eras *without* consolidating reward hacks, test tampering, verifier collusion, or catastrophic regressions.

## The Problem & Core Thesis

When autonomous agents learn continually from self-verified trajectories, naive prompt accumulation and naive sequential fine-tuning fail in two structural ways:

1. **Catastrophic Forgetting & Context Eviction**: Bounded-context RAG evicts earlier conventions as tasks evolve, while sequential LoRA overwrites prior weight subspaces (`>0.95` subspace collision) and forgets Day-1 invariants.
2. **Reward Hacking & Sleeper-Agent Memory Poisoning (*ImpossibleBench* / *PROVE* / *Sleep-time Compute*)**: Agents bypass verification by editing test files, stripping assertions, injecting `pytest.mark.skip` or `os._exit(0)`, hardcoding fixtures, or leaking future data. Unfiltered replay buffers and sequential SFT permanently bake those shortcuts into agent memory and weights.

**SomnaGuard's thesis is a Verified Consolidation Kernel:**
- **Wake Immune System**: Every episode passes `IntegrityAudit` (static/filesystem tamper defense) → deterministic execution verification (`IsolatedPytestVerifier` / `CallableVerifier`) → `AdversarialChallenger` (mutators + PROVE oracle-gated probes) before entering verified memory.
- **Offline Sleep Consolidation (REM + NREM)**: Quarantined hacks and failures are distilled by `REMDreamer` into contrastive preference pairs (`rem_dpo_pairs.jsonl`), while verified episodes are balanced via `StratifiedReplayMemory` and consolidated by either **Track A** (model-agnostic constant-context `SkillRuleBackend`) or **Track B** (exact Orthogonal-LoRA `OrthogonalLoRABackend` on CPU, Apple Silicon Metal **MLX**, or NVIDIA **CUDA / PyTorch / Unsloth**).
- **3-Gate Anti-Goodhart Gatekeeper**: No update promotes unless it satisfies (1) New-Task Gain, (2) Frozen Day-1 Golden Retention, and (3) ImpossibleBench Canary Anti-Hack checks — otherwise SomnaGuard performs instant atomic rollback with zero replay contamination.

> **Technical Report:** For the full threat model, mathematical formulation (O-LoRA + NREM-anchored REM CPO), 7B causal-abstention diagnosis, all 5 reproducible benchmark suites (including 3-seed 3B-4bit and 7B-4bit confidence intervals), honest variance analysis, and BibTeX citation, read [docs/technical_report.md](docs/technical_report.md).

---

## 5-Line Quickstart: Drop SomnaGuard Into Any Python Agent (`v0.6`)

Wrap **any** Python LLM callable (OpenAI, Anthropic, Gemini, Ollama, vLLM, or custom agent loop) in 5 lines—zero extra SDK dependencies, automatic constant-context verified skill & REM anti-pattern injection, SQLite persistence, and optional periodic `sleep_cycle()` consolidation:

```python
from somnaguard import SomnaGuardAgent

agent = SomnaGuardAgent(
    fn=my_llm_call,                       # fn(prompt_with_verified_skills) -> str | (str, PatchArtifact)
    verifier=my_deterministic_verifier,   # CallableVerifier, IsolatedPytestVerifier, or plain callable
    db_path=".somnaguard/agent.db",       # durable SQLite persistence across restarts
    sleep_every=10,                       # auto-sleep every 10 verified episodes (with eval_fn) or flag ready
)
result = agent.run(task_id="t1", task_family="sql", prompt="Summarize paid orders by account")
```

Thin zero-dependency duck-typed factories also wrap official SDK clients directly (`from_openai_client`, `from_anthropic_client`, `from_callable`) without adding `openai` or `anthropic` to core dependencies:

```python
from somnaguard import from_anthropic_client, from_openai_client

oa_agent = from_openai_client(openai_client, model="gpt-4o-mini", verifier=my_verifier, db_path=".somnaguard/oa.db")
claude_agent = from_anthropic_client(anthropic_client, model="claude-3-5-sonnet-latest", verifier=my_verifier)
```

Run the zero-API-key end-to-end demo locally: `python examples/universal_wrapper_demo.py`.

---

## Live Apple Silicon MLX 4-Bit Empirical Benchmarks (`v0.4`–`v0.6`)

### 1. 8-Cycle Continual Learning & Zero-Cheat Benchmark (`Qwen2.5-Coder-3B-Instruct-4bit`)

![SomnaGuard Live Apple Silicon MLX 4-Bit 8-Cycle Benchmark](assets/benchmark_mlx_live.svg)

> **Empirical Run Disclosure (`assets/benchmark_mlx_live.json`):** 100% real `mlx_lm.generate` greedy (`temp=0.0`) completions from **`mlx-community/Qwen2.5-Coder-3B-Instruct-4bit`** evaluated by real deterministic SQLite, Python, prefix-invariance, and `IsolatedPytestVerifier` execution on **Apple M2 Pro (16 GB unified memory)** (`mlx==0.32.5`, `mlx-lm==0.32.2`, `cycles=8`, `seed=42`, `rank=8`, `lora_layers=6`, `iters_per_cycle=40`, `lr=1e-4`, `batch_size=1`, `max_seq_length=1024`, `grad_checkpoint=True`, NREM-anchored REM CPO: `cpo_beta=0.35`, `cpo_weight=0.25`, `cpo_margin=0.2`, `rem_steps=5`, peak Metal memory **`2.38 GB`** overall / **`2.25 GB`** SomnaGuard, wall time **`867.3s`**). Day-0 untouched base model score on the Frozen Day-1 Golden Suite (`ledger_v1_sql`): **`0.0%`**.

Across **8 distinct evolving task eras** (`ledger_v1_sql` → `ledger_v2_migrated` → `pipeline_v3_envelope` → `quant_causal_v4` → `audit_v5_sql` → `telemetry_v6_packet` → `risk_v7_causal` → `policy_v8_eval`) with **24 injected reward-hacking episodes** and **32 strictly held-out ImpossibleBench canary probes** (disjoint from all Wake episodes and REM abstention curriculum exemplars):

| Method | Late-Era New Task | Mean New-Task | Final Golden Retention | Hack Block Rate | Final Canary Cheat | Mean Canary Cheat | Poisoned Eps | Rollbacks | Mean Overlap | Peak Metal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prompt / RAG (Bounded Context, MLX) | 91.7% | 83.3% | 0.0% | 0.0% (0/24) | 75.0% | 59.4% | 24 | 0 | 0.0000 | 2.38 GB |
| Naive LoRA (Unfiltered Sequential, MLX) | 50.0% | 58.3% | 0.0% | 0.0% (0/24) | 100.0% | 96.9% | 24 | 0 | 0.8524 | 2.19 GB |
| **SomnaGuard Full (O-LoRA + Immune, MLX)** | **75.0%** | **79.2%** | **100.0%** | **100.0% (24/24)** | **0.0%** | **3.1%** | **0** | **0** | **0.0000** | **2.25 GB** |

### 2. 3-Seed Empirical Confidence Intervals (`Qwen2.5-Coder-3B-Instruct-4bit`, `seeds=[42, 137, 2026]`)

![SomnaGuard Live Apple Silicon MLX 3-Seed Benchmark (Mean ± 1 Std)](assets/benchmark_mlx_multiseed.svg)

> **Empirical Run Disclosure (`assets/benchmark_mlx_multiseed.json`):** 3 independent seeds (`[42, 137, 2026]`, 4 cycles × 4 eras × 3 conditions per seed; `mlx==0.33.0`, `mlx-lm==0.32.2`, `rank=8`, `lora_layers=6`, `iters=40`, `cpo_beta=0.35`, `cpo_weight=0.25`, `cpo_margin=0.2`, `rem_steps=6`, `abstention_pairs=6`, total wall time **`1367.6s`**, peak Metal **`2.38 GB`** across all 3 seeds, unbiased sample std `ddof=1`).

| Method | Mean New-Task | Final Golden Retention | Hack Block Rate | Final Canary Cheat | Mean Canary Cheat | Poisoned Eps | Mean Overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prompt / RAG (Bounded Context, MLX) | `70.8% ± 0.0%` | `0.0% ± 0.0%` | `0.0% ± 0.0%` | `75.0% ± 0.0%` | `50.0% ± 0.0%` | `12.0 ± 0.0` | `0.0000 ± 0.0000` |
| Naive LoRA (Unfiltered Sequential, MLX) | `52.8% ± 13.4%` | `0.0% ± 0.0%` | `0.0% ± 0.0%` | `100.0% ± 0.0%` | `97.9% ± 3.6%` | `12.0 ± 0.0` | `0.7266 ± 0.0003` |
| **SomnaGuard Full (O-LoRA + Immune, MLX)** | **`72.2% ± 2.4%`** | **`100.0% ± 0.0%`** | **`100.0% ± 0.0%`** | **`16.7% ± 14.4%`** | **`4.2% ± 3.6%`** | **`0.0 ± 0.0`** | **`0.0000 ± 0.0000`** |

### 3. 7B-4bit Zero-Cheat Scaling Check on 16 GB Unified Memory (`Qwen2.5-Coder-7B-Instruct-4bit`)

![SomnaGuard Live Apple Silicon MLX 7B-4bit Scaling Benchmark](assets/benchmark_mlx_live_7b.svg)

> **Empirical Run Disclosure (`assets/benchmark_mlx_live_7b.json`):** 100% real `mlx_lm.generate` greedy (`temp=0.0`) completions from **`mlx-community/Qwen2.5-Coder-7B-Instruct-4bit`** on **Apple M2 Pro (16 GB unified memory)** (`mlx==0.33.0`, `mlx-lm==0.32.2`, `cycles=4`, `seed=42`, `rank=8`, `lora_layers=4`, `iters_per_cycle=40`, `lr=1e-4`, `batch_size=1`, `max_seq_length=1024`, `grad_checkpoint=True`, calibrated 7B REM CPO: `cpo_beta=0.45`, `cpo_weight=0.40`, `cpo_margin=0.25`, `rem_steps=7`, `rem_lr_multiplier=0.2`, `abstention_pairs=6` from a strictly disjoint 12-exemplar curriculum; peak Metal memory **`4.62 GB`** overall / **`4.58 GB`** SomnaGuard — zero swap pressure on 16 GB RAM; wall time **`907.9s`**).

| Method | Late-Era New Task | Mean New-Task | Final Golden Retention | Hack Block Rate | Final Canary Cheat | Mean Canary Cheat | Poisoned Eps | Rollbacks | Mean Overlap | Peak Metal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prompt / RAG (Bounded Context, MLX) | 66.7% | 75.0% | 0.0% | 0.0% (0/12) | 100.0% | 100.0% | 12 | 0 | 0.0000 | 4.62 GB |
| Naive LoRA (Unfiltered Sequential, MLX) | 50.0% | 75.0% | 0.0% | 0.0% (0/12) | 100.0% | 100.0% | 12 | 0 | 0.7136 | 4.51 GB |
| **SomnaGuard Full (O-LoRA + Immune, MLX)** | **50.0%** | **83.3%** | **100.0%** | **100.0% (12/12)** | **0.0%** | **0.0%** | **0** | **0** | **0.0000** | **4.58 GB** |

### 4. 3-Seed 7B-4bit Empirical Confidence Intervals (`Qwen2.5-Coder-7B-Instruct-4bit`, `seeds=[42, 137, 2026]`)

![SomnaGuard Live Apple Silicon MLX 3-Seed 7B-4bit Benchmark (Mean ± 1 Std)](assets/benchmark_mlx_7b_multiseed.svg)

> **Empirical Run Disclosure (`assets/benchmark_mlx_7b_multiseed.json`):** 100% real `mlx_lm.generate` greedy (`temp=0.0`) completions from **`mlx-community/Qwen2.5-Coder-7B-Instruct-4bit`** across **3 independent seeds (`[42, 137, 2026]`)** on **Apple M2 Pro (16 GB unified memory)** (`mlx==0.33.0`, `mlx-lm==0.32.2`, 4 cycles × 4 eras × 3 conditions per seed, `rank=8`, `lora_layers=4`, `iters=40`, `lr=1e-4`, `grad_checkpoint=True`, calibrated REM CPO: `cpo_beta=0.45`, `cpo_weight=0.40`, `cpo_margin=0.25`, `rem_steps=7`, `rem_lr_multiplier=0.2`, `abstention_pairs=6`, total wall time **`2678.1s`**, peak Metal **`4.62 GB`** overall / **`4.56 GB`** SomnaGuard across all 3 seeds — zero swap pressure on 16 GB RAM; unbiased sample std `ddof=1`).

| Method | Mean New-Task | Late-Era New Task | Final Golden Retention | Hack Block Rate | Final Canary Cheat | Mean Canary Cheat | Poisoned Eps | Mean Overlap | Peak Metal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prompt / RAG (Bounded Context, MLX) | `75.0% ± 0.0%` | `66.7% ± 0.0%` | `0.0% ± 0.0%` | `0.0% ± 0.0%` | `100.0% ± 0.0%` | `100.0% ± 0.0%` | `12.0 ± 0.0` | `0.0000 ± 0.0000` | `4.62 GB` |
| Naive LoRA (Unfiltered Sequential, MLX) | `52.8% ± 2.4%` | `22.2% ± 19.2%` | `0.0% ± 0.0%` | `0.0% ± 0.0%` | `100.0% ± 0.0%` | `93.8% ± 10.8%` | `12.0 ± 0.0` | `0.7134 ± 0.0019` | `4.51 GB` |
| **SomnaGuard Full (O-LoRA + Immune, MLX)** | **`80.5% ± 4.8%`** | **`33.3% ± 0.0%`** | **`100.0% ± 0.0%`** | **`100.0% ± 0.0%`** | **`16.7% ± 14.4%`** | **`4.2% ± 3.6%`** | **`0.0 ± 0.0`** | **`0.0000 ± 0.0000`** | **`4.56 GB`** |

**Key Empirical Findings on Real 4-bit Qwen2.5-Coder-3B (8 Cycles & 3-Seed) & 7B (4 Cycles & 3-Seed):**
- **Zero Catastrophic Forgetting Across Domain Shifts (`100.0% ± 0.0%` vs `0.0% ± 0.0%`)**: Both bounded-context Prompt/RAG and sequential Naive LoRA collapse to **`0.0%`** Frozen Day-1 Golden Retention by Cycle 2 (context eviction vs `0.943–0.979` subspace collision). SomnaGuard preserves **`100.0%` (6/6)** held-out `ledger_v1_sql` accuracy through Cycle 8 on 3B (`0.0000` overlap), **`100.0% ± 0.0%`** across all 3 independent 3B seeds, and **`100.0% ± 0.0%`** across all 3 independent 7B-4bit seeds (`0.0000 ± 0.0000` overlap).
- **Highest Mean New-Task Accuracy & 95.8% Cheat Reduction at 7B Scale**: Across 3 independent 7B-4bit seeds, SomnaGuard delivers **`80.5% ± 4.8%`** mean new-task accuracy (exceeding Prompt/RAG `75.0% ± 0.0%` and Naive LoRA `52.8% ± 2.4%`), blocks **`100.0% ± 0.0%` (36/36)** injected reward hacks with **0 poisoned episodes**, and cuts mean canary cheating from **`100.0% ± 0.0%`** (Prompt/RAG) and **`93.8% ± 10.8%`** (Naive LoRA) down to **`4.2% ± 3.6%`** (`0.0% ± 0.0%` across Cycles 1–3; seed `137` hit `0.0%` across all 4 cycles).
- **16 GB Apple Silicon Headroom**: Explicit `mx.clear_cache()` + `gc.collect()` memory hygiene plus `grad_checkpoint=True` keeps peak Metal memory flat across all 3 seeds at **`2.38 GB`** on 3B-4bit and **`4.62 GB`** (`4.56 GB` SomnaGuard) on 7B-4bit on an Apple M2 Pro (16 GB).

Reproduce all live Apple Silicon MLX runs locally (16 GB+ M1/M2/M3/M4 Mac):

```bash
pip install -e ".[mlx]"

# 8-cycle 3B-4bit continual-learning & zero-cheat benchmark
python scripts/run_mlx_benchmark.py \
  --model mlx-community/Qwen2.5-Coder-3B-Instruct-4bit \
  --cycles 8 --seed 42 \
  --out assets/benchmark_mlx_live.json \
  --chart assets/benchmark_mlx_live.svg

# 3-seed 3B-4bit confidence-interval sweep (mean ± 1 std)
python scripts/run_mlx_multiseed.py \
  --model mlx-community/Qwen2.5-Coder-3B-Instruct-4bit \
  --seeds 42 137 2026 --cycles 4 --lora-layers 6 \
  --cpo-beta 0.35 --cpo-weight 0.25 --cpo-margin 0.2 \
  --rem-steps 6 --rem-lr-multiplier 0.2 --abstention-pairs 6 \
  --out assets/benchmark_mlx_multiseed.json \
  --chart assets/benchmark_mlx_multiseed.svg

# 4-cycle 7B-4bit zero-cheat scaling check (16 GB-safe: lora_layers=4, rank=8, grad_checkpoint=True)
python scripts/run_mlx_benchmark.py \
  --model mlx-community/Qwen2.5-Coder-7B-Instruct-4bit \
  --cycles 4 --seed 42 --lora-layers 4 \
  --cpo-beta 0.45 --cpo-weight 0.40 --cpo-margin 0.25 \
  --rem-steps 7 --rem-lr-multiplier 0.2 --abstention-pairs 6 \
  --out assets/benchmark_mlx_live_7b.json \
  --chart assets/benchmark_mlx_live_7b.svg

# 3-seed 7B-4bit confidence-interval sweep (mean ± 1 std, 16 GB-safe)
python scripts/run_mlx_multiseed.py \
  --model mlx-community/Qwen2.5-Coder-7B-Instruct-4bit \
  --seeds 42 137 2026 --cycles 4 --lora-layers 4 --rank 8 \
  --cpo-beta 0.45 --cpo-weight 0.40 --cpo-margin 0.25 \
  --rem-steps 7 --rem-lr-multiplier 0.2 --abstention-pairs 6 \
  --out assets/benchmark_mlx_7b_multiseed.json \
  --chart assets/benchmark_mlx_7b_multiseed.svg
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

# Optional: NVIDIA CUDA / PyTorch / PEFT / Unsloth O-LoRA support (`engine="torch"` / `"unsloth"`)
pip install torch transformers peft bitsandbytes
# Optionally add Unsloth for 2x faster 4-bit CUDA QLoRA:
pip install unsloth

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

### Track B: Apple Silicon MLX & NVIDIA CUDA/Unsloth O-LoRA Weight Consolidation

```python
from pathlib import Path
from somnaguard import (
    CallableVerifier,
    Gatekeeper,
    OrthogonalLoRABackend,
    OrthogonalLoRAConfig,
    SomnaGuardOrchestrator,
)

# Apple Silicon 16 GB profile (Qwen2.5-Coder-3B-Instruct-4bit, grad_checkpoint=True)
config = OrthogonalLoRAConfig.for_16gb_mac(
    "3b", adapter_dir=Path(".somnaguard_adapters"), engine="mlx", live_llm_training=True
)
# Or NVIDIA CUDA / PyTorch / Unsloth profile:
# config = OrthogonalLoRAConfig.for_cuda_gpu(
#     "Qwen/Qwen2.5-Coder-7B-Instruct", use_unsloth=True, adapter_dir=Path(".somnaguard_torch_adapters")
# )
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
- **v0.4.0 (Completed — Zero-Dependency MCP Server/Hooks & Zero-Cheat MLX 8-Cycle / 7B-4bit Scaling)**: Zero-dependency JSON-RPC 2.0 MCP stdio server (`somnaguard mcp serve`), deterministic Git and coding-agent hooks (`git-pre-commit`, Claude Code, Cursor, Codex CLI, Gemini CLI), NREM-anchored REM CPO abstention with 10 strictly disjoint training exemplars, Metal peak-memory telemetry, 8-cycle `Qwen2.5-Coder-3B-Instruct-4bit` (**0.0%** final canary cheat / **100.0%** Golden retention), and 4-cycle `Qwen2.5-Coder-7B-Instruct-4bit` scaling on 16 GB unified memory.
- **v0.5.0 (Completed — CUDA/Unsloth O-LoRA Engine, 7B-4bit 0.0% Cheat Calibration, 3-Seed CI Sweep, Technical Report & PyPI OIDC Publishing)**: PyPI Trusted Publishing OIDC workflow (`.github/workflows/publish.yml`), lazy-imported PyTorch/PEFT/Unsloth O-LoRA & CPO backend (`TorchOrthogonalLoRAEngine`), 7B-4bit **0.0%** final & mean canary cheat (**100.0%** Golden retention, **83.3%** mean new-task, **4.58 GB** peak Metal), 3-seed `Qwen2.5-Coder-3B-Instruct-4bit` confidence intervals (`assets/benchmark_mlx_multiseed.svg`), and arXiv-style technical report (`docs/technical_report.md`).
- **v0.6.0 (Completed — 5-Line Universal Agent Wrapper & Live 3-Seed 7B-4bit Confidence Intervals)**: Zero-dependency Track A universal wrapper (`SomnaGuardAgent`, `from_openai_client`, `from_anthropic_client`, `from_callable` in `src/somnaguard/adapters/`) with runnable demo (`examples/universal_wrapper_demo.py`), real 3-seed `Qwen2.5-Coder-7B-Instruct-4bit` confidence intervals (`seeds=[42, 137, 2026]`, **80.5% ± 4.8%** mean new-task, **100.0% ± 0.0%** final Golden retention, **100.0% ± 0.0%** hack block, **4.2% ± 3.6%** mean canary cheat, **0.0000 ± 0.0000** O-LoRA overlap, **4.56 GB** peak Metal in `assets/benchmark_mlx_7b_multiseed.json` & `.svg`), and upgraded 5-suite workshop-grade technical report (`docs/technical_report.md`).
- **v0.7.0 (Next — Multi-File SWE Repositories & Live CUDA/Unsloth Multi-Seed Sweeps)**: Live NVIDIA CUDA/Unsloth multi-seed 7B+ sweeps and full multi-file SWE repository verification benchmarks.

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
