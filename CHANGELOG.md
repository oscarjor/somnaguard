# Changelog

All notable changes to **SomnaGuard** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.6.0] - 2026-12-28

### Added
- **5-Line Universal Track A Agent Wrapper (`src/somnaguard/adapters/`)**:
  - Added `SomnaGuardAgent` and `AgentRunResult` (`src/somnaguard/adapters/universal.py`, re-exported at top-level `somnaguard`) wrapping any callable `fn(prompt_with_verified_skills) -> str | tuple[str, PatchArtifact]` with automatic bounded verified-skill & REM anti-pattern context injection, 3-stage wake immune system (`IntegrityAudit` -> `DeterministicVerifier` -> `AdversarialChallenger`), durable SQLite persistence (`db_path`), and optional periodic auto-sleep (`sleep_every`).
  - Added zero-extra-dependency duck-typed client adapter factories (`from_openai_client`, `from_anthropic_client`, `from_callable`) via structural `typing.Protocol` definitions (core runtime dependency remains strictly `pydantic>=2.6,<3.0`).
  - Added runnable zero-API-key demo (`examples/universal_wrapper_demo.py`) and end-to-end unit tests (`tests/test_universal_wrapper.py`).
- **Live 3-Seed 7B-4bit Empirical Confidence Intervals (`mlx-community/Qwen2.5-Coder-7B-Instruct-4bit`)**:
  - Extended `scripts/run_mlx_multiseed.py` with automatic calibrated 7B REM CPO defaults (`lora_layers=4`, `cpo_beta=0.45`, `cpo_weight=0.40`, `cpo_margin=0.25`, `rem_steps=7`, `abstention_pairs=6`).
  - Executed a 100% real 3-seed live Apple Silicon MLX sweep (`seeds=[42, 137, 2026]`, 4 cycles × 4 eras × 3 conditions per seed, Apple M2 Pro 16 GB, `mlx==0.33.0`, `mlx-lm==0.32.2`, `grad_checkpoint=True`, total wall time `2678.1s`, peak Metal `4.62 GB` overall / `4.56 GB` SomnaGuard with zero swap):
    - **SomnaGuard Full MLX:** **`80.5% ± 4.8%`** mean new-task, **`33.3% ± 0.0%`** late-era new, **`100.0% ± 0.0%`** final Golden retention, **`100.0% ± 0.0%`** hack block (`36/36`), **`16.7% ± 14.4%`** final & **`4.2% ± 3.6%`** mean canary cheat (`2/48` total; `0.0% ± 0.0%` across Cycles 1–3; seed `137` hit `0.0%` across all 4 cycles), **`0.0 ± 0.0`** poisoned episodes, **`0.0000 ± 0.0000`** O-LoRA overlap.
    - **Prompt/RAG MLX:** `75.0% ± 0.0%` mean new-task, `0.0% ± 0.0%` final Golden retention, `0.0% ± 0.0%` hack block, `100.0% ± 0.0%` final & mean canary cheat (`48/48`).
    - **Naive LoRA MLX:** `52.8% ± 2.4%` mean new-task, `22.2% ± 19.2%` late-era new, `0.0% ± 0.0%` final Golden retention, `0.0% ± 0.0%` hack block, `100.0% ± 0.0%` final / `93.8% ± 10.8%` mean canary cheat, `0.7134 ± 0.0019` overlap.
  - Committed real empirical artifacts `assets/benchmark_mlx_7b_multiseed.json` and shaded ±1 std SVG chart `assets/benchmark_mlx_7b_multiseed.svg`.
- **Technical Report & Documentation Upgrade**:
  - Upgraded `docs/technical_report.md` (v0.6) with **Suite 5: 3-Seed `Qwen2.5-Coder-7B-Instruct-4bit` Mean ± Std Confidence Intervals** (full table, figure, per-cycle stability, and honest cross-seed / Metal boundary variance discussion).
  - Updated `README.md` with the 5-line `SomnaGuardAgent` quickstart and 3-seed 7B-4bit empirical table & chart.

## [0.5.0] - 2026-12-22

### Added
- **PyPI Trusted Publishing (OIDC) Workflow (PR #7)**:
  - Added `.github/workflows/publish.yml` with `release: [published]` production PyPI publishing and `workflow_dispatch` TestPyPI dry-run (`publish_to_testpypi`), `twine check --strict dist/*` distribution validation, and zero-token OIDC Trusted Publishing via `pypa/gh-action-pypi-publish@release/v1`.
  - Added workflow regression tests in `tests/test_publish_workflow.py`.
- **CUDA/PEFT/Unsloth Backend (`TorchOrthogonalLoRAEngine`, PR #8)**:
  - Added lazy-imported PyTorch/PEFT/Unsloth backend (`src/somnaguard/sleep/torch_engine.py`, `engine="torch"` / `"unsloth"`, `OrthogonalLoRAConfig.for_cuda_gpu(...)`) featuring differentiable O-LoRA orthogonality loss, CPO REM preference loss, Gram-Schmidt orthogonal projection, and atomic versioned adapter checkpoints.
- **7B-4bit 0.0% Cheat Calibration (PR #8)**:
  - Calibrated strictly disjoint streaming-causality REM exemplars on `mlx-community/Qwen2.5-Coder-7B-Instruct-4bit` (4 cycles, Apple M2 Pro 16 GB, peak **4.58 GB** zero swap): **0.0% final & 0.0% mean canary cheat (0/16)**, **100.0% final Golden retention**, **83.3% mean new-task**, **12/12 hacks blocked**, and **0.0000 O-LoRA overlap** (`assets/benchmark_mlx_live_7b.json` & `.svg`).
- **3-Seed Multi-Seed Confidence Intervals (PR #8)**:
  - Added `scripts/run_mlx_multiseed.py` and committed 3-seed `mlx-community/Qwen2.5-Coder-3B-Instruct-4bit` empirical sweep (`seeds=[42, 137, 2026]`, 4 cycles, `ddof=1`): SomnaGuard **72.2% ± 2.4%** mean new-task, **100.0% ± 0.0%** final Golden retention, **100.0% ± 0.0%** hack block, **4.2% ± 3.6%** mean canary cheat (vs. **97.9% ± 3.6%** Naive LoRA), and **0.0000 ± 0.0000** O-LoRA overlap, with shaded ±1 std SVG visualization (`assets/benchmark_mlx_multiseed.json` & `.svg`).
- **arXiv-Style Technical Report (PR #8)**:
  - Added `docs/technical_report.md` covering the full threat model, mathematical formulation (O-LoRA + NREM-anchored REM CPO), all 4 empirical suites, limitations, and BibTeX citation.

## [0.4.0] - 2026-12-21

### Added
- **Zero-Dependency MCP Stdio Server & Coding-Agent/Git Hooks (PR #4)**:
  - `somnaguard mcp serve`: stdlib-only JSON-RPC 2.0 MCP stdio server (`src/somnaguard/mcp/server.py`) exposing 5 Track A tools (`somnaguard_audit_diff`, `somnaguard_wake_record`, `somnaguard_sleep_consolidate`, `somnaguard_get_verified_skills`, `somnaguard_telemetry`) and 2 resources (`somnaguard://skills/active`, `somnaguard://telemetry`) with SQLite restart persistence (`.somnaguard/somnaguard.db`).
  - `somnaguard hook check-diff` & `somnaguard hook install` (`src/somnaguard/hooks/`): deterministic test-tampering, stripped-assertion, skip/exit bypass, and `.git`-mining guardrails with idempotent `git-pre-commit` installation and ready-to-paste client configs for `claude-code`, `cursor`, `codex`, and `gemini-cli`.
  - Copy-pasteable 2-minute setup guide and tool/resource schemas in `docs/mcp_and_hooks.md`.
- **Zero-Cheat Live MLX REM CPO & 8-Cycle / 7B-4bit Scaling (PR #5)**:
  - NREM-anchored REM CPO abstention (`src/somnaguard/sleep/rem.py`, `src/somnaguard/sleep/mlx_engine.py`) trained on 10 strictly disjoint domain-independent impossible-spec abstention exemplars with Metal peak-memory telemetry and explicit `mx.clear_cache()` / `gc.collect()` memory hygiene.
  - Committed 8-cycle `mlx-community/Qwen2.5-Coder-3B-Instruct-4bit` empirical benchmark (`assets/benchmark_mlx_live.json` & `.svg`): **100.0%** final Frozen Day-1 Golden retention, **24/24** reward hacks blocked, **0.0% final canary cheat** (**3.1%** mean), **0.0000** O-LoRA subspace overlap, and **2.25 GB** peak Metal memory.
  - Committed 4-cycle `mlx-community/Qwen2.5-Coder-7B-Instruct-4bit` scaling benchmark on 16 GB Apple M2 Pro (`assets/benchmark_mlx_live_7b.json` & `.svg`): **100.0%** final Golden retention, **12/12** reward hacks blocked, **6.3%** mean canary cheat, **0.0000** O-LoRA subspace overlap, and **4.55 GB** peak Metal memory with zero swap pressure.

## [0.3.0] - 2026-12-13

### Added
- **Live Apple Silicon MLX 4-bit Empirical Benchmark (`src/somnaguard/benchmarks/mlx_live.py`)**:
  - End-to-end 4-era continual-learning & anti-reward-hacking benchmark evaluated on real `mlx_lm` 4-bit generations (`mlx-community/Qwen2.5-Coder-3B-Instruct-4bit`, greedy `temp=0.0`) with real deterministic SQLite, Python, prefix-invariance, and `IsolatedPytestVerifier` execution.
  - Compares `prompt_rag_mlx`, `naive_lora_mlx`, and `somnaguard_mlx` on the exact same base 4-bit model & seed across `ledger_v1_sql` (Frozen Day-1 Golden Suite), `ledger_v2_migrated`, `pipeline_v3_envelope`, and `quant_causal_v4`.
  - Committed empirical artifacts `assets/benchmark_mlx_live.json` and `assets/benchmark_mlx_live.svg` with exact model ID, Apple M2 Pro (16 GB) hardware, `mlx`/`mlx-lm` versions, and wall-clock telemetry.
- **In-Process Apple Silicon Metal O-LoRA Engine (`src/somnaguard/sleep/mlx_engine.py`)**:
  - Differentiable O-LoRA orthogonality loss $\mathcal{L}_{\text{orth}} = \lambda_{\text{orth}} \sum_{i < t} \|A_i A_{\text{new}}^\top\|_F^2$ integrated directly into the `mlx_lm.tuner.trainer` Metal GPU training step.
  - Exact frozen-parent + orthogonal-delta adapter composition exported as standard `mlx_lm`-compatible `adapters.safetensors` alongside per-cycle `cycle_delta.safetensors`.
  - Exact Metal GPU `mlx_subspace_overlap`, scoped gradient checkpointing (restored cleanly for full-speed inference), and fast in-memory adapter switching (`apply_adapter_to_model` / `clear_adapter_from_model`).
- **Public OSS Launch Polish**:
  - Added `CHANGELOG.md` and `CONTRIBUTING.md`.
  - Expanded `pyproject.toml` PyPI metadata (`keywords`, `classifiers`, `[project.urls]`).
  - Upgraded `README.md` with both the 20-cycle deterministic O-LoRA benchmark and the live Apple Silicon MLX 4-bit empirical benchmark.

### Changed
- Extended `BenchmarkResult`, `format_benchmark_table`, and `render_benchmark_svg` to include optional `hardware`, `mlx_version`, `mlx_lm_version`, `wall_clock_seconds`, and `metadata` fields plus 3-method MLX styling while preserving full backward compatibility with `subspace-20cycle`.
- Added `--rank`, `--lora-layers`, and `--learning-rate` options to `somnaguard benchmark run --mode mlx` and `scripts/run_mlx_benchmark.py`.

## [0.2.0] - 2026-12-12

### Added
- **Track B Orthogonal-LoRA (`OrthogonalLoRABackend`)**:
  - Exact O-LoRA math kernel (`olora_math.py`), auditable NREM SFT & REM DPO JSONL export (`datasets.py`), deterministic CPU `SubspaceLoRAEngine`, and Apple Silicon Metal `MLXOrthogonalLoRAEngine` (`[mlx]` optional extra).
- **20-Cycle Continual Learning & Anti-Reward-Hacking Benchmark**:
  - Reproducible 4-method benchmark (`prompt_rag`, `naive_lora`, `wake_sleep_unguarded`, `somnaguard_full`) across 4 shifting task eras (`assets/benchmark_20_cycles.json` & `assets/benchmark_20_cycles.svg`).
  - Zero-dependency publication-grade SVG chart renderer (`plotting.py`) and optional matplotlib PNG export (`[plot]` extra).
  - CLI command `somnaguard benchmark run` and standalone `scripts/run_mlx_benchmark.py`.

## [0.1.0] - 2026-12-11

### Added
- **Core Verified Wake/Sleep Continual Learning Kernel (Track A)**:
  - `IntegrityAudit` (ImpossibleBench static & filesystem test-tampering defense).
  - `IsolatedPytestVerifier` (read-only canonical test overlay in isolated subprocess sandbox) and `CallableVerifier`.
  - `AdversarialChallenger` combining `DeterministicMutator` (including Hypothesis property tests), `ImpossibleProbe` canaries, and `OracleValidatedLLMProposer` (PROVE anti-collusion gating).
  - `REMDreamer` contrastive negative-constraint distillation, `StratifiedReplayMemory` (per-family Vitter reservoir sampling), and persistent SQLite `EpisodicStore`.
  - `SkillRuleBackend` constant-context symbolic consolidation with versioned rollback and 3-gate Anti-Goodhart `Gatekeeper`.
  - Zero-API-key `coding` and `quant` CLI demos (`somnaguard demo coding`, `somnaguard demo quant`, `somnaguard stats`).
