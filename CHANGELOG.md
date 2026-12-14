# Changelog

All notable changes to **SomnaGuard** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
