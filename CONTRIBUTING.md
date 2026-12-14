# Contributing to SomnaGuard

Thank you for your interest in contributing to **SomnaGuard**! We welcome bug reports, benchmark additions, verifier hardening, documentation improvements, and pull requests.

## Core Design & Scientific Integrity Principles

1. **Zero-GPU Core & Linux CPU CI Compatibility:**
   - Core SomnaGuard (`pip install somnaguard`) depends only on `pydantic`.
   - All optional backends (`mlx`, `mlx_lm`, `matplotlib`, etc.) **must** be imported lazily so CPU-only Linux CI (Python 3.11 & 3.12) stays lightweight and 100% green.
2. **Honest, Reproducible Benchmarks:**
   - Every committed benchmark artifact (`assets/*.json`, `assets/*.svg`) must be generated directly by the repository's reproducible runners with explicit mode, model ID, seed, and hardware disclosure.
   - Never fabricate, estimate, or substitute synthetic numbers for live LLM runs.
3. **Deterministic Verification First:**
   - New verifiers, mutators, and integrity rules should have deterministic unit tests covering both genuine solutions and realistic reward-hacking bypasses.

## Local Development Setup

SomnaGuard requires **Python 3.11+**.

```bash
git clone https://github.com/oscarjor/somnaguard.git
cd somnaguard

# Create a virtual environment (using uv or python -m venv)
python -m venv .venv
source .venv/bin/activate

# Install core + development tools (pytest, hypothesis, ruff, mypy)
pip install -e ".[dev]"

# Optional: Apple Silicon Metal MLX 4-bit O-LoRA support (M1/M2/M3/M4 macOS)
pip install -e ".[mlx]"
```

## Running Tests, Linting, and Type Checks

Run the full quality bar locally before opening a pull request:

```bash
# Unit & integration test suite (MLX tests auto-skip on non-MLX machines)
pytest -v

# Lint and formatting checks
ruff check src tests examples scripts
ruff format --check src tests examples scripts

# Static type checking
mypy src/somnaguard
```

To verify PyPI package build integrity locally:

```bash
pip install build twine
python -m build
twine check dist/*
rm -rf dist/
```

## Submitting a Pull Request

1. Create a feature branch from `main` (e.g. `feat/my-improvement` or `fix/issue-123`).
2. Keep commits focused and avoid committing `.venv/`, `dist/`, `*.safetensors`, model weights, or `*.db` files.
3. Add or update unit tests for any behavioral change.
4. Open a Pull Request against `main` describing the motivation, changes, and verification output.
