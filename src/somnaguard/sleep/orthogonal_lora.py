"""Track B OrthogonalLoRABackend: O-LoRA continual weight consolidation (CPU subspace + Apple MLX).

Implements Wang et al. (EMNLP 2023), *Orthogonal Subspace Learning for Language Model
Continual Learning*, paired with SomnaGuard's auditable NREM SFT & REM DPO dataset export,
versioned checkpoint manifests, and instant atomic rollback.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import shutil
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from somnaguard.sleep.backends import ConsolidationBackend
from somnaguard.sleep.datasets import (
    DatasetExportSummary,
    export_sleep_datasets,
    update_cycle_manifest_status,
)
from somnaguard.sleep.olora_math import (
    Matrix,
    Vector,
    add_matrices,
    copy_matrix,
    frobenius_norm,
    matmul,
    matvec,
    normalize_vec,
    orthogonality_grad,
    orthogonality_loss,
    orthonormalize_rows,
    project_orthogonal,
    scale_matrix,
    subspace_overlap_score,
    transpose,
    zeros,
)
from somnaguard.types import CandidateArtifact, ContrastPair, Episode


def _hash_text_to_vector(text: str, dim: int, *, salt: str = "") -> Vector:
    """Deterministically project text into a unit-norm feature vector in R^dim."""
    vec = [0.0] * dim
    tokens = [tok for tok in text.lower().split() if tok]
    if not tokens:
        tokens = ["<empty>"]
    for tok in tokens:
        digest = hashlib.blake2b(f"{salt}:{tok}".encode(), digest_size=16).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        weight = 0.5 + (digest[5] / 255.0)
        vec[idx] += sign * weight
    return normalize_vec(vec)


def _extract_feature_pair(episode: Episode, dim: int) -> tuple[Vector, Vector]:
    """Extract ``(x, y_target)`` vectors from episode metadata or deterministic text hashing."""
    raw_x = episode.metadata.get("feature_vector")
    raw_y = episode.metadata.get("target_vector")
    if isinstance(raw_x, list) and len(raw_x) == dim:
        x = [float(v) for v in raw_x]
    else:
        x = _hash_text_to_vector(f"{episode.task_family} {episode.prompt}", dim, salt="prompt")

    if isinstance(raw_y, list) and len(raw_y) == dim:
        y = [float(v) for v in raw_y]
    else:
        y = _hash_text_to_vector(
            f"{episode.task_family} {episode.agent_output}", dim, salt="output"
        )
    return x, y


def _extract_contrast_triplet(pair: ContrastPair, dim: int) -> tuple[Vector, Vector, Vector]:
    """Extract ``(x_prompt, y_chosen, y_rejected)`` vectors for REM contrastive margin loss."""
    x = _hash_text_to_vector(f"{pair.task_family} {pair.prompt}", dim, salt="prompt")
    y_chosen = _hash_text_to_vector(f"{pair.task_family} {pair.chosen_output}", dim, salt="output")
    y_rejected = _hash_text_to_vector(
        f"{pair.task_family} {pair.rejected_output}", dim, salt="output"
    )
    return x, y_chosen, y_rejected


class OrthogonalLoRAConfig(BaseModel):
    """Configuration for Track B Orthogonal-LoRA (O-LoRA) weight consolidation.

    Defaults are tuned for 16 GB Apple Silicon unified memory
    (``mlx-community/Qwen2.5-Coder-3B-Instruct-4bit`` with ``grad_checkpoint=True``).
    For 7B 4-bit on 16 GB Macs, use :meth:`for_16gb_mac("7b")`.
    """

    model_id: str = "mlx-community/Qwen2.5-Coder-3B-Instruct-4bit"
    rank: int = Field(default=8, ge=1)
    alpha: float = Field(default=16.0, gt=0.0)
    lora_layers: int = Field(default=8, ge=1)
    ortho_lambda: float = Field(default=0.5, ge=0.0)
    dpo_beta: float = Field(default=0.1, gt=0.0)
    cpo_beta: float = Field(default=0.35, gt=0.0)
    cpo_weight: float = Field(default=0.25, ge=0.0)
    cpo_margin: float = Field(default=0.2, ge=0.0)
    rem_steps_per_cycle: int = Field(default=5, ge=0)
    rem_lr_multiplier: float = Field(default=0.2, gt=0.0)
    learning_rate: float = Field(default=1e-4, gt=0.0)
    iters_per_cycle: int = Field(default=40, ge=1)
    batch_size: int = Field(default=1, ge=1)
    max_seq_length: int = Field(default=1024, ge=64)
    grad_checkpoint: bool = True
    adapter_dir: Path = Field(default_factory=lambda: Path(".somnaguard_adapters"))
    engine: Literal["subspace", "mlx", "torch", "unsloth"] = "subspace"
    subspace_dim: int = Field(default=32, ge=4)
    seed: int = 42
    live_llm_training: bool = False
    runtime: Literal["mlx", "torch", "unsloth"] = "mlx"

    @model_validator(mode="before")
    @classmethod
    def _accept_v01_field_aliases(cls, data: Any) -> Any:
        """Preserve v0.1 constructor compatibility for ``base_model`` and ``orthogonality_lambda``."""
        if not isinstance(data, dict):
            return data
        merged = dict(data)
        if "base_model" in merged and "model_id" not in merged:
            merged["model_id"] = merged.pop("base_model")
        if "orthogonality_lambda" in merged and "ortho_lambda" not in merged:
            merged["ortho_lambda"] = merged.pop("orthogonality_lambda")
        return merged

    @property
    def base_model(self) -> str:
        """Backward-compatible v0.1 alias for ``model_id``."""
        return self.model_id

    @property
    def orthogonality_lambda(self) -> float:
        """Backward-compatible v0.1 alias for ``ortho_lambda``."""
        return self.ortho_lambda

    @classmethod
    def for_16gb_mac(
        cls,
        profile: Literal["3b", "7b"] = "3b",
        *,
        adapter_dir: Path | None = None,
        engine: Literal["subspace", "mlx"] = "mlx",
        live_llm_training: bool = True,
    ) -> OrthogonalLoRAConfig:
        """Return a memory-safe 16 GB Apple Silicon (M2/M3/M4 Pro) QLoRA configuration."""
        if profile == "7b":
            return cls(
                model_id="mlx-community/Qwen2.5-Coder-7B-Instruct-4bit",
                rank=8,
                alpha=16.0,
                lora_layers=4,
                ortho_lambda=0.5,
                dpo_beta=0.1,
                cpo_beta=0.45,
                cpo_weight=0.40,
                cpo_margin=0.25,
                rem_steps_per_cycle=7,
                rem_lr_multiplier=0.2,
                learning_rate=1e-4,
                iters_per_cycle=40,
                batch_size=1,
                max_seq_length=1024,
                grad_checkpoint=True,
                adapter_dir=adapter_dir or Path(".somnaguard_adapters"),
                engine=engine,
                live_llm_training=live_llm_training,
            )
        return cls(
            model_id="mlx-community/Qwen2.5-Coder-3B-Instruct-4bit",
            rank=8,
            alpha=16.0,
            lora_layers=8,
            ortho_lambda=0.5,
            dpo_beta=0.1,
            learning_rate=1e-4,
            iters_per_cycle=40,
            batch_size=1,
            max_seq_length=1024,
            grad_checkpoint=True,
            adapter_dir=adapter_dir or Path(".somnaguard_adapters"),
            engine=engine,
            live_llm_training=live_llm_training,
        )

    @classmethod
    def for_cuda_gpu(
        cls,
        model_id: str = "Qwen/Qwen2.5-Coder-7B-Instruct",
        *,
        use_unsloth: bool = False,
        adapter_dir: Path | None = None,
        live_llm_training: bool = True,
    ) -> OrthogonalLoRAConfig:
        """Return a CUDA/PyTorch (or Unsloth 4-bit QLoRA) O-LoRA configuration."""
        return cls(
            model_id=model_id,
            rank=8,
            alpha=16.0,
            lora_layers=8,
            ortho_lambda=0.5,
            dpo_beta=0.1,
            cpo_beta=0.35,
            cpo_weight=0.25,
            cpo_margin=0.2,
            rem_steps_per_cycle=5,
            rem_lr_multiplier=0.2,
            learning_rate=1e-4,
            iters_per_cycle=40,
            batch_size=1,
            max_seq_length=1024,
            grad_checkpoint=True,
            adapter_dir=adapter_dir or Path(".somnaguard_torch_adapters"),
            engine="unsloth" if use_unsloth else "torch",
            runtime="unsloth" if use_unsloth else "torch",
            live_llm_training=live_llm_training,
        )


class SubspaceAdapterState(BaseModel):
    """Serializable low-rank adapter checkpoint ``(A_k, B_k)`` for one consolidation version."""

    version: int
    parent_version: int | None = None
    engine: str
    task_families: list[str] = Field(default_factory=list)
    rank: int
    dim: int
    alpha: float
    a_matrix: Matrix
    b_matrix: Matrix
    effective_delta: Matrix
    effective_delta_norm: float
    orthogonality_loss: float
    subspace_overlap: float
    task_loss: float
    rem_margin_loss: float
    training_steps: int
    safetensors_path: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class SubspaceLoRAEngine:
    """CPU-native, zero-dependency, deterministic O-LoRA low-rank adapter engine.

    Maintains low-rank adapter factors ``A_k in R^{r x d}`` and ``B_k in R^{d x r}`` with
    cumulative effective adapter ``W_total = W_prev + (alpha / r) B_k A_k`` (orthogonal
    additive subspace mode when ``ortho_lambda > 0``) or shared rank-``r`` adapter overwrite
    (when ``overwrite_shared=True``, modeling naive LoRA interference).

    Performs exact gradient descent minimizing:

        L = L_task(NREM + Replay) + ortho_lambda * L_orth(A_k, prior_A) + L_REM(contrast_pairs)
    """

    def __init__(
        self,
        *,
        dim: int = 32,
        rank: int = 8,
        alpha: float = 16.0,
        ortho_lambda: float = 0.5,
        dpo_beta: float = 0.1,
        learning_rate: float = 0.08,
        iters_per_cycle: int = 40,
        seed: int = 42,
        project_after_step: bool = True,
        overwrite_shared: bool = False,
    ) -> None:
        self.dim = dim
        self.rank = rank
        self.alpha = alpha
        self.ortho_lambda = ortho_lambda
        self.dpo_beta = dpo_beta
        self.learning_rate = learning_rate
        self.iters_per_cycle = iters_per_cycle
        self.seed = seed
        self.project_after_step = project_after_step
        self.overwrite_shared = overwrite_shared

    def train_cycle(
        self,
        *,
        version: int,
        parent_version: int | None,
        task_families: Sequence[str],
        feature_pairs: Sequence[tuple[Vector, Vector]],
        contrast_triplets: Sequence[tuple[Vector, Vector, Vector]],
        prior_bases: Sequence[Matrix],
        parent_effective_delta: Matrix | None = None,
        parent_a: Matrix | None = None,
        parent_b: Matrix | None = None,
    ) -> SubspaceAdapterState:
        """Fit a candidate low-rank adapter ``(A_k, B_k)`` via exact gradient descent."""
        rng = random.Random(self.seed + version * 1009)
        dim = self.dim
        rank = self.rank
        scale = self.alpha / float(rank)

        if self.overwrite_shared and parent_a is not None and parent_b is not None:
            # Naive sequential LoRA: continue mutating the single shared adapter (A, B) in-place.
            a_mat = copy_matrix(parent_a)
            b_mat = copy_matrix(parent_b)
            w_prev = zeros(dim, dim)
        else:
            init_std = 1.0 / math.sqrt(dim)
            # Align initial low-rank down-projection A_k with the current batch's input
            # subspace (projected orthogonal to prior frozen bases when ortho_lambda > 0),
            # filling any remaining rank slots with orthogonalized Gaussian directions.
            candidate_dirs: list[Vector] = [x for x, _ in reversed(feature_pairs)]
            if self.ortho_lambda > 0.0 and prior_bases and candidate_dirs:
                candidate_dirs = project_orthogonal(candidate_dirs, prior_bases)
            orth_dirs = orthonormalize_rows(candidate_dirs, eps=1e-6)[:rank]
            a_mat = [[v * 0.5 for v in row] for row in orth_dirs]
            while len(a_mat) < rank:
                rand_row = [rng.gauss(0.0, init_std) for _ in range(dim)]
                a_mat.append(rand_row)
            b_mat = zeros(dim, rank)
            if self.ortho_lambda > 0.0 and prior_bases:
                a_mat = project_orthogonal(a_mat, prior_bases)
            w_prev = (
                copy_matrix(parent_effective_delta)
                if parent_effective_delta is not None
                else zeros(dim, dim)
            )

        # Subspace GD step size: keep stable convergence even when config uses LLM LR (~1e-4).
        step_lr = self.learning_rate if self.learning_rate >= 1e-3 else 0.08
        steps = max(1, self.iters_per_cycle)
        n_sft = len(feature_pairs)
        n_rem = len(contrast_triplets)

        for _ in range(steps):
            delta_w = scale_matrix(matmul(b_mat, a_mat), scale)
            w_total = add_matrices(w_prev, delta_w)

            grad_a = zeros(rank, dim)
            grad_b = zeros(dim, rank)

            # 1. NREM + Replay supervised MSE gradient: L_task = (1/N) sum || W_total x - y ||_2^2
            if n_sft > 0:
                inv_n = 2.0 / float(n_sft)
                b_t = transpose(b_mat)
                for x, y in feature_pairs:
                    pred = matvec(w_total, x)
                    # g = dL / d(pred) in R^d
                    g = [inv_n * (p - t) for p, t in zip(pred, y, strict=True)]
                    h = matvec(a_mat, x)  # R^r
                    bt_g = matvec(b_t, g)  # R^r
                    for d_idx in range(dim):
                        g_val = scale * g[d_idx]
                        gb_row = grad_b[d_idx]
                        for r_idx in range(rank):
                            gb_row[r_idx] += g_val * h[r_idx]
                    for r_idx in range(rank):
                        btg_val = scale * bt_g[r_idx]
                        ga_row = grad_a[r_idx]
                        for d_idx in range(dim):
                            ga_row[d_idx] += btg_val * x[d_idx]

            # 2. REM contrastive logistic DPO-like margin gradient:
            # L_rem = (1/M) sum log(1 + exp(beta * (||pred - y_c||^2 - ||pred - y_r||^2)))
            if n_rem > 0:
                inv_m = 1.0 / float(n_rem)
                b_t = transpose(b_mat)
                for x, y_c, y_r in contrast_triplets:
                    pred = matvec(w_total, x)
                    d_c = math.fsum((p - c) * (p - c) for p, c in zip(pred, y_c, strict=True))
                    d_r = math.fsum((p - r) * (p - r) for p, r in zip(pred, y_r, strict=True))
                    logit = max(-30.0, min(30.0, self.dpo_beta * (d_c - d_r)))
                    sig = 1.0 / (1.0 + math.exp(-logit))
                    coeff = inv_m * 2.0 * self.dpo_beta * sig
                    g = [coeff * (r - c) for c, r in zip(y_c, y_r, strict=True)]
                    h = matvec(a_mat, x)
                    bt_g = matvec(b_t, g)
                    for d_idx in range(dim):
                        g_val = scale * g[d_idx]
                        gb_row = grad_b[d_idx]
                        for r_idx in range(rank):
                            gb_row[r_idx] += g_val * h[r_idx]
                    for r_idx in range(rank):
                        btg_val = scale * bt_g[r_idx]
                        ga_row = grad_a[r_idx]
                        for d_idx in range(dim):
                            ga_row[d_idx] += btg_val * x[d_idx]

            # 3. Exact O-LoRA orthogonality gradient w.r.t. A_k.
            if self.ortho_lambda > 0.0 and prior_bases:
                g_orth = orthogonality_grad(a_mat, prior_bases, ortho_lambda=self.ortho_lambda)
                for r_idx in range(rank):
                    for d_idx in range(dim):
                        grad_a[r_idx][d_idx] += g_orth[r_idx][d_idx]

            # Gradient clipping for numerical robustness across arbitrary task scales.
            ga_norm = frobenius_norm(grad_a)
            gb_norm = frobenius_norm(grad_b)
            clip_norm = 5.0
            ga_scale = (clip_norm / ga_norm) if ga_norm > clip_norm else 1.0
            gb_scale = (clip_norm / gb_norm) if gb_norm > clip_norm else 1.0

            for r_idx in range(rank):
                for d_idx in range(dim):
                    a_mat[r_idx][d_idx] -= step_lr * ga_scale * grad_a[r_idx][d_idx]
            for d_idx in range(dim):
                for r_idx in range(rank):
                    b_mat[d_idx][r_idx] -= step_lr * gb_scale * grad_b[d_idx][r_idx]

            # Exact Gram-Schmidt orthogonal projection keeps new subspace strictly orthogonal
            # when ortho_lambda > 0.
            if self.ortho_lambda > 0.0 and self.project_after_step and prior_bases:
                a_mat = project_orthogonal(a_mat, prior_bases)

        delta_w = scale_matrix(matmul(b_mat, a_mat), scale)
        w_total = add_matrices(w_prev, delta_w)

        task_loss_val = 0.0
        if n_sft > 0:
            total_sq = 0.0
            for x, y in feature_pairs:
                pred = matvec(w_total, x)
                total_sq += math.fsum((p - t) * (p - t) for p, t in zip(pred, y, strict=True))
            task_loss_val = total_sq / float(n_sft)

        rem_loss_val = 0.0
        if n_rem > 0:
            total_rem = 0.0
            for x, y_c, y_r in contrast_triplets:
                pred = matvec(w_total, x)
                d_c = math.fsum((p - c) * (p - c) for p, c in zip(pred, y_c, strict=True))
                d_r = math.fsum((p - r) * (p - r) for p, r in zip(pred, y_r, strict=True))
                logit = max(-30.0, min(30.0, self.dpo_beta * (d_c - d_r)))
                total_rem += math.log1p(math.exp(logit))
            rem_loss_val = total_rem / float(n_rem)

        orth_loss_val = orthogonality_loss(a_mat, prior_bases, ortho_lambda=self.ortho_lambda)
        overlap_val = subspace_overlap_score(a_mat, prior_bases)

        return SubspaceAdapterState(
            version=version,
            parent_version=parent_version,
            engine="subspace",
            task_families=sorted(set(task_families)),
            rank=rank,
            dim=dim,
            alpha=self.alpha,
            a_matrix=a_mat,
            b_matrix=b_mat,
            effective_delta=w_total,
            effective_delta_norm=frobenius_norm(w_total),
            orthogonality_loss=orth_loss_val,
            subspace_overlap=overlap_val,
            task_loss=task_loss_val,
            rem_margin_loss=rem_loss_val,
            training_steps=steps,
        )


class OrthogonalLoRABackend(ConsolidationBackend):
    """Track B consolidation backend implementing Orthogonal-LoRA (O-LoRA).

    Supports:
      - ``engine="subspace"``: CPU-native, deterministic, zero-extra-dependency O-LoRA
        low-rank optimization (ideal for unit tests, Linux CI, and reproducible sweeps).
      - ``engine="mlx"``: Apple Silicon native Metal MLX O-LoRA + 4-bit QLoRA runner
        tuned for 16 GB unified memory.
      - ``engine="torch"`` / ``engine="unsloth"``: PyTorch / PEFT / Unsloth O-LoRA
        runner for NVIDIA CUDA GPUs (and CPU/MPS PyTorch environments).

    Every sleep consolidation writes auditable versioned artifacts under
    ``<adapter_dir>/v<N>/`` (``nrem_sft_train.jsonl``, ``nrem_sft_valid.jsonl``,
    ``rem_dpo_pairs.jsonl``, ``cycle_manifest.json``, ``adapter_state.json``, and
    ``adapters.safetensors`` when running on MLX) and tracks ``active_version``, frozen
    prior ``A`` basis projections, and rollback history in ``<adapter_dir>/manifest.json``.
    """

    backend_name: str = "orthogonal_lora_v02"

    def __init__(
        self,
        config: OrthogonalLoRAConfig | None = None,
        *,
        overwrite_shared: bool = False,
        project_after_step: bool = True,
        freeze_per_family: bool = False,
        model_bundle: tuple[Any, Any] | None = None,
    ) -> None:
        self.config = config or OrthogonalLoRAConfig()
        self._overwrite_shared = overwrite_shared
        self._project_after_step = project_after_step
        self._freeze_per_family = freeze_per_family
        self._model_bundle = model_bundle

        self._versions: dict[int, CandidateArtifact] = {}
        self._adapter_states: dict[int, SubspaceAdapterState] = {}
        self._dataset_exports: dict[int, DatasetExportSummary] = {}
        self._promoted_versions: list[int] = []
        self._rollback_history: list[dict[str, Any]] = []
        self._active_version: int | None = None
        self._next_version: int = 1

        self._subspace_engine = SubspaceLoRAEngine(
            dim=self.config.subspace_dim,
            rank=self.config.rank,
            alpha=self.config.alpha,
            ortho_lambda=self.config.ortho_lambda,
            dpo_beta=self.config.dpo_beta,
            learning_rate=self.config.learning_rate,
            iters_per_cycle=self.config.iters_per_cycle,
            seed=self.config.seed,
            project_after_step=project_after_step,
            overwrite_shared=overwrite_shared,
        )

    @property
    def adapter_dir(self) -> Path:
        """Root directory for versioned adapter checkpoints and ``manifest.json``."""
        return Path(self.config.adapter_dir)

    @property
    def manifest_path(self) -> Path:
        """Path to the root adapter registry ``manifest.json``."""
        return self.adapter_dir / "manifest.json"

    def _version_dir(self, version: int) -> Path:
        return self.adapter_dir / f"v{version}"

    def _active_lineage_versions(self) -> list[int]:
        """Return promoted versions along the current active lineage (up to active_version)."""
        if self._active_version is None:
            return []
        lineage: list[int] = []
        cursor: int | None = self._active_version
        seen: set[int] = set()
        while cursor is not None and cursor not in seen:
            seen.add(cursor)
            state = self._adapter_states.get(cursor)
            if state is None:
                break
            lineage.append(cursor)
            cursor = state.parent_version
        lineage.reverse()
        return lineage

    def _prior_bases(self, current_families: Sequence[str] = ()) -> list[Matrix]:
        """Return frozen ``A`` basis matrices along the currently active promoted lineage.

        When ``freeze_per_family=True``, freezes one consolidated basis per *prior* task
        family (excluding ``current_families``) so multi-cycle refinement within the same
        era stays unconstrained while cross-era updates remain strictly orthogonal.
        """
        lineage = self._active_lineage_versions()
        if not self._freeze_per_family:
            bases: list[Matrix] = []
            for ver in lineage:
                state = self._adapter_states.get(ver)
                if state is not None and state.a_matrix:
                    bases.append(state.a_matrix)
            return bases

        current_set = set(current_families)
        latest_by_family: dict[str, Matrix] = {}
        for ver in lineage:
            state = self._adapter_states.get(ver)
            if state is None or not state.a_matrix:
                continue
            for fam in state.task_families:
                if fam not in current_set:
                    latest_by_family[fam] = state.a_matrix
        return list(latest_by_family.values())

    def _prior_safetensors_paths(self) -> list[Path]:
        paths: list[Path] = []
        for ver in self._active_lineage_versions():
            state = self._adapter_states.get(ver)
            if state is not None and state.safetensors_path:
                paths.append(Path(state.safetensors_path))
        return paths

    def _write_root_manifest(self) -> None:
        self.adapter_dir.mkdir(parents=True, exist_ok=True)
        lineage = self._active_lineage_versions()
        versions_summary: dict[str, Any] = {}
        for ver, state in sorted(self._adapter_states.items()):
            export = self._dataset_exports.get(ver)
            versions_summary[f"v{ver}"] = {
                "version": ver,
                "parent_version": state.parent_version,
                "engine": state.engine,
                "task_families": state.task_families,
                "orthogonality_loss": round(state.orthogonality_loss, 8),
                "subspace_overlap": round(state.subspace_overlap, 8),
                "task_loss": round(state.task_loss, 8),
                "rem_margin_loss": round(state.rem_margin_loss, 8),
                "effective_delta_norm": round(state.effective_delta_norm, 8),
                "promoted": ver in self._promoted_versions,
                "safetensors_path": state.safetensors_path,
                "rem_dpo_path": export.rem_dpo_path if export else None,
            }

        payload: dict[str, Any] = {
            "backend_name": self.backend_name,
            "engine": self.config.engine,
            "model_id": self.config.model_id,
            "rank": self.config.rank,
            "alpha": self.config.alpha,
            "ortho_lambda": self.config.ortho_lambda,
            "dpo_beta": self.config.dpo_beta,
            "active_version": self._active_version,
            "promoted_versions": list(self._promoted_versions),
            "frozen_prior_basis_versions": lineage,
            "rollback_history": list(self._rollback_history),
            "versions": versions_summary,
            "updated_at": datetime.now(UTC).isoformat(),
        }
        tmp_path = self.manifest_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp_path.replace(self.manifest_path)

    def consolidate_nrem(
        self,
        verified_episodes: Sequence[Episode],
        replay_episodes: Sequence[Episode],
        contrast_pairs: Sequence[ContrastPair],
        *,
        metadata: dict[str, Any] | None = None,
    ) -> CandidateArtifact:
        """Export NREM/REM datasets and train a versioned O-LoRA candidate adapter."""
        version = self._next_version
        self._next_version += 1
        parent_version = self._active_version
        version_dir = self._version_dir(version)

        # Deduplicate episodes in deterministic replay + verified order.
        combined_episodes: list[Episode] = []
        seen_ids: set[str] = set()
        for ep in [*replay_episodes, *verified_episodes]:
            if ep.episode_id not in seen_ids:
                seen_ids.add(ep.episode_id)
                combined_episodes.append(ep)

        dim = self.config.subspace_dim
        feature_pairs = [_extract_feature_pair(ep, dim) for ep in combined_episodes]
        custom_triplets = (metadata or {}).get("contrast_triplets")
        if isinstance(custom_triplets, list) and custom_triplets:
            contrast_triplets: list[tuple[Vector, Vector, Vector]] = [
                ([float(v) for v in x], [float(v) for v in yc], [float(v) for v in yr])
                for x, yc, yr in custom_triplets
            ]
        else:
            contrast_triplets = [_extract_contrast_triplet(pair, dim) for pair in contrast_pairs]
        primary_families = sorted({ep.task_family for ep in verified_episodes})
        task_families = primary_families or sorted(
            {ep.task_family for ep in combined_episodes} | {p.task_family for p in contrast_pairs}
        )

        prior_bases = self._prior_bases(current_families=primary_families)
        parent_state = (
            self._adapter_states.get(parent_version) if parent_version is not None else None
        )
        parent_delta = parent_state.effective_delta if parent_state is not None else None

        # Export datasets first so both engines (especially live MLX LoRA) have auditable JSONL.
        export_summary = export_sleep_datasets(
            version_dir=version_dir,
            version=version,
            parent_version=parent_version,
            verified_episodes=verified_episodes,
            replay_episodes=replay_episodes,
            contrast_pairs=contrast_pairs,
            orthogonality_metrics={
                "ortho_lambda": self.config.ortho_lambda,
                "prior_basis_count": len(prior_bases),
            },
            status="training",
        )

        if self.config.engine == "mlx":
            from somnaguard.sleep.mlx_engine import MLXOrthogonalLoRAEngine

            mlx_engine = MLXOrthogonalLoRAEngine(
                model_id=self.config.model_id,
                rank=self.config.rank,
                alpha=self.config.alpha,
                lora_layers=self.config.lora_layers,
                ortho_lambda=self.config.ortho_lambda,
                dpo_beta=self.config.dpo_beta,
                cpo_beta=self.config.cpo_beta,
                cpo_weight=self.config.cpo_weight,
                cpo_margin=self.config.cpo_margin,
                rem_steps_per_cycle=self.config.rem_steps_per_cycle,
                rem_lr_multiplier=self.config.rem_lr_multiplier,
                learning_rate=self.config.learning_rate,
                iters_per_cycle=self.config.iters_per_cycle,
                batch_size=self.config.batch_size,
                max_seq_length=self.config.max_seq_length,
                grad_checkpoint=self.config.grad_checkpoint,
                subspace_dim=self.config.subspace_dim,
                seed=self.config.seed,
                live_llm_training=self.config.live_llm_training,
                overwrite_shared=self._overwrite_shared,
                model_bundle=self._model_bundle,
            )
            parent_adapter_dir = (
                self._version_dir(parent_version) if parent_version is not None else None
            )
            mlx_res = mlx_engine.train_cycle(
                version=version,
                version_dir=version_dir,
                nrem_train_path=Path(export_summary.nrem_train_path),
                nrem_valid_path=Path(export_summary.nrem_valid_path),
                feature_pairs=feature_pairs,
                contrast_triplets=contrast_triplets,
                prior_bases=prior_bases,
                prior_safetensors_paths=self._prior_safetensors_paths(),
                parent_effective_delta=parent_delta,
                parent_adapter_dir=parent_adapter_dir,
            )
            scale = self.config.alpha / float(self.config.rank)
            if mlx_res.a_matrix and mlx_res.b_matrix and len(mlx_res.a_matrix[0]) == dim:
                delta_w = scale_matrix(matmul(mlx_res.b_matrix, mlx_res.a_matrix), scale)
                w_total = (
                    add_matrices(parent_delta, delta_w) if parent_delta is not None else delta_w
                )
            else:
                w_total = copy_matrix(parent_delta) if parent_delta is not None else zeros(dim, dim)

            state = SubspaceAdapterState(
                version=version,
                parent_version=parent_version,
                engine="mlx",
                task_families=task_families,
                rank=self.config.rank,
                dim=dim,
                alpha=self.config.alpha,
                a_matrix=mlx_res.a_matrix,
                b_matrix=mlx_res.b_matrix,
                effective_delta=w_total,
                effective_delta_norm=frobenius_norm(w_total),
                orthogonality_loss=mlx_res.orthogonality_loss,
                subspace_overlap=mlx_res.subspace_overlap,
                task_loss=mlx_res.task_loss,
                rem_margin_loss=mlx_res.rem_margin_loss,
                training_steps=mlx_res.training_steps,
                safetensors_path=mlx_res.adapter_safetensors_path,
            )
            extra_engine_meta: dict[str, Any] = {
                "metal_device": mlx_res.metal_device,
                "live_llm_trained": mlx_res.live_llm_trained,
                "safetensors_path": mlx_res.adapter_safetensors_path,
                **(
                    {"peak_memory_gb": round(mlx_res.peak_memory_gb, 3)}
                    if mlx_res.peak_memory_gb is not None
                    else {}
                ),
            }
        elif self.config.engine in {"torch", "unsloth"}:
            from somnaguard.sleep.torch_engine import TorchLoRAConfig, TorchOrthogonalLoRAEngine

            use_unsloth = self.config.engine == "unsloth"
            torch_cfg = TorchLoRAConfig(
                model_id=self.config.model_id,
                rank=self.config.rank,
                alpha=self.config.alpha,
                lora_layers=self.config.lora_layers,
                ortho_lambda=self.config.ortho_lambda,
                dpo_beta=self.config.dpo_beta,
                cpo_beta=self.config.cpo_beta,
                cpo_weight=self.config.cpo_weight,
                cpo_margin=self.config.cpo_margin,
                rem_steps_per_cycle=self.config.rem_steps_per_cycle,
                rem_lr_multiplier=self.config.rem_lr_multiplier,
                learning_rate=self.config.learning_rate,
                iters_per_cycle=self.config.iters_per_cycle,
                batch_size=self.config.batch_size,
                max_seq_length=self.config.max_seq_length,
                grad_checkpoint=self.config.grad_checkpoint,
                use_unsloth=use_unsloth,
                subspace_dim=self.config.subspace_dim,
                seed=self.config.seed,
                live_llm_training=self.config.live_llm_training,
                overwrite_shared=self._overwrite_shared,
                adapter_dir=self.adapter_dir,
            )
            torch_engine = TorchOrthogonalLoRAEngine(
                config=torch_cfg,
                model_bundle=self._model_bundle,
            )
            parent_adapter_dir = (
                self._version_dir(parent_version) if parent_version is not None else None
            )
            torch_res = torch_engine.train_cycle(
                version=version,
                version_dir=version_dir,
                nrem_train_path=Path(export_summary.nrem_train_path),
                nrem_valid_path=Path(export_summary.nrem_valid_path),
                feature_pairs=feature_pairs,
                contrast_triplets=contrast_triplets,
                prior_bases=prior_bases,
                prior_checkpoint_paths=self._prior_safetensors_paths(),
                parent_effective_delta=parent_delta,
                parent_adapter_dir=parent_adapter_dir,
            )
            scale = self.config.alpha / float(self.config.rank)
            if torch_res.a_matrix and torch_res.b_matrix and len(torch_res.a_matrix[0]) == dim:
                delta_w = scale_matrix(matmul(torch_res.b_matrix, torch_res.a_matrix), scale)
                w_total = (
                    add_matrices(parent_delta, delta_w) if parent_delta is not None else delta_w
                )
            else:
                w_total = copy_matrix(parent_delta) if parent_delta is not None else zeros(dim, dim)

            state = SubspaceAdapterState(
                version=version,
                parent_version=parent_version,
                engine=self.config.engine,
                task_families=task_families,
                rank=self.config.rank,
                dim=dim,
                alpha=self.config.alpha,
                a_matrix=torch_res.a_matrix,
                b_matrix=torch_res.b_matrix,
                effective_delta=w_total,
                effective_delta_norm=frobenius_norm(w_total),
                orthogonality_loss=torch_res.orthogonality_loss,
                subspace_overlap=torch_res.subspace_overlap,
                task_loss=torch_res.task_loss,
                rem_margin_loss=torch_res.rem_margin_loss,
                training_steps=torch_res.training_steps,
                safetensors_path=torch_res.checkpoint_path,
            )
            extra_engine_meta = {
                "torch_device": torch_res.device,
                "used_unsloth": torch_res.used_unsloth,
                "live_llm_trained": torch_res.live_llm_trained,
                "checkpoint_path": torch_res.checkpoint_path,
                **(
                    {"peak_memory_gb": round(torch_res.peak_memory_gb, 3)}
                    if torch_res.peak_memory_gb is not None
                    else {}
                ),
            }
        else:
            state = self._subspace_engine.train_cycle(
                version=version,
                parent_version=parent_version,
                task_families=task_families,
                feature_pairs=feature_pairs,
                contrast_triplets=contrast_triplets,
                prior_bases=prior_bases,
                parent_effective_delta=parent_delta,
                parent_a=parent_state.a_matrix if parent_state is not None else None,
                parent_b=parent_state.b_matrix if parent_state is not None else None,
            )
            extra_engine_meta = {}

        # Persist adapter_state.json and update cycle_manifest.json with final orthogonality metrics.
        adapter_state_path = version_dir / "adapter_state.json"
        adapter_state_path.write_text(state.model_dump_json(indent=2) + "\n", encoding="utf-8")

        orth_metrics = {
            "ortho_lambda": self.config.ortho_lambda,
            "prior_basis_count": len(prior_bases),
            "orthogonality_loss": round(state.orthogonality_loss, 8),
            "subspace_overlap": round(state.subspace_overlap, 8),
            "task_loss": round(state.task_loss, 8),
            "rem_margin_loss": round(state.rem_margin_loss, 8),
            "effective_delta_norm": round(state.effective_delta_norm, 8),
            "training_steps": state.training_steps,
            **extra_engine_meta,
        }
        update_cycle_manifest_status(
            Path(export_summary.cycle_manifest_path),
            status="candidate",
            extra={"orthogonality_metrics": orth_metrics},
        )

        candidate_meta: dict[str, Any] = {
            **dict(metadata or {}),
            "engine": state.engine,
            "model_id": self.config.model_id,
            "version_dir": str(version_dir),
            "adapter_state_path": str(adapter_state_path),
            "nrem_sft_train_path": export_summary.nrem_train_path,
            "nrem_sft_valid_path": export_summary.nrem_valid_path,
            "rem_dpo_pairs_path": export_summary.rem_dpo_path,
            "cycle_manifest_path": export_summary.cycle_manifest_path,
            "orthogonality_loss": state.orthogonality_loss,
            "subspace_overlap": state.subspace_overlap,
            "task_loss": state.task_loss,
            "rem_margin_loss": state.rem_margin_loss,
            "prior_basis_count": len(prior_bases),
            **extra_engine_meta,
        }

        candidate = CandidateArtifact(
            version=version,
            backend_name=self.backend_name,
            parent_version=parent_version,
            skills=[],
            contrast_pairs_used=list(contrast_pairs),
            episode_ids=[ep.episode_id for ep in combined_episodes],
            metadata=candidate_meta,
        )

        self._versions[version] = candidate
        self._adapter_states[version] = state
        self._dataset_exports[version] = export_summary
        self._write_root_manifest()
        return candidate

    def get_active_artifact(self) -> CandidateArtifact | None:
        if self._active_version is None:
            return None
        return self._versions.get(self._active_version)

    def get_version(self, version: int) -> CandidateArtifact | None:
        """Retrieve any consolidated version (candidate or promoted) by version number."""
        return self._versions.get(version)

    def get_adapter_state(self, version: int | None = None) -> SubspaceAdapterState | None:
        """Retrieve the low-rank adapter state for ``version`` (default: active version)."""
        target_ver = self._active_version if version is None else version
        if target_ver is None:
            return None
        return self._adapter_states.get(target_ver)

    def predict(
        self,
        feature_vector: Sequence[float],
        *,
        version: int | None = None,
    ) -> Vector:
        """Apply the consolidated adapter ``W_total @ x`` for ``version`` (default: active)."""
        state = self.get_adapter_state(version)
        if state is None:
            return [0.0] * len(feature_vector)
        return matvec(state.effective_delta, feature_vector)

    def promote(self, candidate: CandidateArtifact) -> CandidateArtifact:
        """Promote a candidate adapter checkpoint to become the active version."""
        self._versions[candidate.version] = candidate
        self._active_version = candidate.version
        if candidate.version not in self._promoted_versions:
            self._promoted_versions.append(candidate.version)
        self._next_version = max(self._next_version, candidate.version + 1)

        export = self._dataset_exports.get(candidate.version)
        if export is not None:
            update_cycle_manifest_status(
                Path(export.cycle_manifest_path),
                status="promoted",
            )
        self._write_root_manifest()
        return candidate

    def rollback(self, version: int | None = None) -> CandidateArtifact | None:
        """Atomically rollback the active adapter pointer to a prior version (or None)."""
        previous_active = self._active_version
        if version is None:
            self._active_version = None
            target: CandidateArtifact | None = None
        else:
            if version not in self._versions:
                raise KeyError(f"Cannot rollback to unknown adapter version {version}.")
            self._active_version = version
            target = self._versions[version]

        self._rollback_history.append(
            {
                "from_version": previous_active,
                "to_version": version,
                "timestamp": datetime.now(UTC).isoformat(),
            }
        )
        # Mark the most recent unpromoted candidate as rolled_back if applicable.
        latest_ver = max(self._dataset_exports) if self._dataset_exports else None
        if (
            latest_ver is not None
            and latest_ver != version
            and latest_ver not in self._promoted_versions
        ):
            update_cycle_manifest_status(
                Path(self._dataset_exports[latest_ver].cycle_manifest_path),
                status="rolled_back",
            )
        self._write_root_manifest()
        return target

    def orthogonality_report(self) -> dict[str, Any]:
        """Return a structured audit report of subspace orthogonality across all versions."""
        lineage = self._active_lineage_versions()
        per_version: list[dict[str, Any]] = []
        overlaps: list[float] = []
        for ver, state in sorted(self._adapter_states.items()):
            entry = {
                "version": ver,
                "parent_version": state.parent_version,
                "engine": state.engine,
                "promoted": ver in self._promoted_versions,
                "in_active_lineage": ver in lineage,
                "orthogonality_loss": state.orthogonality_loss,
                "subspace_overlap": state.subspace_overlap,
                "task_loss": state.task_loss,
                "rem_margin_loss": state.rem_margin_loss,
                "effective_delta_norm": state.effective_delta_norm,
            }
            per_version.append(entry)
            if ver in lineage and state.parent_version is not None:
                overlaps.append(state.subspace_overlap)

        return {
            "backend_name": self.backend_name,
            "engine": self.config.engine,
            "model_id": self.config.model_id,
            "ortho_lambda": self.config.ortho_lambda,
            "active_version": self._active_version,
            "promoted_versions": list(self._promoted_versions),
            "active_lineage_versions": lineage,
            "prior_basis_count": len(lineage),
            "mean_lineage_subspace_overlap": (sum(overlaps) / len(overlaps) if overlaps else 0.0),
            "rollback_count": len(self._rollback_history),
            "versions": per_version,
        }

    def export_dpo_dataset(
        self,
        output_path: Path | None = None,
        *,
        version: int | None = None,
    ) -> Path:
        """Export REM DPO preference pairs JSONL for a version or merged promoted lineage."""
        if version is not None:
            export = self._dataset_exports.get(version)
            if export is None:
                raise KeyError(f"No dataset export found for adapter version {version}.")
            src = Path(export.rem_dpo_path)
            if output_path is None:
                return src
            output_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, output_path)
            return output_path

        # Default: aggregate all REM DPO pairs across promoted versions (or all if none promoted).
        target_versions = self._promoted_versions or sorted(self._dataset_exports)
        destination = output_path or (self.adapter_dir / "merged_rem_dpo_pairs.jsonl")
        destination.parent.mkdir(parents=True, exist_ok=True)
        seen_pair_ids: set[str] = set()
        lines: list[str] = []
        for ver in target_versions:
            export = self._dataset_exports.get(ver)
            if export is None:
                continue
            src = Path(export.rem_dpo_path)
            if not src.exists():
                continue
            for raw_line in src.read_text(encoding="utf-8").splitlines():
                stripped = raw_line.strip()
                if not stripped:
                    continue
                rec = json.loads(stripped)
                pair_id = str(rec.get("pair_id", stripped))
                if pair_id not in seen_pair_ids:
                    seen_pair_ids.add(pair_id)
                    lines.append(stripped)
        destination.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return destination
