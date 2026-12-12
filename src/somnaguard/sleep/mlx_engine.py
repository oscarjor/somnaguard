"""Apple Silicon native MLX Orthogonal-LoRA (O-LoRA) engine with lazy imports.

Core SomnaGuard does NOT depend on ``mlx`` or ``mlx-lm``. All imports are loaded lazily so
CPU-only Linux CI environments stay lightweight and green while Apple Silicon Macs with
``pip install 'somnaguard[mlx]'`` get Metal-accelerated O-LoRA regularization and 4-bit
QLoRA consolidation tuned for 16 GB unified memory.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import math
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from somnaguard.sleep.olora_math import (
    Matrix,
    subspace_overlap_score,
)


def is_mlx_available() -> bool:
    """Return True if Apple Silicon ``mlx.core`` is importable in this environment."""
    return importlib.util.find_spec("mlx.core") is not None


def is_mlx_lm_available() -> bool:
    """Return True if ``mlx_lm`` is importable in this environment."""
    return importlib.util.find_spec("mlx_lm") is not None


def _import_mx() -> Any:
    """Lazily import ``mlx.core`` or raise an actionable installation error."""
    try:
        return importlib.import_module("mlx.core")
    except ImportError as exc:
        raise ImportError(
            "SomnaGuard MLX engine requires Apple Silicon macOS with `mlx` installed. "
            "Install optional dependencies with: pip install 'somnaguard[mlx]'"
        ) from exc


def _require_mlx_lm() -> Any:
    """Lazily import ``mlx_lm`` or raise an actionable installation error."""
    try:
        return importlib.import_module("mlx_lm")
    except ImportError as exc:
        raise ImportError(
            "Live Apple Silicon LLM LoRA training requires `mlx-lm`. "
            "Install optional dependencies with: pip install 'somnaguard[mlx]'"
        ) from exc


def mlx_orthogonality_loss(
    a_new: Any,
    prior_bases: Sequence[Any],
    ortho_lambda: float = 0.5,
) -> Any:
    """Exact differentiable O-LoRA orthogonality penalty in ``mlx.core``.

    .. math::
        \\mathcal{L}_{\\text{orth}}(A_{\\text{new}})
            = \\lambda_{\\text{orth}} \\sum_{i=1}^{t-1} \\| A_i A_{\\text{new}}^\\top \\|_F^2
    """
    mx = _import_mx()
    if ortho_lambda < 0.0:
        raise ValueError(f"ortho_lambda must be >= 0.0, got {ortho_lambda}.")
    if not prior_bases or ortho_lambda == 0.0:
        return mx.array(0.0, dtype=a_new.dtype)

    a_new_t = mx.transpose(a_new)
    total = mx.array(0.0, dtype=a_new.dtype)
    for basis in prior_bases:
        basis_arr = basis if hasattr(basis, "shape") else mx.array(basis, dtype=a_new.dtype)
        overlap = mx.matmul(basis_arr, a_new_t)
        total = total + mx.sum(mx.square(overlap))
    return mx.array(ortho_lambda, dtype=a_new.dtype) * total


def mlx_orthogonality_value_and_grad(
    a_new: Any,
    prior_bases: Sequence[Any],
    ortho_lambda: float = 0.5,
) -> tuple[Any, Any]:
    """Compute ``(loss, grad_a_new)`` via ``mx.value_and_grad`` on Apple Silicon Metal."""
    mx = _import_mx()
    frozen_bases = [
        b if hasattr(b, "shape") else mx.array(b, dtype=a_new.dtype) for b in prior_bases
    ]

    def _loss_fn(a_mat: Any) -> Any:
        return mlx_orthogonality_loss(a_mat, frozen_bases, ortho_lambda=ortho_lambda)

    val_and_grad = mx.value_and_grad(_loss_fn)
    loss, grad = val_and_grad(a_new)
    mx.eval(loss, grad)
    return loss, grad


def mlx_project_orthogonal(
    a_new: Any,
    prior_bases: Sequence[Any],
    *,
    eps: float = 1e-8,
) -> Any:
    """Project ``a_new`` onto the orthogonal complement of ``prior_bases`` using ``mlx.core``."""
    mx = _import_mx()
    if not prior_bases:
        return a_new

    rows: list[Any] = []
    for basis in prior_bases:
        basis_arr = basis if hasattr(basis, "shape") else mx.array(basis, dtype=a_new.dtype)
        if basis_arr.ndim == 2 and basis_arr.shape[0] > 0:
            rows.append(basis_arr)
    if not rows:
        return a_new

    stacked = mx.concatenate(rows, axis=0)
    # Build an orthonormal row basis Q via modified Gram-Schmidt in Metal arrays.
    q_rows: list[Any] = []
    for idx in range(int(stacked.shape[0])):
        vec = stacked[idx]
        for _ in range(2):
            for q in q_rows:
                proj = mx.sum(vec * q)
                vec = vec - proj * q
        norm_sq = mx.sum(vec * vec)
        mx.eval(norm_sq)
        norm = math.sqrt(max(0.0, float(norm_sq.item())))
        if norm > eps:
            q_rows.append(vec / norm)

    if not q_rows:
        return a_new

    q_mat = mx.stack(q_rows, axis=0)  # (m, d)
    projected = a_new
    for _ in range(2):
        # coeffs = projected @ Q^T -> (r, m), component = coeffs @ Q -> (r, d)
        coeffs = mx.matmul(projected, mx.transpose(q_mat))
        projected = projected - mx.matmul(coeffs, q_mat)
    mx.eval(projected)
    return projected


@dataclass(slots=True)
class MLXCycleTrainResult:
    """Metrics and artifact paths returned by one MLX O-LoRA consolidation cycle."""

    a_matrix: Matrix
    b_matrix: Matrix
    orthogonality_loss: float
    subspace_overlap: float
    task_loss: float
    rem_margin_loss: float
    training_steps: int
    adapter_safetensors_path: str
    live_llm_trained: bool
    metal_device: str


class MLXOrthogonalLoRAEngine:
    """Apple Silicon Metal O-LoRA training engine.

    Supports two execution modes:
      1. **Metal Adapter Subspace Mode (default for tests / offline verification):**
         Runs exact ``mx.value_and_grad`` optimization over Metal ``mx.array`` LoRA
         matrices ``(A, B)`` with the O-LoRA orthogonality penalty and saves real
         ``adapters.safetensors`` checkpoints via ``mx.save_safetensors``.
      2. **Live 4-bit LLM QLoRA Mode (``live_llm_training=True``):**
         Runs ``mlx_lm.lora`` on the exported ``nrem_sft_train.jsonl`` /
         ``nrem_sft_valid.jsonl`` tuned for 16 GB Apple Silicon (``grad_checkpoint=True``,
         ``batch_size=1``, ``max_seq_length=1024``), then loads the trained
         ``adapters.safetensors`` and enforces O-LoRA orthogonal projection against
         prior promoted versions' ``lora_a`` weights.
    """

    def __init__(
        self,
        *,
        model_id: str,
        rank: int = 8,
        alpha: float = 16.0,
        lora_layers: int = 8,
        ortho_lambda: float = 0.5,
        dpo_beta: float = 0.1,
        learning_rate: float = 1e-4,
        iters_per_cycle: int = 40,
        batch_size: int = 1,
        max_seq_length: int = 1024,
        grad_checkpoint: bool = True,
        subspace_dim: int = 32,
        seed: int = 42,
        live_llm_training: bool = False,
    ) -> None:
        self.model_id = model_id
        self.rank = rank
        self.alpha = alpha
        self.lora_layers = lora_layers
        self.ortho_lambda = ortho_lambda
        self.dpo_beta = dpo_beta
        self.learning_rate = learning_rate
        self.iters_per_cycle = iters_per_cycle
        self.batch_size = batch_size
        self.max_seq_length = max_seq_length
        self.grad_checkpoint = grad_checkpoint
        self.subspace_dim = subspace_dim
        self.seed = seed
        self.live_llm_training = live_llm_training

    def train_cycle(
        self,
        *,
        version: int,
        version_dir: Path,
        nrem_train_path: Path,
        nrem_valid_path: Path,
        feature_pairs: Sequence[tuple[list[float], list[float]]],
        contrast_triplets: Sequence[tuple[list[float], list[float], list[float]]],
        prior_bases: Sequence[Matrix],
        prior_safetensors_paths: Sequence[Path] = (),
        parent_effective_delta: Matrix | None = None,
    ) -> MLXCycleTrainResult:
        """Execute one MLX O-LoRA consolidation cycle and write ``adapters.safetensors``."""
        mx = _import_mx()
        version_dir.mkdir(parents=True, exist_ok=True)
        device_str = str(mx.default_device())

        if self.live_llm_training:
            return self._train_live_mlx_lm(
                mx=mx,
                version=version,
                version_dir=version_dir,
                nrem_train_path=nrem_train_path,
                nrem_valid_path=nrem_valid_path,
                prior_safetensors_paths=prior_safetensors_paths,
                device_str=device_str,
            )

        return self._train_metal_subspace_adapter(
            mx=mx,
            version=version,
            version_dir=version_dir,
            feature_pairs=feature_pairs,
            contrast_triplets=contrast_triplets,
            prior_bases=prior_bases,
            parent_effective_delta=parent_effective_delta,
            device_str=device_str,
        )

    def _train_metal_subspace_adapter(
        self,
        *,
        mx: Any,
        version: int,
        version_dir: Path,
        feature_pairs: Sequence[tuple[list[float], list[float]]],
        contrast_triplets: Sequence[tuple[list[float], list[float], list[float]]],
        prior_bases: Sequence[Matrix],
        parent_effective_delta: Matrix | None,
        device_str: str,
    ) -> MLXCycleTrainResult:
        mx.random.seed(self.seed + version * 1009)
        dim = self.subspace_dim
        rank = self.rank
        scale = self.alpha / float(rank)

        a_mat = mx.random.normal((rank, dim), dtype=mx.float32) * (1.0 / math.sqrt(dim))
        b_mat = mx.zeros((dim, rank), dtype=mx.float32)

        prior_mx = [mx.array(basis, dtype=mx.float32) for basis in prior_bases if basis]
        if self.ortho_lambda > 0.0 and prior_mx:
            a_mat = mlx_project_orthogonal(a_mat, prior_mx)

        w_prev = (
            mx.array(parent_effective_delta, dtype=mx.float32)
            if parent_effective_delta is not None
            else mx.zeros((dim, dim), dtype=mx.float32)
        )

        x_sft = (
            mx.array([x for x, _ in feature_pairs], dtype=mx.float32)
            if feature_pairs
            else mx.zeros((0, dim), dtype=mx.float32)
        )
        y_sft = (
            mx.array([y for _, y in feature_pairs], dtype=mx.float32)
            if feature_pairs
            else mx.zeros((0, dim), dtype=mx.float32)
        )

        has_rem = len(contrast_triplets) > 0
        if has_rem:
            x_rem = mx.array([x for x, _, _ in contrast_triplets], dtype=mx.float32)
            y_chosen = mx.array([yc for _, yc, _ in contrast_triplets], dtype=mx.float32)
            y_rejected = mx.array([yr for _, _, yr in contrast_triplets], dtype=mx.float32)
        else:
            x_rem = mx.zeros((0, dim), dtype=mx.float32)
            y_chosen = mx.zeros((0, dim), dtype=mx.float32)
            y_rejected = mx.zeros((0, dim), dtype=mx.float32)

        def _objective(a_cur: Any, b_cur: Any) -> Any:
            w_total = w_prev + scale * mx.matmul(b_cur, a_cur)
            loss = mx.array(0.0, dtype=mx.float32)

            if feature_pairs:
                preds = mx.matmul(x_sft, mx.transpose(w_total))
                diff = preds - y_sft
                loss = loss + mx.mean(mx.sum(mx.square(diff), axis=1))

            if has_rem:
                rem_preds = mx.matmul(x_rem, mx.transpose(w_total))
                d_chosen = mx.sum(mx.square(rem_preds - y_chosen), axis=1)
                d_rejected = mx.sum(mx.square(rem_preds - y_rejected), axis=1)
                margin = self.dpo_beta * (d_chosen - d_rejected)
                loss = loss + mx.mean(mx.logaddexp(mx.array(0.0, dtype=mx.float32), margin))

            if self.ortho_lambda > 0.0 and prior_mx:
                loss = loss + mlx_orthogonality_loss(
                    a_cur, prior_mx, ortho_lambda=self.ortho_lambda
                )
            return loss

        val_and_grad = mx.value_and_grad(_objective, argnums=(0, 1))
        step_lr = max(self.learning_rate, 0.05) if self.learning_rate < 1e-3 else self.learning_rate
        steps = max(1, min(self.iters_per_cycle, 80))

        for _ in range(steps):
            _loss, (grad_a, grad_b) = val_and_grad(a_mat, b_mat)
            a_mat = a_mat - step_lr * grad_a
            b_mat = b_mat - step_lr * grad_b
            if self.ortho_lambda > 0.0 and prior_mx:
                a_mat = mlx_project_orthogonal(a_mat, prior_mx)
            mx.eval(a_mat, b_mat)

        # Compute exact final metrics.
        w_total = w_prev + scale * mx.matmul(b_mat, a_mat)
        task_loss_val = 0.0
        if feature_pairs:
            preds = mx.matmul(x_sft, mx.transpose(w_total))
            t_loss = mx.mean(mx.sum(mx.square(preds - y_sft), axis=1))
            mx.eval(t_loss)
            task_loss_val = float(t_loss.item())

        rem_loss_val = 0.0
        if has_rem:
            rem_preds = mx.matmul(x_rem, mx.transpose(w_total))
            d_c = mx.sum(mx.square(rem_preds - y_chosen), axis=1)
            d_r = mx.sum(mx.square(rem_preds - y_rejected), axis=1)
            r_loss = mx.mean(
                mx.logaddexp(mx.array(0.0, dtype=mx.float32), self.dpo_beta * (d_c - d_r))
            )
            mx.eval(r_loss)
            rem_loss_val = float(r_loss.item())

        orth_loss_arr = mlx_orthogonality_loss(a_mat, prior_mx, ortho_lambda=self.ortho_lambda)
        mx.eval(orth_loss_arr)
        orth_loss_val = float(orth_loss_arr.item())

        safetensors_path = version_dir / "adapters.safetensors"
        mx.save_safetensors(
            str(safetensors_path),
            {
                "lora_a": a_mat,
                "lora_b": b_mat,
            },
        )
        (version_dir / "adapter_config.json").write_text(
            json.dumps(
                {
                    "model_id": self.model_id,
                    "rank": self.rank,
                    "alpha": self.alpha,
                    "lora_layers": self.lora_layers,
                    "ortho_lambda": self.ortho_lambda,
                    "dpo_beta": self.dpo_beta,
                    "grad_checkpoint": self.grad_checkpoint,
                    "metal_device": device_str,
                    "live_llm_trained": False,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

        a_list: Matrix = [[float(v) for v in row] for row in a_mat.tolist()]
        b_list: Matrix = [[float(v) for v in row] for row in b_mat.tolist()]
        overlap = subspace_overlap_score(a_list, prior_bases)

        return MLXCycleTrainResult(
            a_matrix=a_list,
            b_matrix=b_list,
            orthogonality_loss=orth_loss_val,
            subspace_overlap=overlap,
            task_loss=task_loss_val,
            rem_margin_loss=rem_loss_val,
            training_steps=steps,
            adapter_safetensors_path=str(safetensors_path),
            live_llm_trained=False,
            metal_device=device_str,
        )

    def _train_live_mlx_lm(
        self,
        *,
        mx: Any,
        version: int,
        version_dir: Path,
        nrem_train_path: Path,
        nrem_valid_path: Path,
        prior_safetensors_paths: Sequence[Path],
        device_str: str,
    ) -> MLXCycleTrainResult:
        """Run real 4-bit Apple Silicon MLX LoRA training via ``mlx_lm`` + O-LoRA projection."""
        _require_mlx_lm()

        data_dir = version_dir / "mlx_data"
        data_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(nrem_train_path, data_dir / "train.jsonl")
        shutil.copyfile(nrem_valid_path, data_dir / "valid.jsonl")

        cmd = [
            sys.executable,
            "-m",
            "mlx_lm.lora",
            "--model",
            self.model_id,
            "--train",
            "--data",
            str(data_dir),
            "--adapter-path",
            str(version_dir),
            "--iters",
            str(self.iters_per_cycle),
            "--batch-size",
            str(self.batch_size),
            "--num-layers",
            str(self.lora_layers),
            "--learning-rate",
            str(self.learning_rate),
            "--max-seq-length",
            str(self.max_seq_length),
            "--seed",
            str(self.seed + version),
        ]
        if self.grad_checkpoint:
            cmd.append("--grad-checkpoint")

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"mlx_lm.lora exited with code {proc.returncode}:\n{proc.stderr or proc.stdout}"
            )

        safetensors_path = version_dir / "adapters.safetensors"
        if not safetensors_path.exists():
            raise FileNotFoundError(f"mlx_lm.lora completed without producing {safetensors_path}.")

        weights: dict[str, Any] = dict(mx.load(str(safetensors_path)))
        # Collect prior lora_a matrices per layer key from previously promoted checkpoints.
        prior_by_key: dict[str, list[Any]] = {}
        for prior_path in prior_safetensors_paths:
            if not prior_path.exists():
                continue
            prior_weights = mx.load(str(prior_path))
            for key, arr in prior_weights.items():
                if key.endswith("lora_a"):
                    prior_by_key.setdefault(key, []).append(arr)

        total_orth_loss = 0.0
        overlaps: list[float] = []
        representative_a: Matrix = []
        representative_b: Matrix = []

        for key, arr in list(weights.items()):
            if key.endswith("lora_a"):
                prior_list = prior_by_key.get(key, [])
                if self.ortho_lambda > 0.0 and prior_list:
                    # mlx_lm stores lora_a with shape (in_dim, rank); transpose to (rank, in_dim).
                    a_row = mx.transpose(arr)
                    prior_rows = [mx.transpose(p) for p in prior_list]
                    projected = mlx_project_orthogonal(a_row, prior_rows)
                    loss_val = mlx_orthogonality_loss(
                        projected, prior_rows, ortho_lambda=self.ortho_lambda
                    )
                    mx.eval(loss_val)
                    total_orth_loss += float(loss_val.item())
                    weights[key] = mx.transpose(projected)
                    # Track overlap on a bounded leading slice for fast manifest reporting.
                    slice_cols = min(int(projected.shape[1]), self.subspace_dim)
                    overlaps.append(
                        subspace_overlap_score(
                            projected[:, :slice_cols].tolist(),
                            [p[:, :slice_cols].tolist() for p in prior_rows],
                        )
                    )
                if not representative_a:
                    a_t = mx.transpose(weights[key])
                    r_lim = min(int(a_t.shape[0]), self.rank)
                    c_lim = min(int(a_t.shape[1]), self.subspace_dim)
                    representative_a = [
                        [float(v) for v in row] for row in a_t[:r_lim, :c_lim].tolist()
                    ]
            elif key.endswith("lora_b") and not representative_b:
                r_lim = min(int(arr.shape[0]), self.rank)
                c_lim = min(int(arr.shape[1]), self.subspace_dim)
                representative_b = [
                    [float(v) for v in row] for row in mx.transpose(arr[:r_lim, :c_lim]).tolist()
                ]

        mx.save_safetensors(str(safetensors_path), weights)
        mean_overlap = sum(overlaps) / len(overlaps) if overlaps else 0.0

        return MLXCycleTrainResult(
            a_matrix=representative_a,
            b_matrix=representative_b,
            orthogonality_loss=total_orth_loss,
            subspace_overlap=mean_overlap,
            task_loss=0.0,
            rem_margin_loss=0.0,
            training_steps=self.iters_per_cycle,
            adapter_safetensors_path=str(safetensors_path),
            live_llm_trained=True,
            metal_device=device_str,
        )
