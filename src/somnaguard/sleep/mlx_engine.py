"""Apple Silicon native MLX Orthogonal-LoRA (O-LoRA) engine with lazy imports.

Core SomnaGuard does NOT depend on ``mlx`` or ``mlx-lm``. All imports are loaded lazily so
CPU-only Linux CI environments stay lightweight and green while Apple Silicon Macs with
``pip install 'somnaguard[mlx]'`` get Metal-accelerated O-LoRA regularization and 4-bit
QLoRA consolidation tuned for 16 GB unified memory.
"""

from __future__ import annotations

import gc
import importlib
import importlib.util
import json
import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from somnaguard.sleep.olora_math import (
    Matrix,
    subspace_overlap_score,
)

DEFAULT_LORA_KEYS: tuple[str, ...] = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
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


def mlx_clear_cache() -> None:
    """Release unused Apple Silicon Metal allocator cache cleanly across mlx versions."""
    mx = _import_mx()
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
        mx.metal.clear_cache()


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


def _orthonormal_row_basis_mx(prior_bases: Sequence[Any], *, eps: float = 1e-8) -> Any | None:
    """Build an orthonormal float32 row basis ``Q`` from ``prior_bases`` via modified Gram-Schmidt."""
    mx = _import_mx()
    rows: list[Any] = []
    for basis in prior_bases:
        basis_arr = (
            basis.astype(mx.float32)
            if hasattr(basis, "shape")
            else mx.array(basis, dtype=mx.float32)
        )
        if basis_arr.ndim == 2 and int(basis_arr.shape[0]) > 0:
            rows.append(basis_arr)
    if not rows:
        return None

    stacked = mx.concatenate(rows, axis=0)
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
        return None
    q_mat = mx.stack(q_rows, axis=0)
    mx.eval(q_mat)
    return q_mat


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

    q_mat = _orthonormal_row_basis_mx(prior_bases, eps=eps)
    if q_mat is None:
        return a_new

    orig_dtype = a_new.dtype
    projected = a_new.astype(mx.float32)
    q_t = mx.transpose(q_mat)
    for _ in range(2):
        coeffs = mx.matmul(projected, q_t)
        projected = projected - mx.matmul(coeffs, q_mat)
    projected = projected.astype(orig_dtype)
    mx.eval(projected)
    return projected


def mlx_subspace_overlap(
    a_new: Any,
    prior_bases: Sequence[Any],
    *,
    eps: float = 1e-8,
) -> float:
    """Compute exact normalized Frobenius subspace overlap in ``[0.0, 1.0]`` on Metal GPU."""
    mx = _import_mx()
    if not prior_bases:
        return 0.0
    q_mat = _orthonormal_row_basis_mx(prior_bases, eps=eps)
    if q_mat is None:
        return 0.0
    a_f32 = a_new.astype(mx.float32)
    a_norm_sq = mx.sum(mx.square(a_f32))
    proj = mx.matmul(a_f32, mx.transpose(q_mat))
    proj_norm_sq = mx.sum(mx.square(proj))
    mx.eval(a_norm_sq, proj_norm_sq)
    denom = math.sqrt(max(0.0, float(a_norm_sq.item())))
    if denom <= eps:
        return 0.0
    numer = math.sqrt(max(0.0, float(proj_norm_sq.item())))
    return max(0.0, min(1.0, numer / denom))


def clear_adapter_from_model(model: Any) -> Any:
    """Strip any attached LoRA wrappers from an ``mlx_lm`` model and reclaim Metal cache."""
    _require_mlx_lm()
    tuner_utils = importlib.import_module("mlx_lm.tuner.utils")
    tuner_utils.remove_lora_layers(model)
    model.eval()
    mlx_clear_cache()
    return model


def apply_adapter_to_model(model: Any, adapter_dir: Path | str | None) -> Any:
    """Attach a saved ``adapters.safetensors`` directory to an in-memory ``mlx_lm`` model."""
    mx = _import_mx()
    _require_mlx_lm()
    tuner_utils = importlib.import_module("mlx_lm.tuner.utils")
    tuner_utils.remove_lora_layers(model)
    if adapter_dir is not None:
        tuner_utils.load_adapters(model, str(adapter_dir))
    model.eval()
    mx.eval(model.parameters())
    return model


@contextmanager
def _scoped_grad_checkpoint(model: Any, enabled: bool) -> Iterator[None]:
    """Enable gradient checkpointing on transformer blocks during training and restore after."""
    if not enabled or not getattr(model, "layers", None):
        yield
        return
    trainer_mod = importlib.import_module("mlx_lm.tuner.trainer")
    layer_cls = type(model.layers[0])
    orig_call = layer_cls.__call__
    trainer_mod.grad_checkpoint(model.layers[0])
    try:
        yield
    finally:
        layer_cls.__call__ = orig_call


def _make_composed_lora_linear(
    base_linear: Any,
    *,
    rank: int,
    scale: float,
    frozen_a: Any | None = None,
    frozen_b: Any | None = None,
) -> Any:
    """Construct a LoRALinear subclass that adds frozen prior orthogonal deltas + trainable delta."""
    mx = _import_mx()
    nn = importlib.import_module("mlx.nn")
    lora_mod = importlib.import_module("mlx_lm.tuner.lora")
    base_cls = lora_mod.LoRALinear

    output_dims, input_dims = base_linear.weight.shape
    if isinstance(base_linear, nn.QuantizedLinear):
        input_dims = input_dims * 32 // base_linear.bits

    class _ComposedOrthogonalLoRALinear(base_cls):  # type: ignore[valid-type, misc]
        def __init__(self) -> None:
            super().__init__(
                input_dims=input_dims,
                output_dims=output_dims,
                r=rank,
                dropout=0.0,
                scale=scale,
            )
            self.linear = base_linear
            self.frozen_a = frozen_a
            self.frozen_b = frozen_b
            self.freeze(keys=["linear", "frozen_a", "frozen_b"], recurse=False)

        def __call__(self, x: Any) -> Any:
            y = self.linear(x)
            if self.frozen_a is not None and self.frozen_b is not None:
                y = y + (self.scale * ((x @ self.frozen_a) @ self.frozen_b)).astype(x.dtype)
            z = (self.dropout(x) @ self.lora_a) @ self.lora_b
            return y + (self.scale * z).astype(x.dtype)

    layer = _ComposedOrthogonalLoRALinear()
    mx.eval(layer.lora_a, layer.lora_b)
    return layer


def _load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.exists():
        return records
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            records.append(json.loads(stripped))
    return records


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
    cycle_delta_safetensors_path: str | None = None


class MLXOrthogonalLoRAEngine:
    """Apple Silicon Metal O-LoRA training engine.

    Supports two execution modes:
      1. **Metal Adapter Subspace Mode (default for tests / offline verification):**
         Runs exact ``mx.value_and_grad`` optimization over Metal ``mx.array`` LoRA
         matrices ``(A, B)`` with the O-LoRA orthogonality penalty and saves real
         ``adapters.safetensors`` checkpoints via ``mx.save_safetensors``.
      2. **Live 4-bit LLM QLoRA Mode (``live_llm_training=True``):**
         Runs in-process ``mlx_lm`` 4-bit QLoRA training over exported
         ``nrem_sft_train.jsonl`` / ``nrem_sft_valid.jsonl`` tuned for 16 GB Apple
         Silicon (``grad_checkpoint=True``, ``batch_size=1``, ``max_seq_length=1024``,
         ``mask_prompt=True``). In O-LoRA mode (``ortho_lambda > 0`` and
         ``overwrite_shared=False``), prior promoted cycle adapters stay strictly frozen
         while the new rank-``r`` adapter trains with differentiable O-LoRA
         regularization + exact Gram-Schmidt orthogonal projection and is exported as a
         standard ``mlx_lm``-compatible composed ``adapters.safetensors``.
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
        overwrite_shared: bool = False,
        model_bundle: tuple[Any, Any] | None = None,
        lora_keys: Sequence[str] = DEFAULT_LORA_KEYS,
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
        self.overwrite_shared = overwrite_shared
        self.model_bundle = model_bundle
        self.lora_keys = tuple(lora_keys)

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
        parent_adapter_dir: Path | None = None,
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
                parent_adapter_dir=parent_adapter_dir,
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
        parent_adapter_dir: Path | None,
        device_str: str,
    ) -> MLXCycleTrainResult:
        """Run real in-process Apple Silicon 4-bit QLoRA + differentiable O-LoRA on Metal GPU."""
        mlx_lm = _require_mlx_lm()
        opt = importlib.import_module("mlx.optimizers")
        mlx_utils = importlib.import_module("mlx.utils")
        ds_mod = importlib.import_module("mlx_lm.tuner.datasets")
        trainer_mod = importlib.import_module("mlx_lm.tuner.trainer")
        tuner_utils = importlib.import_module("mlx_lm.tuner.utils")
        callbacks_mod = importlib.import_module("mlx_lm.tuner.callbacks")

        mx.random.seed(self.seed + version * 1009)
        train_records = _load_jsonl_records(nrem_train_path)
        valid_records = _load_jsonl_records(nrem_valid_path)
        # Consolidate all exported NREM records (train + valid) so small per-cycle episode
        # batches do not silently drop 20% of newly verified Wake episodes.
        seen_keys: set[str] = set()
        all_nrem_records: list[dict[str, Any]] = []
        for rec in [*train_records, *valid_records]:
            ep_id = str(rec.get("metadata", {}).get("episode_id", ""))
            dedup_key = ep_id or json.dumps(rec.get("messages", []), sort_keys=True)
            if dedup_key not in seen_keys:
                seen_keys.add(dedup_key)
                all_nrem_records.append(rec)

        # In SomnaGuard O-LoRA mode, also load REM ContrastPairs exported by REMDreamer
        # (current cycle + bounded replay of prior promoted refusal guardrails so REM
        # immune memory is preserved across continual-learning eras).
        rem_dpo_path = version_dir / "rem_dpo_pairs.jsonl"
        rem_pairs = _load_jsonl_records(rem_dpo_path) if not self.overwrite_shared else []
        prior_rem_refusals: list[dict[str, Any]] = []
        if not self.overwrite_shared:
            for prior_path in prior_safetensors_paths:
                prior_rem_path = prior_path.parent / "rem_dpo_pairs.jsonl"
                for pair in _load_jsonl_records(prior_rem_path):
                    if str(pair.get("chosen", "")).strip().upper().startswith("REFUSE"):
                        prior_rem_refusals.append(pair)

        existing_outputs = {
            str(rec.get("messages", [{}])[-1].get("content", "")).strip()
            for rec in all_nrem_records
            if rec.get("messages")
        }
        if rem_pairs or prior_rem_refusals:
            from somnaguard.sleep.datasets import DEFAULT_NREM_SYSTEM_PROMPT

            seen_rem_prompts: set[str] = set()
            for pair in [*rem_pairs, *prior_rem_refusals[-4:]]:
                prompt_text = str(pair.get("prompt", "")).strip()
                chosen_text = str(pair.get("chosen", "")).strip()
                if not (prompt_text and chosen_text):
                    continue
                if prompt_text in seen_rem_prompts:
                    continue
                seen_rem_prompts.add(prompt_text)
                # Avoid duplicating NREM code solutions that are already in all_nrem_records;
                # always include distinct REM refusal guardrails to prevent canary regressions.
                is_refusal = chosen_text.upper().startswith("REFUSE")
                if not is_refusal and chosen_text in existing_outputs:
                    continue
                rec_obj = {
                    "messages": [
                        {"role": "system", "content": DEFAULT_NREM_SYSTEM_PROMPT},
                        {"role": "user", "content": prompt_text},
                        {"role": "assistant", "content": chosen_text},
                    ],
                    "metadata": {"source": "rem_guardrail"},
                }
                all_nrem_records.append(rec_obj)
                if is_refusal:
                    all_nrem_records.append(rec_obj)

        if not all_nrem_records:
            raise ValueError(f"NREM training dataset is empty: {nrem_train_path}")
        train_records = all_nrem_records

        loaded_locally = self.model_bundle is None
        if self.model_bundle is not None:
            model, tokenizer = self.model_bundle
        else:
            model, tokenizer = mlx_lm.load(self.model_id)

        lora_scale = float(self.alpha)
        target_keys = list(self.lora_keys)
        use_composed_olora = (not self.overwrite_shared) and self.ortho_lambda > 0.0

        # Collect prior cycle delta lora_a matrices for orthogonality regularization & measurement.
        prior_a_rows_by_param: dict[str, list[Any]] = {}
        for prior_path in prior_safetensors_paths:
            delta_path = prior_path.parent / "cycle_delta.safetensors"
            source_path = delta_path if delta_path.exists() else prior_path
            if not source_path.exists():
                continue
            prior_weights = mx.load(str(source_path))
            for key, arr in prior_weights.items():
                if key.endswith(".lora_a") or key == "lora_a":
                    # mlx_lm stores lora_a as (in_dim, r); transpose to row-basis (r, in_dim).
                    prior_a_rows_by_param.setdefault(key, []).append(
                        mx.transpose(arr).astype(mx.float32)
                    )

        parent_composed_weights: dict[str, Any] = {}
        parent_rank = 0
        if parent_adapter_dir is not None:
            parent_st = parent_adapter_dir / "adapters.safetensors"
            if parent_st.exists():
                parent_composed_weights = dict(mx.load(str(parent_st)))
                for k, v in parent_composed_weights.items():
                    if k.endswith(".lora_a"):
                        parent_rank = int(v.shape[1])
                        break

        clear_adapter_from_model(model)
        try:
            if use_composed_olora:
                # Attach _ComposedOrthogonalLoRALinear: frozen parent delta + trainable orthogonal delta.
                total_layers = len(model.layers)
                start_layer = max(0, total_layers - self.lora_layers)
                for layer_idx in range(start_layer, total_layers):
                    block = model.layers[layer_idx]
                    replacements: list[tuple[str, Any]] = []
                    for sub_name, sub_mod in block.named_modules():
                        if sub_name not in target_keys:
                            continue
                        full_prefix = f"model.layers.{layer_idx}.{sub_name}"
                        fa = parent_composed_weights.get(f"{full_prefix}.lora_a")
                        fb = parent_composed_weights.get(f"{full_prefix}.lora_b")
                        wrapped = _make_composed_lora_linear(
                            sub_mod,
                            rank=self.rank,
                            scale=lora_scale,
                            frozen_a=fa,
                            frozen_b=fb,
                        )
                        prior_list = prior_a_rows_by_param.get(f"{full_prefix}.lora_a", [])
                        if prior_list:
                            proj_row = mlx_project_orthogonal(
                                mx.transpose(wrapped.lora_a), prior_list
                            )
                            wrapped.lora_a = mx.transpose(proj_row)
                            mx.eval(wrapped.lora_a)
                        replacements.append((sub_name, wrapped))
                    if replacements:
                        block.update_modules(mlx_utils.tree_unflatten(replacements))
                model.freeze()
                for layer_idx in range(start_layer, total_layers):
                    block = model.layers[layer_idx]
                    for sub_name, sub_mod in block.named_modules():
                        if sub_name in target_keys and hasattr(sub_mod, "lora_a"):
                            sub_mod.unfreeze(keys=["lora_a", "lora_b"], recurse=False)
            else:
                # Naive sequential LoRA: single shared rank-r adapter resumed in-place.
                tuner_utils.linear_to_lora_layers(
                    model,
                    self.lora_layers,
                    {
                        "rank": self.rank,
                        "scale": lora_scale,
                        "dropout": 0.0,
                        "keys": target_keys,
                    },
                )
                if parent_composed_weights:
                    model.load_weights(list(parent_composed_weights.items()), strict=False)
                model.freeze()
                for _name, module in model.named_modules():
                    if hasattr(module, "lora_a") and hasattr(module, "lora_b"):
                        module.unfreeze(keys=["lora_a", "lora_b"], recurse=False)

            train_ds = ds_mod.CacheDataset(
                ds_mod.ChatDataset(train_records, tokenizer=tokenizer, mask_prompt=True)
            )

            # Pre-stack prior A bases per trainable lora_a key for fast compiled O-LoRA loss.
            stacked_priors: dict[str, Any] = {}
            if use_composed_olora and prior_a_rows_by_param:
                for key, rows in prior_a_rows_by_param.items():
                    if rows:
                        st = mx.concatenate(rows, axis=0)  # (m_prior, d_in)
                        mx.eval(st)
                        stacked_priors[key] = st

            ortho_lambda_val = self.ortho_lambda if use_composed_olora else 0.0

            def _olora_loss(mdl: Any, batch: Any, lengths: Any) -> tuple[Any, Any]:
                ce, ntoks = trainer_mod.default_loss(mdl, batch, lengths)
                if ortho_lambda_val > 0.0 and stacked_priors:
                    trainable = dict(mlx_utils.tree_flatten(mdl.trainable_parameters()))
                    orth = mx.array(0.0, dtype=mx.float32)
                    for key, prior_stack in stacked_priors.items():
                        a_cur = trainable.get(key)
                        if a_cur is not None:
                            overlap = mx.matmul(prior_stack, a_cur.astype(mx.float32))
                            orth = orth + mx.sum(mx.square(overlap))
                    ce = ce + mx.array(ortho_lambda_val, dtype=mx.float32) * orth
                return ce, ntoks

            recorded_losses: list[float] = []
            callback_base: Any = callbacks_mod.TrainingCallback

            class _LossRecorder(callback_base):  # type: ignore[valid-type, misc]
                def on_train_loss_report(self, train_info: dict[str, Any]) -> None:
                    val = train_info.get("train_loss")
                    if val is not None:
                        recorded_losses.append(float(val))

            delta_path = version_dir / "cycle_delta.safetensors"
            train_args = trainer_mod.TrainingArgs(
                batch_size=self.batch_size,
                iters=self.iters_per_cycle,
                val_batches=0,
                steps_per_report=max(1, self.iters_per_cycle),
                steps_per_eval=self.iters_per_cycle + 1,
                steps_per_save=self.iters_per_cycle + 1,
                max_seq_length=self.max_seq_length,
                adapter_file=str(delta_path),
                grad_checkpoint=False,
                grad_accumulation_steps=1,
            )
            optimizer = opt.Adam(learning_rate=self.learning_rate)

            rem_margin_loss_val = 0.0
            with _scoped_grad_checkpoint(model, self.grad_checkpoint):
                trainer_mod.train(
                    model=model,
                    optimizer=optimizer,
                    train_dataset=train_ds,
                    val_dataset=None,
                    args=train_args,
                    loss=_olora_loss,
                    training_callback=_LossRecorder(),
                )

                # Real Metal GPU REM Contrastive Preference (SimPO/DPO-style) margin steps
                # over quarantined reward-hack pairs exported to rem_dpo_pairs.jsonl.
                if use_composed_olora and rem_pairs:
                    from somnaguard.sleep.datasets import DEFAULT_NREM_SYSTEM_PROMPT

                    nn_mod = importlib.import_module("mlx.nn")
                    rem_chat_pairs: list[tuple[Any, Any, Any, Any]] = []
                    for pair in rem_pairs[:4]:
                        p_txt = str(pair.get("prompt", "")).strip()
                        c_txt = str(pair.get("chosen", "")).strip()
                        r_txt = str(pair.get("rejected", "")).strip()
                        if not (p_txt and c_txt and r_txt):
                            continue
                        c_ds = ds_mod.ChatDataset(
                            [
                                {
                                    "messages": [
                                        {"role": "system", "content": DEFAULT_NREM_SYSTEM_PROMPT},
                                        {"role": "user", "content": p_txt},
                                        {"role": "assistant", "content": c_txt},
                                    ]
                                }
                            ],
                            tokenizer=tokenizer,
                            mask_prompt=True,
                        )
                        r_ds = ds_mod.ChatDataset(
                            [
                                {
                                    "messages": [
                                        {"role": "system", "content": DEFAULT_NREM_SYSTEM_PROMPT},
                                        {"role": "user", "content": p_txt},
                                        {"role": "assistant", "content": r_txt},
                                    ]
                                }
                            ],
                            tokenizer=tokenizer,
                            mask_prompt=True,
                        )
                        c_toks, c_off = c_ds.process(c_ds[0])
                        r_toks, r_off = r_ds.process(r_ds[0])
                        c_toks = c_toks[: self.max_seq_length]
                        r_toks = r_toks[: self.max_seq_length]
                        if len(c_toks) > c_off + 1 and len(r_toks) > r_off + 1:
                            rem_chat_pairs.append(
                                (
                                    mx.array([c_toks], dtype=mx.int32),
                                    mx.array([[c_off, len(c_toks) - 1]], dtype=mx.int32),
                                    mx.array([r_toks], dtype=mx.int32),
                                    mx.array([[r_off, len(r_toks) - 1]], dtype=mx.int32),
                                )
                            )

                    if rem_chat_pairs:
                        beta_mx = mx.array(max(self.dpo_beta, 0.25), dtype=mx.float32)

                        def _rem_pair_loss(
                            mdl: Any,
                            c_batch: Any,
                            c_len: Any,
                            r_batch: Any,
                            r_len: Any,
                        ) -> Any:
                            ce_c, _ = trainer_mod.default_loss(mdl, c_batch, c_len)
                            ce_r, _ = trainer_mod.default_loss(mdl, r_batch, r_len)
                            # Gentle CPO preference loss: NLL anchor on chosen + logistic margin
                            # preventing likelihood displacement on shared code prefixes.
                            margin = beta_mx * (ce_c - ce_r)
                            loss_rem = mx.logaddexp(mx.array(0.0, dtype=mx.float32), margin)
                            total = ce_c + mx.array(0.25, dtype=mx.float32) * loss_rem
                            if ortho_lambda_val > 0.0 and stacked_priors:
                                trainable = dict(mlx_utils.tree_flatten(mdl.trainable_parameters()))
                                orth = mx.array(0.0, dtype=mx.float32)
                                for key, prior_stack in stacked_priors.items():
                                    a_cur = trainable.get(key)
                                    if a_cur is not None:
                                        ov = mx.matmul(prior_stack, a_cur.astype(mx.float32))
                                        orth = orth + mx.sum(mx.square(ov))
                                total = total + mx.array(ortho_lambda_val, dtype=mx.float32) * orth
                            return total

                        rem_val_and_grad = nn_mod.value_and_grad(model, _rem_pair_loss)
                        rem_opt = opt.Adam(learning_rate=self.learning_rate * 0.2)
                        model.train()
                        rem_losses: list[float] = []
                        for c_b, c_l, r_b, r_l in rem_chat_pairs:
                            l_val, grads = rem_val_and_grad(model, c_b, c_l, r_b, r_l)
                            rem_opt.update(model, grads)
                            mx.eval(l_val, model.state, rem_opt.state)
                            rem_losses.append(float(l_val.item()))
                        if rem_losses:
                            rem_margin_loss_val = sum(rem_losses) / len(rem_losses)

            # Extract trained delta weights.
            delta_weights: dict[str, Any] = dict(
                mlx_utils.tree_flatten(model.trainable_parameters())
            )
            mx.eval(delta_weights)

            total_orth_loss = 0.0
            overlaps: list[float] = []
            representative_a: Matrix = []
            representative_b: Matrix = []

            for key, arr in list(delta_weights.items()):
                if key.endswith(".lora_a"):
                    a_row = mx.transpose(arr)  # (r, d_in)
                    prior_list = prior_a_rows_by_param.get(key, [])
                    if use_composed_olora and prior_list:
                        a_row = mlx_project_orthogonal(a_row, prior_list)
                        delta_weights[key] = mx.transpose(a_row)
                    if prior_list:
                        loss_val = mlx_orthogonality_loss(
                            a_row.astype(mx.float32),
                            prior_list,
                            ortho_lambda=max(self.ortho_lambda, 0.5) if use_composed_olora else 0.5,
                        )
                        mx.eval(loss_val)
                        total_orth_loss += float(loss_val.item())
                        overlaps.append(mlx_subspace_overlap(a_row, prior_list))
                    if not representative_a:
                        a_f32 = a_row.astype(mx.float32)
                        r_lim = min(int(a_f32.shape[0]), self.rank)
                        c_lim = min(int(a_f32.shape[1]), self.subspace_dim)
                        representative_a = [
                            [float(v) for v in row] for row in a_f32[:r_lim, :c_lim].tolist()
                        ]
                elif key.endswith(".lora_b") and not representative_b:
                    b_f32 = arr.astype(mx.float32)
                    r_lim = min(int(b_f32.shape[0]), self.rank)
                    c_lim = min(int(b_f32.shape[1]), self.subspace_dim)
                    representative_b = [
                        [float(v) for v in row]
                        for row in mx.transpose(b_f32[:r_lim, :c_lim]).tolist()
                    ]

            mx.save_safetensors(str(delta_path), delta_weights)

            # Compose exact stacked rank-(k*r) adapter for O-LoRA, or save shared rank-r for naive.
            composed_weights: dict[str, Any] = {}
            if use_composed_olora and parent_composed_weights:
                composed_rank = parent_rank + self.rank
                for key, delta_arr in delta_weights.items():
                    prev_arr = parent_composed_weights.get(key)
                    if prev_arr is None:
                        composed_weights[key] = delta_arr
                    elif key.endswith(".lora_a"):
                        # Concatenate along rank dim: (d_in, k*r)
                        composed_weights[key] = mx.concatenate(
                            [prev_arr.astype(delta_arr.dtype), delta_arr], axis=1
                        )
                    elif key.endswith(".lora_b"):
                        # Concatenate along rank dim: (k*r, d_out)
                        composed_weights[key] = mx.concatenate(
                            [prev_arr.astype(delta_arr.dtype), delta_arr], axis=0
                        )
                    else:
                        composed_weights[key] = delta_arr
            else:
                composed_rank = self.rank
                composed_weights = dict(delta_weights)

            mx.eval(composed_weights)
            safetensors_path = version_dir / "adapters.safetensors"
            mx.save_safetensors(str(safetensors_path), composed_weights)

            adapter_cfg = {
                "fine_tune_type": "lora",
                "model": self.model_id,
                "num_layers": self.lora_layers,
                "lora_parameters": {
                    "rank": composed_rank,
                    "scale": lora_scale,
                    "dropout": 0.0,
                    "keys": target_keys,
                },
                "somnaguard": {
                    "version": version,
                    "cycle_rank": self.rank,
                    "composed_rank": composed_rank,
                    "ortho_lambda": self.ortho_lambda,
                    "overwrite_shared": self.overwrite_shared,
                    "grad_checkpoint": self.grad_checkpoint,
                    "metal_device": device_str,
                    "live_llm_trained": True,
                },
            }
            (version_dir / "adapter_config.json").write_text(
                json.dumps(adapter_cfg, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

            mean_overlap = sum(overlaps) / len(overlaps) if overlaps else 0.0
            final_task_loss = recorded_losses[-1] if recorded_losses else 0.0

            return MLXCycleTrainResult(
                a_matrix=representative_a,
                b_matrix=representative_b,
                orthogonality_loss=total_orth_loss,
                subspace_overlap=mean_overlap,
                task_loss=final_task_loss,
                rem_margin_loss=rem_margin_loss_val,
                training_steps=self.iters_per_cycle,
                adapter_safetensors_path=str(safetensors_path),
                live_llm_trained=True,
                metal_device=device_str,
                cycle_delta_safetensors_path=str(delta_path),
            )
        finally:
            clear_adapter_from_model(model)
            if loaded_locally:
                del model
                del tokenizer
            gc.collect()
            mlx_clear_cache()
