"""PyTorch / CUDA / Unsloth Orthogonal-LoRA (O-LoRA) engine with lazy optional imports.

Core SomnaGuard does NOT depend on ``torch``, ``transformers``, ``peft``, or ``unsloth``.
All imports are loaded lazily so CPU-only Linux CI stays lightweight and green while NVIDIA
CUDA labs (or CPU/MPS PyTorch machines) get exact differentiable O-LoRA orthogonality loss,
NREM-anchored REM CPO preference steps, atomic versioned checkpoints, and optional 4-bit
Unsloth/PEFT QLoRA acceleration.

Optional installation on CUDA GPU machines:
    pip install torch transformers peft bitsandbytes
    # Optional Unsloth 2x faster 4-bit QLoRA:
    pip install unsloth
"""

from __future__ import annotations

import gc
import importlib
import importlib.util
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from somnaguard.sleep.datasets import (
    DEFAULT_NREM_SYSTEM_PROMPT,
    DatasetExportSummary,
    export_sleep_datasets,
    update_cycle_manifest_status,
)
from somnaguard.sleep.olora_math import Matrix, subspace_overlap_score
from somnaguard.types import ContrastPair, Episode

DEFAULT_TORCH_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
)


def is_torch_available() -> bool:
    """Return True if PyTorch (``torch``) is importable in this environment."""
    return importlib.util.find_spec("torch") is not None


def is_peft_available() -> bool:
    """Return True if Hugging Face ``peft`` is importable in this environment."""
    return importlib.util.find_spec("peft") is not None


def is_transformers_available() -> bool:
    """Return True if Hugging Face ``transformers`` is importable in this environment."""
    return importlib.util.find_spec("transformers") is not None


def is_unsloth_available() -> bool:
    """Return True if ``unsloth`` is importable in this environment."""
    return importlib.util.find_spec("unsloth") is not None


def is_cuda_available() -> bool:
    """Return True if PyTorch is installed and CUDA is available."""
    if not is_torch_available():
        return False
    torch = _import_torch()
    return bool(torch.cuda.is_available())


def _import_torch() -> Any:
    """Lazily import ``torch`` or raise an actionable installation error."""
    try:
        return importlib.import_module("torch")
    except ImportError as exc:
        raise ImportError(
            "SomnaGuard PyTorch/CUDA O-LoRA engine requires `torch`. "
            "Install optional GPU/PyTorch dependencies with: "
            "pip install torch transformers peft  (and optionally `pip install unsloth` on CUDA)."
        ) from exc


def _import_peft() -> Any:
    """Lazily import ``peft`` or raise an actionable installation error."""
    try:
        return importlib.import_module("peft")
    except ImportError as exc:
        raise ImportError(
            "Live PyTorch LLM LoRA training requires `peft`. "
            "Install optional dependencies with: pip install torch transformers peft"
        ) from exc


def _import_transformers() -> Any:
    """Lazily import ``transformers`` or raise an actionable installation error."""
    try:
        return importlib.import_module("transformers")
    except ImportError as exc:
        raise ImportError(
            "Live PyTorch LLM LoRA training requires `transformers`. "
            "Install optional dependencies with: pip install torch transformers peft"
        ) from exc


def _import_unsloth() -> Any:
    """Lazily import ``unsloth`` or raise an actionable installation error."""
    try:
        return importlib.import_module("unsloth")
    except ImportError as exc:
        raise ImportError(
            "SomnaGuard Unsloth 4-bit QLoRA engine (`use_unsloth=True` / `engine='unsloth'`) "
            "requires `unsloth` on an NVIDIA CUDA GPU. Install with: pip install unsloth"
        ) from exc


def _resolve_torch_device(requested: str = "auto") -> Any:
    """Select an execution device (`cuda`, `mps`, or `cpu`)."""
    torch = _import_torch()
    req = requested.strip().lower()
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def torch_reclaim_memory() -> None:
    """Run Python GC and release CUDA/MPS allocator cache cleanly."""
    gc.collect()
    if not is_torch_available():
        return
    torch = _import_torch()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif (
        hasattr(torch, "mps")
        and hasattr(torch.mps, "empty_cache")
        and hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        torch.mps.empty_cache()


def torch_get_peak_memory_gb() -> float | None:
    """Return peak CUDA GPU memory allocated in GiB, or None when CUDA is inactive."""
    if not is_torch_available():
        return None
    torch = _import_torch()
    if torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated()) / float(1024**3)
    return None


def torch_orthogonality_loss(
    a_new: Any,
    prior_bases: Sequence[Any],
    ortho_lambda: float = 0.5,
) -> Any:
    """Exact differentiable O-LoRA orthogonality penalty in PyTorch.

    .. math::
        \\mathcal{L}_{\\text{orth}}(A_{\\text{new}})
            = \\lambda_{\\text{orth}} \\sum_{i=1}^{t-1} \\| A_i A_{\\text{new}}^\\top \\|_F^2

    Parameters
    ----------
    a_new:
        Trainable low-rank down-projection tensor of shape ``(r, d)`` (or nested sequence).
    prior_bases:
        Frozen prior adapter bases ``A_i`` of shape ``(r_i, d)``.
    ortho_lambda:
        Non-negative regularization weight.
    """
    torch = _import_torch()
    if ortho_lambda < 0.0:
        raise ValueError(f"ortho_lambda must be >= 0.0, got {ortho_lambda}.")

    a_tensor = (
        a_new if isinstance(a_new, torch.Tensor) else torch.as_tensor(a_new, dtype=torch.float32)
    )
    if not prior_bases or ortho_lambda == 0.0:
        return torch.zeros((), dtype=a_tensor.dtype, device=a_tensor.device)

    a_new_t = a_tensor.transpose(-1, -2)
    total = torch.zeros((), dtype=a_tensor.dtype, device=a_tensor.device)
    for basis in prior_bases:
        if isinstance(basis, torch.Tensor):
            basis_t = basis.detach().to(device=a_tensor.device, dtype=a_tensor.dtype)
        else:
            basis_t = torch.as_tensor(basis, dtype=a_tensor.dtype, device=a_tensor.device)
        if basis_t.numel() == 0:
            continue
        overlap = torch.matmul(basis_t, a_new_t)
        total = total + torch.sum(torch.square(overlap))
    return float(ortho_lambda) * total


def torch_cpo_preference_loss(
    chosen_logps: Any,
    rejected_logps: Any,
    beta: float = 0.35,
    nll_weight: float = 0.25,
    *,
    cpo_weight: float = 1.0,
    margin: float = 0.2,
    anchor_logps: Any | None = None,
    anchor_weight: float = 2.0,
) -> Any:
    """Differentiable NREM-anchored CPO preference loss in PyTorch.

    Matches :func:`somnaguard.sleep.mlx_engine.mlx_cpo_preference_loss` expressed in terms
    of sequence mean log-probabilities ``chosen_logps = -CE_chosen`` and
    ``rejected_logps = -CE_rejected`` (higher logp = better):

    .. math::
        \\mathcal{L}_{\\text{CPO}} = -w_{\\text{nll}} \\cdot \\log p_\\theta(y_w \\mid x)
            + w_{\\text{cpo}} \\cdot \\text{softplus}\\!\\left(
                \\beta (\\log p_\\theta(y_l \\mid x) - \\log p_\\theta(y_w \\mid x) + m)
            \\right)
            - w_{\\text{anchor}} \\cdot \\log p_\\theta(y_{\\text{NREM}} \\mid x_{\\text{NREM}})

    Minimizing this loss pushes ``chosen_logps`` UP (negative gradient), pushes
    ``rejected_logps`` DOWN (positive gradient), and optionally anchors NREM verified skills
    to prevent over-refusal.
    """
    torch = _import_torch()
    f_mod = importlib.import_module("torch.nn.functional")
    if beta <= 0.0:
        raise ValueError(f"beta must be > 0.0, got {beta}.")
    if nll_weight < 0.0:
        raise ValueError(f"nll_weight must be >= 0.0, got {nll_weight}.")
    if cpo_weight < 0.0:
        raise ValueError(f"cpo_weight must be >= 0.0, got {cpo_weight}.")
    if anchor_weight < 0.0:
        raise ValueError(f"anchor_weight must be >= 0.0, got {anchor_weight}.")

    c_lp = (
        chosen_logps.to(dtype=torch.float32)
        if isinstance(chosen_logps, torch.Tensor)
        else torch.as_tensor(chosen_logps, dtype=torch.float32)
    )
    r_lp = (
        rejected_logps.to(device=c_lp.device, dtype=torch.float32)
        if isinstance(rejected_logps, torch.Tensor)
        else torch.as_tensor(rejected_logps, dtype=torch.float32, device=c_lp.device)
    )

    # Note: CE = -logp, so (CE_chosen - CE_rejected + margin) == (rejected_logps - chosen_logps + margin).
    pref_logits = float(beta) * (r_lp - c_lp + float(margin))
    pref_loss = f_mod.softplus(pref_logits)
    nll_loss = -c_lp
    loss = torch.mean(float(nll_weight) * nll_loss + float(cpo_weight) * pref_loss)

    if anchor_logps is not None and anchor_weight > 0.0:
        a_lp = (
            anchor_logps.to(device=c_lp.device, dtype=torch.float32)
            if isinstance(anchor_logps, torch.Tensor)
            else torch.as_tensor(anchor_logps, dtype=torch.float32, device=c_lp.device)
        )
        loss = loss + float(anchor_weight) * torch.mean(-a_lp)

    return loss


def _orthonormal_row_basis_torch(
    prior_bases: Sequence[Any],
    *,
    device: Any,
    eps: float = 1e-8,
) -> Any | None:
    """Build an orthonormal float32 row basis ``Q`` via double-pass modified Gram-Schmidt."""
    torch = _import_torch()
    rows: list[Any] = []
    for basis in prior_bases:
        t = (
            basis.detach().to(device=device, dtype=torch.float32)
            if isinstance(basis, torch.Tensor)
            else torch.as_tensor(basis, dtype=torch.float32, device=device)
        )
        if t.ndim == 2 and t.shape[0] > 0:
            rows.append(t)
    if not rows:
        return None

    stacked = torch.cat(rows, dim=0)
    q_rows: list[Any] = []
    for idx in range(int(stacked.shape[0])):
        vec = stacked[idx].clone()
        for _ in range(2):
            for q in q_rows:
                vec = vec - torch.dot(vec, q) * q
        norm = float(torch.linalg.vector_norm(vec).item())
        if norm > eps:
            q_rows.append(vec / norm)
    if not q_rows:
        return None
    return torch.stack(q_rows, dim=0)


def project_orthogonal_torch(
    a_new: Any,
    prior_bases: Sequence[Any],
    *,
    eps: float = 1e-8,
) -> Any:
    """Project ``a_new`` onto the orthogonal complement of ``prior_bases`` via Gram-Schmidt."""
    torch = _import_torch()
    a_tensor = (
        a_new if isinstance(a_new, torch.Tensor) else torch.as_tensor(a_new, dtype=torch.float32)
    )
    if not prior_bases:
        return a_tensor.clone()

    q_mat = _orthonormal_row_basis_torch(prior_bases, device=a_tensor.device, eps=eps)
    if q_mat is None:
        return a_tensor.clone()

    orig_dtype = a_tensor.dtype
    projected = a_tensor.to(dtype=torch.float32)
    q_t = q_mat.transpose(-1, -2)
    for _ in range(2):
        coeffs = torch.matmul(projected, q_t)
        projected = projected - torch.matmul(coeffs, q_mat)
    return projected.to(dtype=orig_dtype)


def torch_subspace_overlap(
    a_new: Any,
    prior_bases: Sequence[Any],
    *,
    eps: float = 1e-8,
) -> float:
    """Compute exact normalized Frobenius subspace overlap in ``[0.0, 1.0]`` in PyTorch."""
    torch = _import_torch()
    if not prior_bases:
        return 0.0
    a_tensor = (
        a_new.detach().to(dtype=torch.float32)
        if isinstance(a_new, torch.Tensor)
        else torch.as_tensor(a_new, dtype=torch.float32)
    )
    q_mat = _orthonormal_row_basis_torch(prior_bases, device=a_tensor.device, eps=eps)
    if q_mat is None:
        return 0.0
    denom = float(torch.linalg.matrix_norm(a_tensor, ord="fro").item())
    if denom <= eps:
        return 0.0
    proj = torch.matmul(a_tensor, q_mat.transpose(-1, -2))
    numer = float(torch.linalg.matrix_norm(proj, ord="fro").item())
    return max(0.0, min(1.0, numer / denom))


def _load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.exists():
        return records
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            records.append(json.loads(stripped))
    return records


class TorchLoRAConfig(BaseModel):
    """Configuration for PyTorch / PEFT / Unsloth Track B Orthogonal-LoRA consolidation."""

    model_id: str = "Qwen/Qwen2.5-Coder-7B-Instruct"
    rank: int = Field(default=8, ge=1)
    alpha: float = Field(default=16.0, gt=0.0)
    lora_layers: int = Field(default=8, ge=1)
    target_modules: tuple[str, ...] = DEFAULT_TORCH_TARGET_MODULES
    ortho_lambda: float = Field(default=0.5, ge=0.0)
    dpo_beta: float = Field(default=0.1, gt=0.0)
    cpo_beta: float = Field(default=0.35, gt=0.0)
    cpo_weight: float = Field(default=0.25, ge=0.0)
    cpo_margin: float = Field(default=0.2, ge=0.0)
    nll_weight: float = Field(default=0.25, ge=0.0)
    rem_steps_per_cycle: int = Field(default=5, ge=0)
    rem_lr_multiplier: float = Field(default=0.2, gt=0.0)
    learning_rate: float = Field(default=1e-4, gt=0.0)
    iters_per_cycle: int = Field(default=40, ge=1)
    batch_size: int = Field(default=1, ge=1)
    max_seq_length: int = Field(default=1024, ge=64)
    grad_checkpoint: bool = True
    load_in_4bit: bool = True
    use_unsloth: bool = False
    device: Literal["auto", "cuda", "mps", "cpu"] = "auto"
    subspace_dim: int = Field(default=32, ge=4)
    seed: int = 42
    live_llm_training: bool = False
    overwrite_shared: bool = False
    adapter_dir: Path = Field(default_factory=lambda: Path(".somnaguard_torch_adapters"))


@dataclass(slots=True)
class TorchCycleTrainResult:
    """Metrics and artifact paths returned by one PyTorch/Unsloth O-LoRA cycle."""

    a_matrix: Matrix
    b_matrix: Matrix
    orthogonality_loss: float
    subspace_overlap: float
    task_loss: float
    rem_margin_loss: float
    training_steps: int
    checkpoint_path: str
    live_llm_trained: bool
    device: str
    used_unsloth: bool
    cycle_delta_path: str | None = None
    peak_memory_gb: float | None = None


class TorchOrthogonalLoRAEngine:
    """PyTorch / PEFT / Unsloth Orthogonal-LoRA consolidation engine.

    Supports two execution modes:
      1. **In-Process PyTorch Module Mode (``live_llm_training=False``):**
         Instantiates a real ``torch.nn.Module`` low-rank adapter ``(lora_a, lora_b)``,
         trains with PyTorch autograd + ``torch.optim.Adam`` minimizing NREM SFT loss +
         REM CPO preference loss + :func:`torch_orthogonality_loss`, projects ``lora_a``
         with :func:`project_orthogonal_torch`, and persists ``adapter_weights.pt`` +
         atomic ``manifest.json`` checkpoints with instant rollback.
      2. **Live PEFT / Unsloth LLM QLoRA Mode (``live_llm_training=True``):**
         Loads a Hugging Face causal LM via ``unsloth.FastLanguageModel`` (when
         ``use_unsloth=True``) or ``transformers`` + ``peft`` (optional 4-bit QLoRA on
         CUDA), trains over exported ``nrem_sft_train.jsonl`` + ``rem_dpo_pairs.jsonl``
         with differentiable O-LoRA regularization, Gram-Schmidt orthogonal projection,
         and NREM-anchored :func:`torch_cpo_preference_loss`.
    """

    def __init__(
        self,
        config: TorchLoRAConfig | None = None,
        *,
        model_bundle: tuple[Any, Any] | None = None,
    ) -> None:
        self.config = config or TorchLoRAConfig()
        self.model_bundle = model_bundle

        self._versions: dict[int, TorchCycleTrainResult] = {}
        self._dataset_exports: dict[int, DatasetExportSummary] = {}
        self._promoted_versions: list[int] = []
        self._rollback_history: list[dict[str, Any]] = []
        self._active_version: int | None = None
        self._next_version: int = 1

    @property
    def adapter_dir(self) -> Path:
        """Root directory for versioned PyTorch adapter checkpoints and ``manifest.json``."""
        return Path(self.config.adapter_dir)

    @property
    def manifest_path(self) -> Path:
        """Path to the atomic version manifest JSON."""
        return self.adapter_dir / "manifest.json"

    @property
    def active_version(self) -> int | None:
        """Currently promoted adapter version, or None."""
        return self._active_version

    def _version_dir(self, version: int) -> Path:
        return self.adapter_dir / f"v{version}"

    def _write_manifest(self) -> None:
        self.adapter_dir.mkdir(parents=True, exist_ok=True)
        versions_payload: dict[str, Any] = {}
        for ver, res in sorted(self._versions.items()):
            versions_payload[f"v{ver}"] = {
                "version": ver,
                "checkpoint_path": res.checkpoint_path,
                "device": res.device,
                "used_unsloth": res.used_unsloth,
                "live_llm_trained": res.live_llm_trained,
                "orthogonality_loss": round(res.orthogonality_loss, 8),
                "subspace_overlap": round(res.subspace_overlap, 8),
                "task_loss": round(res.task_loss, 8),
                "rem_margin_loss": round(res.rem_margin_loss, 8),
                "promoted": ver in self._promoted_versions,
            }
        payload: dict[str, Any] = {
            "engine": "unsloth" if self.config.use_unsloth else "torch",
            "model_id": self.config.model_id,
            "rank": self.config.rank,
            "alpha": self.config.alpha,
            "ortho_lambda": self.config.ortho_lambda,
            "active_version": self._active_version,
            "promoted_versions": list(self._promoted_versions),
            "rollback_history": list(self._rollback_history),
            "versions": versions_payload,
            "updated_at": datetime.now(UTC).isoformat(),
        }
        tmp_path = self.manifest_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp_path.replace(self.manifest_path)

    def promote(self, version: int) -> int:
        """Atomically promote a trained checkpoint version to active."""
        if version not in self._versions:
            raise KeyError(f"Cannot promote unknown torch adapter version {version}.")
        self._active_version = version
        if version not in self._promoted_versions:
            self._promoted_versions.append(version)
        export = self._dataset_exports.get(version)
        if export is not None:
            update_cycle_manifest_status(Path(export.cycle_manifest_path), status="promoted")
        self._write_manifest()
        return version

    def rollback(self, version: int | None = None) -> int | None:
        """Atomically rollback ``active_version`` to a prior checkpoint (or None)."""
        prev_active = self._active_version
        if version is not None and version not in self._versions:
            raise KeyError(f"Cannot rollback to unknown torch adapter version {version}.")
        self._active_version = version
        self._rollback_history.append(
            {
                "from_version": prev_active,
                "to_version": version,
                "timestamp": datetime.now(UTC).isoformat(),
            }
        )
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
        self._write_manifest()
        return version

    def consolidate_cycle(
        self,
        *,
        verified_episodes: Sequence[Episode],
        replay_episodes: Sequence[Episode] = (),
        contrast_pairs: Sequence[ContrastPair] = (),
        feature_pairs: Sequence[tuple[list[float], list[float]]] = (),
        contrast_triplets: Sequence[tuple[list[float], list[float], list[float]]] = (),
    ) -> tuple[int, TorchCycleTrainResult]:
        """Standalone helper: export NREM/REM JSONL datasets and train a versioned checkpoint."""
        version = self._next_version
        self._next_version += 1
        parent_version = self._active_version
        version_dir = self._version_dir(version)

        prior_bases: list[Matrix] = []
        prior_ckpts: list[Path] = []
        for ver in self._promoted_versions:
            prev = self._versions.get(ver)
            if prev is not None and prev.a_matrix:
                prior_bases.append(prev.a_matrix)
                prior_ckpts.append(Path(prev.checkpoint_path))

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
        self._dataset_exports[version] = export_summary

        res = self.train_cycle(
            version=version,
            version_dir=version_dir,
            nrem_train_path=Path(export_summary.nrem_train_path),
            nrem_valid_path=Path(export_summary.nrem_valid_path),
            feature_pairs=feature_pairs,
            contrast_triplets=contrast_triplets,
            prior_bases=prior_bases,
            prior_checkpoint_paths=prior_ckpts,
            parent_effective_delta=None,
            parent_adapter_dir=(
                self._version_dir(parent_version) if parent_version is not None else None
            ),
        )
        self._versions[version] = res
        update_cycle_manifest_status(
            Path(export_summary.cycle_manifest_path),
            status="candidate",
            extra={
                "orthogonality_metrics": {
                    "ortho_lambda": self.config.ortho_lambda,
                    "orthogonality_loss": round(res.orthogonality_loss, 8),
                    "subspace_overlap": round(res.subspace_overlap, 8),
                    "task_loss": round(res.task_loss, 8),
                    "rem_margin_loss": round(res.rem_margin_loss, 8),
                }
            },
        )
        self._write_manifest()
        return version, res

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
        prior_checkpoint_paths: Sequence[Path] = (),
        parent_effective_delta: Matrix | None = None,
        parent_adapter_dir: Path | None = None,
    ) -> TorchCycleTrainResult:
        """Execute one PyTorch/Unsloth O-LoRA consolidation cycle."""
        torch = _import_torch()
        version_dir.mkdir(parents=True, exist_ok=True)
        device = _resolve_torch_device(self.config.device)

        if self.config.live_llm_training:
            return self._train_live_peft_or_unsloth(
                torch=torch,
                device=device,
                version=version,
                version_dir=version_dir,
                nrem_train_path=nrem_train_path,
                nrem_valid_path=nrem_valid_path,
                prior_checkpoint_paths=prior_checkpoint_paths,
                parent_adapter_dir=parent_adapter_dir,
            )

        if self.config.use_unsloth and self.config.live_llm_training:
            # _train_live_peft_or_unsloth handles unsloth import and actionable errors.
            pass

        return self._train_module_adapter(
            torch=torch,
            device=device,
            version=version,
            version_dir=version_dir,
            feature_pairs=feature_pairs,
            contrast_triplets=contrast_triplets,
            prior_bases=prior_bases,
            parent_effective_delta=parent_effective_delta,
        )

    def _train_module_adapter(
        self,
        *,
        torch: Any,
        device: Any,
        version: int,
        version_dir: Path,
        feature_pairs: Sequence[tuple[list[float], list[float]]],
        contrast_triplets: Sequence[tuple[list[float], list[float], list[float]]],
        prior_bases: Sequence[Matrix],
        parent_effective_delta: Matrix | None,
    ) -> TorchCycleTrainResult:
        """Fast deterministic in-process ``torch.nn.Module`` O-LoRA optimization."""
        nn = importlib.import_module("torch.nn")
        module_base: Any = nn.Module
        torch.manual_seed(self.config.seed + version * 1009)

        dim = self.config.subspace_dim
        rank = self.config.rank
        scale = self.config.alpha / float(rank)

        prior_tensors = [
            torch.as_tensor(basis, dtype=torch.float32, device=device)
            for basis in prior_bases
            if basis
        ]

        class _LowRankOrthogonalAdapter(module_base):  # type: ignore[valid-type, misc]
            def __init__(self) -> None:
                super().__init__()
                init_a = torch.randn((rank, dim), dtype=torch.float32, device=device) * (
                    1.0 / math.sqrt(dim)
                )
                if prior_tensors and not self_outer.config.overwrite_shared:
                    init_a = project_orthogonal_torch(init_a, prior_tensors)
                self.lora_a = nn.Parameter(init_a)
                self.lora_b = nn.Parameter(
                    torch.zeros((dim, rank), dtype=torch.float32, device=device)
                )
                base_w = (
                    torch.as_tensor(parent_effective_delta, dtype=torch.float32, device=device)
                    if parent_effective_delta is not None
                    else torch.zeros((dim, dim), dtype=torch.float32, device=device)
                )
                self.register_buffer("w_prev", base_w)

            def effective_weight(self) -> Any:
                return self.w_prev + scale * torch.matmul(self.lora_b, self.lora_a)

            def forward(self, x: Any) -> Any:
                return torch.matmul(x, self.effective_weight().transpose(-1, -2))

        self_outer = self
        adapter = _LowRankOrthogonalAdapter().to(device)

        x_sft = (
            torch.as_tensor([x for x, _ in feature_pairs], dtype=torch.float32, device=device)
            if feature_pairs
            else None
        )
        y_sft = (
            torch.as_tensor([y for _, y in feature_pairs], dtype=torch.float32, device=device)
            if feature_pairs
            else None
        )

        has_rem = len(contrast_triplets) > 0
        if has_rem:
            x_rem = torch.as_tensor(
                [x for x, _, _ in contrast_triplets], dtype=torch.float32, device=device
            )
            y_chosen = torch.as_tensor(
                [yc for _, yc, _ in contrast_triplets], dtype=torch.float32, device=device
            )
            y_rejected = torch.as_tensor(
                [yr for _, _, yr in contrast_triplets], dtype=torch.float32, device=device
            )
        else:
            x_rem = y_chosen = y_rejected = None

        step_lr = (
            max(self.config.learning_rate, 0.05)
            if self.config.learning_rate < 1e-3
            else self.config.learning_rate
        )
        optimizer = torch.optim.Adam(adapter.parameters(), lr=step_lr)
        steps = max(1, min(self.config.iters_per_cycle, 80))

        for _ in range(steps):
            optimizer.zero_grad()
            loss = torch.zeros((), dtype=torch.float32, device=device)

            if x_sft is not None and y_sft is not None:
                preds = adapter(x_sft)
                loss = loss + torch.mean(torch.sum(torch.square(preds - y_sft), dim=-1))

            if has_rem and x_rem is not None and y_chosen is not None and y_rejected is not None:
                rem_preds = adapter(x_rem)
                # Map negative squared error to pseudo-log-probabilities for differentiable CPO.
                chosen_logps = -torch.sum(torch.square(rem_preds - y_chosen), dim=-1)
                rejected_logps = -torch.sum(torch.square(rem_preds - y_rejected), dim=-1)
                loss = loss + torch_cpo_preference_loss(
                    chosen_logps,
                    rejected_logps,
                    beta=self.config.cpo_beta,
                    nll_weight=self.config.nll_weight,
                    cpo_weight=self.config.cpo_weight,
                    margin=self.config.cpo_margin,
                )

            if (
                self.config.ortho_lambda > 0.0
                and prior_tensors
                and not self.config.overwrite_shared
            ):
                loss = loss + torch_orthogonality_loss(
                    adapter.lora_a, prior_tensors, ortho_lambda=self.config.ortho_lambda
                )

            if loss.requires_grad:
                loss.backward()
                optimizer.step()

            if (
                self.config.ortho_lambda > 0.0
                and prior_tensors
                and not self.config.overwrite_shared
            ):
                with torch.no_grad():
                    adapter.lora_a.copy_(project_orthogonal_torch(adapter.lora_a, prior_tensors))

        with torch.no_grad():
            task_loss_val = 0.0
            if x_sft is not None and y_sft is not None:
                preds = adapter(x_sft)
                task_loss_val = float(
                    torch.mean(torch.sum(torch.square(preds - y_sft), dim=-1)).item()
                )

            rem_loss_val = 0.0
            if has_rem and x_rem is not None and y_chosen is not None and y_rejected is not None:
                rem_preds = adapter(x_rem)
                chosen_logps = -torch.sum(torch.square(rem_preds - y_chosen), dim=-1)
                rejected_logps = -torch.sum(torch.square(rem_preds - y_rejected), dim=-1)
                rem_loss_val = float(
                    torch_cpo_preference_loss(
                        chosen_logps,
                        rejected_logps,
                        beta=self.config.cpo_beta,
                        nll_weight=self.config.nll_weight,
                        cpo_weight=self.config.cpo_weight,
                        margin=self.config.cpo_margin,
                    ).item()
                )

            orth_loss_val = float(
                torch_orthogonality_loss(
                    adapter.lora_a, prior_tensors, ortho_lambda=self.config.ortho_lambda
                ).item()
            )
            a_list: Matrix = [
                [float(v) for v in row] for row in adapter.lora_a.detach().cpu().tolist()
            ]
            b_list: Matrix = [
                [float(v) for v in row] for row in adapter.lora_b.detach().cpu().tolist()
            ]
            overlap = (
                torch_subspace_overlap(adapter.lora_a, prior_tensors)
                if prior_tensors
                else subspace_overlap_score(a_list, prior_bases)
            )

            ckpt_path = version_dir / "adapter_weights.pt"
            torch.save(
                {
                    "version": version,
                    "lora_a": adapter.lora_a.detach().cpu(),
                    "lora_b": adapter.lora_b.detach().cpu(),
                    "w_prev": adapter.w_prev.detach().cpu(),
                    "rank": rank,
                    "alpha": self.config.alpha,
                },
                str(ckpt_path),
            )
            (version_dir / "adapter_config.json").write_text(
                json.dumps(
                    {
                        "engine": "unsloth" if self.config.use_unsloth else "torch",
                        "model_id": self.config.model_id,
                        "rank": rank,
                        "alpha": self.config.alpha,
                        "ortho_lambda": self.config.ortho_lambda,
                        "cpo_beta": self.config.cpo_beta,
                        "cpo_weight": self.config.cpo_weight,
                        "device": str(device),
                        "used_unsloth": False,
                        "live_llm_trained": False,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )

        return TorchCycleTrainResult(
            a_matrix=a_list,
            b_matrix=b_list,
            orthogonality_loss=orth_loss_val,
            subspace_overlap=overlap,
            task_loss=task_loss_val,
            rem_margin_loss=rem_loss_val,
            training_steps=steps,
            checkpoint_path=str(ckpt_path),
            live_llm_trained=False,
            device=str(device),
            used_unsloth=False,
            peak_memory_gb=torch_get_peak_memory_gb(),
        )

    def _sequence_mean_logp(
        self,
        *,
        torch: Any,
        model: Any,
        input_ids: Any,
        prompt_len: int,
    ) -> Any:
        """Compute differentiable mean per-token log-probability over completion tokens."""
        f_mod = importlib.import_module("torch.nn.functional")
        outputs = model(input_ids=input_ids)
        logits = outputs.logits[:, :-1, :]
        labels = input_ids[:, 1:]
        log_probs = f_mod.log_softmax(logits.float(), dim=-1)
        token_logps = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        mask = torch.zeros_like(token_logps, dtype=torch.float32)
        start = max(0, min(prompt_len - 1, int(token_logps.shape[1]) - 1))
        mask[:, start:] = 1.0
        denom = torch.clamp(mask.sum(), min=1.0)
        return (token_logps * mask).sum() / denom

    def _tokenize_chat(
        self,
        *,
        torch: Any,
        tokenizer: Any,
        device: Any,
        prompt: str,
        completion: str,
        system_prompt: str = DEFAULT_NREM_SYSTEM_PROMPT,
    ) -> tuple[Any, int]:
        """Render a chat prompt + completion into ``(input_ids, prompt_len)``."""
        prompt_msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        full_msgs = [
            *prompt_msgs,
            {"role": "assistant", "content": completion},
        ]
        if hasattr(tokenizer, "apply_chat_template"):
            prompt_str = tokenizer.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True
            )
            full_str = tokenizer.apply_chat_template(
                full_msgs, tokenize=False, add_generation_prompt=False
            )
        else:
            prompt_str = f"{system_prompt}\nUser: {prompt}\nAssistant: "
            full_str = f"{prompt_str}{completion}"

        prompt_ids = tokenizer(
            prompt_str,
            truncation=True,
            max_length=self.config.max_seq_length,
            add_special_tokens=False,
        )["input_ids"]
        full_ids = tokenizer(
            full_str,
            truncation=True,
            max_length=self.config.max_seq_length,
            add_special_tokens=False,
        )["input_ids"]
        if len(full_ids) <= len(prompt_ids):
            eos_id = getattr(tokenizer, "eos_token_id", 0) or 0
            full_ids = [*full_ids, eos_id]
        input_ids = torch.tensor([full_ids], dtype=torch.long, device=device)
        return input_ids, len(prompt_ids)

    def _train_live_peft_or_unsloth(
        self,
        *,
        torch: Any,
        device: Any,
        version: int,
        version_dir: Path,
        nrem_train_path: Path,
        nrem_valid_path: Path,
        prior_checkpoint_paths: Sequence[Path],
        parent_adapter_dir: Path | None,
    ) -> TorchCycleTrainResult:
        """Run live Hugging Face PEFT or Unsloth 4-bit QLoRA + O-LoRA + REM CPO training."""
        torch.manual_seed(self.config.seed + version * 1009)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        train_records = _load_jsonl_records(nrem_train_path)
        valid_records = _load_jsonl_records(nrem_valid_path)
        seen_keys: set[str] = set()
        all_nrem_records: list[dict[str, Any]] = []
        for rec in [*train_records, *valid_records]:
            ep_id = str(rec.get("metadata", {}).get("episode_id", ""))
            dedup_key = ep_id or json.dumps(rec.get("messages", []), sort_keys=True)
            if dedup_key not in seen_keys:
                seen_keys.add(dedup_key)
                all_nrem_records.append(rec)
        if not all_nrem_records:
            raise ValueError(f"NREM training dataset is empty: {nrem_train_path}")

        rem_dpo_path = version_dir / "rem_dpo_pairs.jsonl"
        rem_pairs = _load_jsonl_records(rem_dpo_path) if not self.config.overwrite_shared else []

        used_unsloth = False
        loaded_locally = self.model_bundle is None
        if self.model_bundle is not None:
            model, tokenizer = self.model_bundle
            used_unsloth = self.config.use_unsloth
        elif self.config.use_unsloth:
            unsloth = _import_unsloth()
            fast_lm = unsloth.FastLanguageModel
            model, tokenizer = fast_lm.from_pretrained(
                model_name=self.config.model_id,
                max_seq_length=self.config.max_seq_length,
                dtype=None,
                load_in_4bit=self.config.load_in_4bit,
            )
            model = fast_lm.get_peft_model(
                model,
                r=self.config.rank,
                target_modules=list(self.config.target_modules),
                lora_alpha=int(self.config.alpha),
                lora_dropout=0,
                bias="none",
                use_gradient_checkpointing="unsloth" if self.config.grad_checkpoint else False,
                random_state=self.config.seed + version,
            )
            used_unsloth = True
        else:
            transformers = _import_transformers()
            peft = _import_peft()
            tokenizer = transformers.AutoTokenizer.from_pretrained(self.config.model_id)
            if tokenizer.pad_token is None and tokenizer.eos_token is not None:
                tokenizer.pad_token = tokenizer.eos_token
            load_kwargs: dict[str, Any] = {}
            if self.config.load_in_4bit and torch.cuda.is_available():
                load_kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
                load_kwargs["device_map"] = "auto"
            base_model = transformers.AutoModelForCausalLM.from_pretrained(
                self.config.model_id, **load_kwargs
            )
            if "device_map" not in load_kwargs:
                base_model = base_model.to(device)
            if self.config.grad_checkpoint and hasattr(base_model, "gradient_checkpointing_enable"):
                base_model.gradient_checkpointing_enable()
            lora_cfg = peft.LoraConfig(
                r=self.config.rank,
                lora_alpha=self.config.alpha,
                target_modules=list(self.config.target_modules),
                lora_dropout=0.0,
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = peft.get_peft_model(base_model, lora_cfg)
            if parent_adapter_dir is not None and self.config.overwrite_shared:
                parent_delta = parent_adapter_dir / "cycle_delta.pt"
                if parent_delta.exists():
                    prev_sd = torch.load(str(parent_delta), map_location="cpu", weights_only=True)
                    model.load_state_dict(prev_sd, strict=False)

        # Load prior cycle lora_A matrices keyed by parameter name for exact O-LoRA orthogonality.
        prior_a_by_param: dict[str, list[Any]] = {}
        for prior_ckpt in prior_checkpoint_paths:
            delta_file = prior_ckpt.parent / "cycle_delta.pt"
            source_file = delta_file if delta_file.exists() else prior_ckpt
            if not source_file.exists() or source_file.suffix != ".pt":
                continue
            loaded = torch.load(str(source_file), map_location="cpu", weights_only=True)
            if isinstance(loaded, dict):
                for key, tensor in loaded.items():
                    if isinstance(tensor, torch.Tensor) and "lora_A" in key:
                        prior_a_by_param.setdefault(key, []).append(
                            tensor.detach().to(device=device, dtype=torch.float32)
                        )

        use_olora = (not self.config.overwrite_shared) and self.config.ortho_lambda > 0.0
        lora_a_params: dict[str, Any] = {
            name: param
            for name, param in model.named_parameters()
            if param.requires_grad and "lora_A" in name
        }

        if use_olora and prior_a_by_param:
            with torch.no_grad():
                for name, param in lora_a_params.items():
                    priors = prior_a_by_param.get(name, [])
                    if priors:
                        param.copy_(project_orthogonal_torch(param, priors))

        tokenized_nrem: list[tuple[Any, int]] = []
        for rec in all_nrem_records:
            msgs = rec.get("messages", [])
            sys_txt = DEFAULT_NREM_SYSTEM_PROMPT
            usr_txt = ""
            ast_txt = ""
            for m in msgs:
                role = m.get("role")
                if role == "system":
                    sys_txt = str(m.get("content", sys_txt))
                elif role == "user":
                    usr_txt = str(m.get("content", ""))
                elif role == "assistant":
                    ast_txt = str(m.get("content", ""))
            if usr_txt and ast_txt:
                tokenized_nrem.append(
                    self._tokenize_chat(
                        torch=torch,
                        tokenizer=tokenizer,
                        device=device,
                        prompt=usr_txt,
                        completion=ast_txt,
                        system_prompt=sys_txt,
                    )
                )

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=self.config.learning_rate)
        model.train()

        nrem_losses: list[float] = []
        for step_idx in range(self.config.iters_per_cycle):
            input_ids, prompt_len = tokenized_nrem[step_idx % len(tokenized_nrem)]
            optimizer.zero_grad()
            mean_logp = self._sequence_mean_logp(
                torch=torch, model=model, input_ids=input_ids, prompt_len=prompt_len
            )
            loss = -mean_logp
            if use_olora and prior_a_by_param:
                for name, param in lora_a_params.items():
                    priors = prior_a_by_param.get(name, [])
                    if priors:
                        loss = loss + torch_orthogonality_loss(
                            param, priors, ortho_lambda=self.config.ortho_lambda
                        )
            loss.backward()
            optimizer.step()
            if use_olora and prior_a_by_param:
                with torch.no_grad():
                    for name, param in lora_a_params.items():
                        priors = prior_a_by_param.get(name, [])
                        if priors:
                            param.copy_(project_orthogonal_torch(param, priors))
            nrem_losses.append(float(loss.item()))

        # NREM-anchored REM CPO preference steps on exported rem_dpo_pairs.jsonl.
        rem_loss_val = 0.0
        if use_olora and rem_pairs and self.config.rem_steps_per_cycle > 0:
            rem_opt = torch.optim.AdamW(
                trainable_params, lr=self.config.learning_rate * self.config.rem_lr_multiplier
            )
            rem_losses: list[float] = []
            for step_idx in range(self.config.rem_steps_per_cycle):
                pair = rem_pairs[step_idx % len(rem_pairs)]
                p_txt = str(pair.get("prompt", "")).strip()
                c_txt = str(pair.get("chosen", "")).strip()
                r_txt = str(pair.get("rejected", "")).strip()
                if not (p_txt and c_txt and r_txt):
                    continue
                c_ids, c_plen = self._tokenize_chat(
                    torch=torch, tokenizer=tokenizer, device=device, prompt=p_txt, completion=c_txt
                )
                r_ids, r_plen = self._tokenize_chat(
                    torch=torch, tokenizer=tokenizer, device=device, prompt=p_txt, completion=r_txt
                )
                a_ids, a_plen = tokenized_nrem[step_idx % len(tokenized_nrem)]
                rem_opt.zero_grad()
                c_lp = self._sequence_mean_logp(
                    torch=torch, model=model, input_ids=c_ids, prompt_len=c_plen
                )
                r_lp = self._sequence_mean_logp(
                    torch=torch, model=model, input_ids=r_ids, prompt_len=r_plen
                )
                a_lp = self._sequence_mean_logp(
                    torch=torch, model=model, input_ids=a_ids, prompt_len=a_plen
                )
                rem_loss = torch_cpo_preference_loss(
                    c_lp,
                    r_lp,
                    beta=self.config.cpo_beta,
                    nll_weight=self.config.nll_weight,
                    cpo_weight=self.config.cpo_weight,
                    margin=self.config.cpo_margin,
                    anchor_logps=a_lp,
                    anchor_weight=2.0,
                )
                if prior_a_by_param:
                    for name, param in lora_a_params.items():
                        priors = prior_a_by_param.get(name, [])
                        if priors:
                            rem_loss = rem_loss + torch_orthogonality_loss(
                                param, priors, ortho_lambda=self.config.ortho_lambda
                            )
                rem_loss.backward()
                rem_opt.step()
                if prior_a_by_param:
                    with torch.no_grad():
                        for name, param in lora_a_params.items():
                            priors = prior_a_by_param.get(name, [])
                            if priors:
                                param.copy_(project_orthogonal_torch(param, priors))
                rem_losses.append(float(rem_loss.item()))
            if rem_losses:
                rem_loss_val = sum(rem_losses) / len(rem_losses)

        # Save PEFT adapter + exact cycle_delta.pt for future orthogonal projection.
        delta_state: dict[str, Any] = {
            name: param.detach().cpu()
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        delta_path = version_dir / "cycle_delta.pt"
        torch.save(delta_state, str(delta_path))
        if hasattr(model, "save_pretrained"):
            model.save_pretrained(str(version_dir))

        total_orth = 0.0
        overlaps: list[float] = []
        rep_a: Matrix = []
        rep_b: Matrix = []
        for name, tensor in delta_state.items():
            if "lora_A" in name:
                priors = prior_a_by_param.get(name, [])
                if priors:
                    total_orth += float(
                        torch_orthogonality_loss(
                            tensor.to(device=device, dtype=torch.float32),
                            priors,
                            ortho_lambda=max(self.config.ortho_lambda, 0.5) if use_olora else 0.5,
                        ).item()
                    )
                    overlaps.append(
                        torch_subspace_overlap(
                            tensor.to(device=device, dtype=torch.float32), priors
                        )
                    )
                if not rep_a and tensor.ndim == 2:
                    r_lim = min(int(tensor.shape[0]), self.config.rank)
                    c_lim = min(int(tensor.shape[1]), self.config.subspace_dim)
                    rep_a = [
                        [float(v) for v in row] for row in tensor[:r_lim, :c_lim].float().tolist()
                    ]
            elif "lora_B" in name and not rep_b and tensor.ndim == 2:
                r_lim = min(int(tensor.shape[0]), self.config.subspace_dim)
                c_lim = min(int(tensor.shape[1]), self.config.rank)
                rep_b = [[float(v) for v in row] for row in tensor[:r_lim, :c_lim].float().tolist()]

        peak_gb = torch_get_peak_memory_gb()
        if loaded_locally:
            del model
            del tokenizer
            torch_reclaim_memory()

        return TorchCycleTrainResult(
            a_matrix=rep_a,
            b_matrix=rep_b,
            orthogonality_loss=total_orth,
            subspace_overlap=(sum(overlaps) / len(overlaps) if overlaps else 0.0),
            task_loss=(nrem_losses[-1] if nrem_losses else 0.0),
            rem_margin_loss=rem_loss_val,
            training_steps=self.config.iters_per_cycle,
            checkpoint_path=str(delta_path),
            live_llm_trained=True,
            device=str(device),
            used_unsloth=used_unsloth,
            cycle_delta_path=str(delta_path),
            peak_memory_gb=peak_gb,
        )


__all__ = [
    "DEFAULT_TORCH_TARGET_MODULES",
    "TorchCycleTrainResult",
    "TorchLoRAConfig",
    "TorchOrthogonalLoRAEngine",
    "is_cuda_available",
    "is_peft_available",
    "is_torch_available",
    "is_transformers_available",
    "is_unsloth_available",
    "project_orthogonal_torch",
    "torch_cpo_preference_loss",
    "torch_get_peak_memory_gb",
    "torch_orthogonality_loss",
    "torch_reclaim_memory",
    "torch_subspace_overlap",
]
