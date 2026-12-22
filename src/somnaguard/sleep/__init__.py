"""Sleep-phase consolidation: REM contrastive dreaming and NREM backends (Track A & Track B)."""

from somnaguard.sleep.backends import ConsolidationBackend, SkillRuleBackend
from somnaguard.sleep.datasets import DatasetExportSummary, export_sleep_datasets
from somnaguard.sleep.olora_math import (
    orthogonality_grad,
    orthogonality_loss,
    project_orthogonal,
    subspace_overlap_score,
)
from somnaguard.sleep.orthogonal_lora import (
    OrthogonalLoRABackend,
    OrthogonalLoRAConfig,
    SubspaceAdapterState,
    SubspaceLoRAEngine,
)
from somnaguard.sleep.rem import REMDreamer
from somnaguard.sleep.torch_engine import (
    TorchCycleTrainResult,
    TorchLoRAConfig,
    TorchOrthogonalLoRAEngine,
    project_orthogonal_torch,
    torch_cpo_preference_loss,
    torch_orthogonality_loss,
    torch_subspace_overlap,
)

__all__ = [
    "ConsolidationBackend",
    "DatasetExportSummary",
    "OrthogonalLoRABackend",
    "OrthogonalLoRAConfig",
    "REMDreamer",
    "SkillRuleBackend",
    "SubspaceAdapterState",
    "SubspaceLoRAEngine",
    "TorchCycleTrainResult",
    "TorchLoRAConfig",
    "TorchOrthogonalLoRAEngine",
    "export_sleep_datasets",
    "orthogonality_grad",
    "orthogonality_loss",
    "project_orthogonal",
    "project_orthogonal_torch",
    "subspace_overlap_score",
    "torch_cpo_preference_loss",
    "torch_orthogonality_loss",
    "torch_subspace_overlap",
]
