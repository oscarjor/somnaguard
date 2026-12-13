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

__all__ = [
    "ConsolidationBackend",
    "DatasetExportSummary",
    "OrthogonalLoRABackend",
    "OrthogonalLoRAConfig",
    "REMDreamer",
    "SkillRuleBackend",
    "SubspaceAdapterState",
    "SubspaceLoRAEngine",
    "export_sleep_datasets",
    "orthogonality_grad",
    "orthogonality_loss",
    "project_orthogonal",
    "subspace_overlap_score",
]
