"""Sleep-phase consolidation: REM contrastive dreaming and NREM backends."""

from somnaguard.sleep.backends import (
    ConsolidationBackend,
    OrthogonalLoRABackend,
    OrthogonalLoRAConfig,
    SkillRuleBackend,
)
from somnaguard.sleep.rem import REMDreamer

__all__ = [
    "ConsolidationBackend",
    "OrthogonalLoRABackend",
    "OrthogonalLoRAConfig",
    "REMDreamer",
    "SkillRuleBackend",
]
