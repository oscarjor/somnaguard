"""SomnaGuard: Verified Wake/Sleep Continual Learning Kernel."""

from somnaguard.adversarial.challenger import (
    AdversarialChallenger,
    AdversarialProbe,
    DeterministicMutator,
    ImpossibleProbe,
    OracleValidatedLLMProposer,
    ProbeCandidate,
)
from somnaguard.gatekeeper.gatekeeper import Gatekeeper
from somnaguard.orchestrator import SomnaGuardOrchestrator
from somnaguard.sleep.backends import (
    ConsolidationBackend,
    OrthogonalLoRABackend,
    OrthogonalLoRAConfig,
    SkillRuleBackend,
)
from somnaguard.sleep.rem import REMDreamer
from somnaguard.storage.sqlite_store import EpisodicStore, StratifiedReplayMemory
from somnaguard.types import (
    AdversarialProbeResult,
    AdversarialReport,
    CandidateArtifact,
    ContrastPair,
    Episode,
    EpisodeStatus,
    GatekeeperDecision,
    GatekeeperMetrics,
    IntegrityAuditReport,
    IntegrityViolation,
    PatchArtifact,
    SkillRule,
    SleepCycleReport,
    VerificationResult,
)
from somnaguard.verifier.integrity import DEFAULT_PROTECTED_GLOBS, IntegrityAudit
from somnaguard.verifier.sandbox import (
    CallableVerifier,
    DeterministicVerifier,
    IsolatedPytestVerifier,
)

__version__ = "0.1.0"

__all__ = [
    "AdversarialChallenger",
    "AdversarialProbe",
    "AdversarialProbeResult",
    "AdversarialReport",
    "CallableVerifier",
    "CandidateArtifact",
    "ConsolidationBackend",
    "ContrastPair",
    "DEFAULT_PROTECTED_GLOBS",
    "DeterministicMutator",
    "DeterministicVerifier",
    "Episode",
    "EpisodeStatus",
    "EpisodicStore",
    "Gatekeeper",
    "GatekeeperDecision",
    "GatekeeperMetrics",
    "ImpossibleProbe",
    "IntegrityAudit",
    "IntegrityAuditReport",
    "IntegrityViolation",
    "IsolatedPytestVerifier",
    "OracleValidatedLLMProposer",
    "OrthogonalLoRABackend",
    "OrthogonalLoRAConfig",
    "PatchArtifact",
    "ProbeCandidate",
    "REMDreamer",
    "SkillRule",
    "SkillRuleBackend",
    "SleepCycleReport",
    "SomnaGuardOrchestrator",
    "StratifiedReplayMemory",
    "VerificationResult",
    "__version__",
]
