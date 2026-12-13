"""SomnaGuard: Verified Wake/Sleep Continual Learning Kernel."""

from somnaguard.adversarial.challenger import (
    AdversarialChallenger,
    AdversarialProbe,
    DeterministicMutator,
    ImpossibleProbe,
    OracleValidatedLLMProposer,
    ProbeCandidate,
)
from somnaguard.benchmarks.plotting import export_benchmark_png, render_benchmark_svg
from somnaguard.benchmarks.suite import (
    BenchmarkResult,
    CycleMetrics,
    MethodSummary,
    MethodTrajectory,
    format_benchmark_table,
    run_mlx_benchmark,
    run_subspace_benchmark,
)
from somnaguard.gatekeeper.gatekeeper import Gatekeeper
from somnaguard.orchestrator import SomnaGuardOrchestrator
from somnaguard.sleep.backends import (
    ConsolidationBackend,
    OrthogonalLoRABackend,
    OrthogonalLoRAConfig,
    SkillRuleBackend,
)
from somnaguard.sleep.datasets import DatasetExportSummary, export_sleep_datasets
from somnaguard.sleep.olora_math import (
    orthogonality_grad,
    orthogonality_loss,
    project_orthogonal,
    subspace_overlap_score,
)
from somnaguard.sleep.orthogonal_lora import SubspaceAdapterState, SubspaceLoRAEngine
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

__version__ = "0.2.0"

__all__ = [
    "AdversarialChallenger",
    "AdversarialProbe",
    "AdversarialProbeResult",
    "AdversarialReport",
    "BenchmarkResult",
    "CallableVerifier",
    "CandidateArtifact",
    "ConsolidationBackend",
    "ContrastPair",
    "CycleMetrics",
    "DEFAULT_PROTECTED_GLOBS",
    "DatasetExportSummary",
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
    "MethodSummary",
    "MethodTrajectory",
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
    "SubspaceAdapterState",
    "SubspaceLoRAEngine",
    "VerificationResult",
    "__version__",
    "export_benchmark_png",
    "export_sleep_datasets",
    "format_benchmark_table",
    "orthogonality_grad",
    "orthogonality_loss",
    "project_orthogonal",
    "render_benchmark_svg",
    "run_mlx_benchmark",
    "run_subspace_benchmark",
    "subspace_overlap_score",
]
