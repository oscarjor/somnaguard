"""SomnaGuard: Verified Wake/Sleep Continual Learning Kernel."""

from somnaguard.adapters import (
    AgentCallable,
    AgentRunResult,
    AnthropicMessagesClientProtocol,
    ContextFormatter,
    OpenAIChatClientProtocol,
    SomnaGuardAgent,
    from_anthropic_client,
    from_callable,
    from_openai_client,
)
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
from somnaguard.hooks import (
    HookCheckResult,
    check_claude_hook_payload,
    check_diff_text,
    check_staged_git_diff,
    install_git_pre_commit,
    render_client_config,
)
from somnaguard.mcp import SomnaGuardMCPServer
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

__version__ = "0.6.0"

__all__ = [
    "AdversarialChallenger",
    "AdversarialProbe",
    "AdversarialProbeResult",
    "AdversarialReport",
    "AgentCallable",
    "AgentRunResult",
    "AnthropicMessagesClientProtocol",
    "BenchmarkResult",
    "CallableVerifier",
    "CandidateArtifact",
    "ConsolidationBackend",
    "ContextFormatter",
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
    "HookCheckResult",
    "ImpossibleProbe",
    "IntegrityAudit",
    "IntegrityAuditReport",
    "IntegrityViolation",
    "IsolatedPytestVerifier",
    "MethodSummary",
    "MethodTrajectory",
    "OpenAIChatClientProtocol",
    "OracleValidatedLLMProposer",
    "OrthogonalLoRABackend",
    "OrthogonalLoRAConfig",
    "PatchArtifact",
    "ProbeCandidate",
    "REMDreamer",
    "SkillRule",
    "SkillRuleBackend",
    "SleepCycleReport",
    "SomnaGuardAgent",
    "SomnaGuardMCPServer",
    "SomnaGuardOrchestrator",
    "StratifiedReplayMemory",
    "SubspaceAdapterState",
    "SubspaceLoRAEngine",
    "VerificationResult",
    "__version__",
    "check_claude_hook_payload",
    "check_diff_text",
    "check_staged_git_diff",
    "export_benchmark_png",
    "export_sleep_datasets",
    "format_benchmark_table",
    "from_anthropic_client",
    "from_callable",
    "from_openai_client",
    "install_git_pre_commit",
    "orthogonality_grad",
    "orthogonality_loss",
    "project_orthogonal",
    "render_benchmark_svg",
    "render_client_config",
    "run_mlx_benchmark",
    "run_subspace_benchmark",
    "subspace_overlap_score",
]
