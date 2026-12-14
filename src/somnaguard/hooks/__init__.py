"""Plug-and-play coding-agent and Git hooks powered by SomnaGuard IntegrityAudit."""

from somnaguard.hooks.installer import (
    SUPPORTED_TARGETS,
    install_git_pre_commit,
    render_client_config,
    write_client_config,
)
from somnaguard.hooks.runner import (
    HookCheckResult,
    check_claude_hook_payload,
    check_diff_text,
    check_staged_git_diff,
    format_hook_report,
)

__all__ = [
    "SUPPORTED_TARGETS",
    "HookCheckResult",
    "check_claude_hook_payload",
    "check_diff_text",
    "check_staged_git_diff",
    "format_hook_report",
    "install_git_pre_commit",
    "render_client_config",
    "write_client_config",
]
