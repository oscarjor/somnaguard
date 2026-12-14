"""Zero-dependency Model Context Protocol (MCP) stdio server for SomnaGuard."""

from somnaguard.mcp.server import (
    DEFAULT_DB_PATH,
    SUPPORTED_PROTOCOL_VERSIONS,
    SomnaGuardMCPServer,
    resolve_db_path,
)

__all__ = [
    "DEFAULT_DB_PATH",
    "SUPPORTED_PROTOCOL_VERSIONS",
    "SomnaGuardMCPServer",
    "resolve_db_path",
]
