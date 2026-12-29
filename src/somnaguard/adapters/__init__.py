"""Universal Track A agent wrapper and zero-dependency LLM client adapters."""

from somnaguard.adapters.universal import (
    AgentCallable,
    AgentRunResult,
    AnthropicMessagesClientProtocol,
    AnthropicMessagesResourceProtocol,
    ContextFormatter,
    OpenAIChatClientProtocol,
    OpenAIChatCompletionsProtocol,
    OpenAIChatNamespaceProtocol,
    SomnaGuardAgent,
    from_anthropic_client,
    from_callable,
    from_openai_client,
)

__all__ = [
    "AgentCallable",
    "AgentRunResult",
    "AnthropicMessagesClientProtocol",
    "AnthropicMessagesResourceProtocol",
    "ContextFormatter",
    "OpenAIChatClientProtocol",
    "OpenAIChatCompletionsProtocol",
    "OpenAIChatNamespaceProtocol",
    "SomnaGuardAgent",
    "from_anthropic_client",
    "from_callable",
    "from_openai_client",
]
