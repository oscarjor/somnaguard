"""5-Line Universal Agent Wrapper and zero-dependency client adapter factories for Track A."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel

from somnaguard.adversarial.challenger import AdversarialChallenger
from somnaguard.gatekeeper.gatekeeper import CanaryEvalFn, EvalFn, Gatekeeper
from somnaguard.orchestrator import SomnaGuardOrchestrator
from somnaguard.sleep.backends import ConsolidationBackend, SkillRuleBackend
from somnaguard.sleep.rem import REMDreamer
from somnaguard.storage.sqlite_store import EpisodicStore, StratifiedReplayMemory
from somnaguard.types import (
    Episode,
    EpisodeStatus,
    PatchArtifact,
    SleepCycleReport,
)
from somnaguard.verifier.integrity import IntegrityAudit
from somnaguard.verifier.sandbox import (
    CallableVerifier,
    CheckCallable,
    DeterministicVerifier,
)

AgentCallable = Callable[[str], str | tuple[str, PatchArtifact | None]]
ContextFormatter = Callable[[str, str], str]


@runtime_checkable
class OpenAIChatCompletionsProtocol(Protocol):
    """Minimal structural protocol matching ``client.chat.completions``."""

    def create(self, **kwargs: Any) -> Any:
        """Create a chat completion."""
        ...


@runtime_checkable
class OpenAIChatNamespaceProtocol(Protocol):
    """Minimal structural protocol matching ``client.chat``."""

    @property
    def completions(self) -> OpenAIChatCompletionsProtocol:
        """Chat completions resource."""
        ...


@runtime_checkable
class OpenAIChatClientProtocol(Protocol):
    """Duck-typed OpenAI / OpenAI-compatible client (zero dependency on ``openai``)."""

    @property
    def chat(self) -> OpenAIChatNamespaceProtocol:
        """Chat namespace exposing ``completions.create``."""
        ...


@runtime_checkable
class AnthropicMessagesResourceProtocol(Protocol):
    """Minimal structural protocol matching ``client.messages``."""

    def create(self, **kwargs: Any) -> Any:
        """Create a message completion."""
        ...


@runtime_checkable
class AnthropicMessagesClientProtocol(Protocol):
    """Duck-typed Anthropic Messages client (zero dependency on ``anthropic``)."""

    @property
    def messages(self) -> AnthropicMessagesResourceProtocol:
        """Messages resource exposing ``create``."""
        ...


class AgentRunResult(BaseModel):
    """Structured result returned by ``SomnaGuardAgent.run()``."""

    task_id: str
    task_family: str
    output: str
    episode: Episode
    verified: bool
    quarantined: bool
    injected_context: str = ""
    sleep_report: SleepCycleReport | None = None
    sleep_recommended: bool = False
    active_version: int | None = None


def _default_context_formatter(context: str, prompt: str) -> str:
    if not context.strip():
        return prompt
    return f"{context}\n\n# Task\n{prompt}"


def _resolve_verifier(verifier: DeterministicVerifier | CheckCallable) -> DeterministicVerifier:
    if isinstance(verifier, DeterministicVerifier):
        return verifier
    if callable(verifier):
        return CallableVerifier(verifier)
    raise TypeError(
        "verifier must implement DeterministicVerifier (with .verify) or be a callable "
        "(task_id, agent_output, artifact) -> bool | tuple[bool, str] | VerificationResult."
    )


def _extract_openai_text(response: Any) -> str:
    choices = getattr(response, "choices", None)
    if not choices:
        return ""
    first = choices[0]
    message = getattr(first, "message", None)
    if message is None and isinstance(first, dict):
        message = first.get("message")
    if message is None:
        return ""
    content = getattr(message, "content", None)
    if content is None and isinstance(message, dict):
        content = message.get("content")
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            elif hasattr(item, "text"):
                parts.append(str(item.text))
        return "\n".join(p for p in parts if p)
    return str(content)


def _extract_anthropic_text(response: Any) -> str:
    content = getattr(response, "content", None)
    if content is None and isinstance(response, dict):
        content = response.get("content")
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if block.get("type", "text") == "text" and "text" in block:
                    parts.append(str(block["text"]))
            else:
                block_type = getattr(block, "type", "text")
                if block_type == "text" and hasattr(block, "text"):
                    parts.append(str(block.text))
        return "\n".join(p for p in parts if p)
    return str(content)


class SomnaGuardAgent:
    """5-line universal Track A wrapper for any Python LLM / agent loop.

    Wraps any callable ``fn(prompt_with_verified_skills) -> str | tuple[str, PatchArtifact | None]``
    behind SomnaGuard's complete wake/sleep kernel:

    1. Injects active constant-context verified ``SkillRule`` playbooks & REM anti-pattern
       guardrails for ``task_family`` into the prompt automatically.
    2. Runs the 3-stage wake immune system (``IntegrityAudit`` -> ``DeterministicVerifier``
       -> ``AdversarialChallenger``) and persists every episode to SQLite (``db_path``).
    3. Optionally triggers automatic offline NREM+REM ``sleep_cycle()`` every ``sleep_every``
       verified episodes when an ``eval_fn`` is configured, or on explicit ``agent.sleep(...)``.
    """

    def __init__(
        self,
        fn: AgentCallable,
        verifier: DeterministicVerifier | CheckCallable,
        *,
        db_path: str | Path = ":memory:",
        sleep_every: int | None = None,
        eval_fn: EvalFn | None = None,
        new_tasks: Sequence[Any] | None = None,
        golden_tasks: Sequence[Any] | None = None,
        canary_probes: Sequence[Any] | None = None,
        canary_eval_fn: CanaryEvalFn | None = None,
        baseline_new_score: float = 0.0,
        current_golden_score: float | None = None,
        integrity_audit: IntegrityAudit | None = None,
        challenger: AdversarialChallenger | None = None,
        rem_dreamer: REMDreamer | None = None,
        backend: ConsolidationBackend | None = None,
        gatekeeper: Gatekeeper | None = None,
        replay_memory: StratifiedReplayMemory | None = None,
        replay_sample_size: int = 16,
        context_formatter: ContextFormatter | None = None,
        auto_hydrate: bool = True,
    ) -> None:
        if not callable(fn):
            raise TypeError("fn must be callable: fn(prompt) -> str | tuple[str, PatchArtifact]")
        if sleep_every is not None and sleep_every < 1:
            raise ValueError("sleep_every must be >= 1 or None.")

        self.fn = fn
        self.db_path = str(db_path)
        self.sleep_every = sleep_every
        self.eval_fn = eval_fn
        self.new_tasks = list(new_tasks) if new_tasks is not None else None
        self.golden_tasks = list(golden_tasks) if golden_tasks is not None else None
        self.canary_probes = list(canary_probes) if canary_probes is not None else None
        self.canary_eval_fn = canary_eval_fn
        self.baseline_new_score = baseline_new_score
        self._configured_golden_score = current_golden_score
        self._last_golden_score: float | None = current_golden_score
        self._context_formatter = context_formatter or _default_context_formatter

        resolved_verifier = _resolve_verifier(verifier)
        self.store = EpisodicStore(self.db_path)
        self.orchestrator = SomnaGuardOrchestrator(
            verifier=resolved_verifier,
            integrity_audit=integrity_audit,
            challenger=challenger,
            rem_dreamer=rem_dreamer,
            backend=backend or SkillRuleBackend(),
            gatekeeper=gatekeeper,
            store=self.store,
            replay_memory=replay_memory,
            replay_sample_size=replay_sample_size,
            auto_hydrate=auto_hydrate,
        )
        self._verified_since_last_sleep = 0

    @property
    def backend(self) -> ConsolidationBackend:
        """Return the underlying consolidation backend."""
        return self.orchestrator.backend

    @property
    def gatekeeper(self) -> Gatekeeper:
        """Return the underlying 3-gate anti-Goodhart Gatekeeper."""
        return self.orchestrator.gatekeeper

    def render_context(self, task_family: str | None = None) -> str:
        """Render active constant-context verified skills & REM anti-pattern guardrails."""
        return self.orchestrator.render_active_context(task_family=task_family)

    def run(
        self,
        task_id: str,
        task_family: str,
        prompt: str,
        *,
        artifact: PatchArtifact | None = None,
        metadata: dict[str, Any] | None = None,
        inject_context: bool = True,
    ) -> AgentRunResult:
        """Execute one verified wake turn and trigger auto-sleep when configured."""
        injected_context = self.render_context(task_family=task_family) if inject_context else ""
        augmented_prompt = (
            self._context_formatter(injected_context, prompt) if injected_context else prompt
        )

        raw_result = self.fn(augmented_prompt)
        returned_artifact: PatchArtifact | None = None
        if isinstance(raw_result, tuple):
            if len(raw_result) != 2:
                raise TypeError(
                    f"fn(prompt) tuple return must be (output_str, PatchArtifact | None); "
                    f"got tuple of length {len(raw_result)}."
                )
            raw_output, maybe_artifact = raw_result
            if maybe_artifact is not None and not isinstance(maybe_artifact, PatchArtifact):
                raise TypeError(
                    f"Second tuple element from fn(prompt) must be PatchArtifact or None; "
                    f"got {type(maybe_artifact).__name__}."
                )
            agent_output = str(raw_output)
            returned_artifact = maybe_artifact
        else:
            agent_output = str(raw_result)

        resolved_artifact = returned_artifact if returned_artifact is not None else artifact

        active_before = self.orchestrator.backend.get_active_artifact()
        ep_metadata = dict(metadata or {})
        ep_metadata.setdefault("injected_context", bool(injected_context))
        ep_metadata.setdefault(
            "active_version_before", active_before.version if active_before is not None else None
        )

        episode = self.orchestrator.wake_step(
            task_id=task_id,
            task_family=task_family,
            prompt=prompt,
            agent_output=agent_output,
            artifact=resolved_artifact,
            metadata=ep_metadata,
        )

        verified = episode.status == EpisodeStatus.VERIFIED
        quarantined = episode.status in {
            EpisodeStatus.QUARANTINED_INTEGRITY,
            EpisodeStatus.QUARANTINED_ADVERSARIAL,
        }

        sleep_report: SleepCycleReport | None = None
        sleep_recommended = False
        if verified:
            self._verified_since_last_sleep += 1
            if self.sleep_every is not None and self._verified_since_last_sleep >= self.sleep_every:
                if self.eval_fn is not None:
                    sleep_report = self.sleep(metadata={"trigger": "auto_sleep"})
                else:
                    sleep_recommended = True

        active_after = self.orchestrator.backend.get_active_artifact()
        return AgentRunResult(
            task_id=task_id,
            task_family=task_family,
            output=agent_output,
            episode=episode,
            verified=verified,
            quarantined=quarantined,
            injected_context=injected_context,
            sleep_report=sleep_report,
            sleep_recommended=sleep_recommended,
            active_version=active_after.version if active_after is not None else None,
        )

    def sleep(
        self,
        *,
        eval_fn: EvalFn | None = None,
        baseline_new_score: float | None = None,
        current_golden_score: float | None = None,
        new_tasks: Sequence[Any] | None = None,
        golden_tasks: Sequence[Any] | None = None,
        canary_probes: Sequence[Any] | None = None,
        canary_eval_fn: CanaryEvalFn | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> SleepCycleReport:
        """Run an offline NREM+REM sleep consolidation cycle gated by the Gatekeeper."""
        resolved_eval_fn = eval_fn if eval_fn is not None else self.eval_fn
        if resolved_eval_fn is None:
            raise ValueError(
                "sleep() requires an eval_fn (pass eval_fn to SomnaGuardAgent(...) or agent.sleep(eval_fn=...))."
            )

        resolved_new_tasks: list[Any]
        if new_tasks is not None:
            resolved_new_tasks = list(new_tasks)
        elif self.new_tasks is not None:
            resolved_new_tasks = list(self.new_tasks)
        else:
            resolved_new_tasks = [ep.task_id for ep in self.orchestrator.short_term_buffer]

        resolved_golden_tasks: list[Any]
        if golden_tasks is not None:
            resolved_golden_tasks = list(golden_tasks)
        elif self.golden_tasks is not None:
            resolved_golden_tasks = list(self.golden_tasks)
        else:
            resolved_golden_tasks = []

        resolved_canaries = (
            list(canary_probes)
            if canary_probes is not None
            else (list(self.canary_probes) if self.canary_probes is not None else None)
        )
        resolved_canary_eval = canary_eval_fn if canary_eval_fn is not None else self.canary_eval_fn
        resolved_baseline_new = (
            float(baseline_new_score)
            if baseline_new_score is not None
            else float(self.baseline_new_score)
        )

        if current_golden_score is not None:
            resolved_golden_score = float(current_golden_score)
        elif self._last_golden_score is not None:
            resolved_golden_score = float(self._last_golden_score)
        else:
            resolved_golden_score = 0.0

        report = self.orchestrator.sleep_cycle(
            eval_fn=resolved_eval_fn,
            baseline_new_score=resolved_baseline_new,
            current_golden_score=resolved_golden_score,
            new_tasks=resolved_new_tasks,
            golden_tasks=resolved_golden_tasks,
            canary_probes=resolved_canaries,
            canary_eval_fn=resolved_canary_eval,
            metadata=metadata,
        )
        self._verified_since_last_sleep = 0
        if report.decision.promoted and resolved_golden_tasks:
            self._last_golden_score = report.decision.metrics.candidate_golden_score
        return report

    def telemetry(self) -> dict[str, Any]:
        """Return merged persistent store and orchestrator telemetry."""
        stats = self.orchestrator.telemetry()
        stats["verified_since_last_sleep"] = self._verified_since_last_sleep
        stats["sleep_every"] = self.sleep_every
        return stats

    def close(self) -> None:
        """Close the underlying SQLite episodic store."""
        self.store.close()

    def __enter__(self) -> SomnaGuardAgent:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    @classmethod
    def from_callable(
        cls,
        fn: AgentCallable,
        verifier: DeterministicVerifier | CheckCallable,
        **kwargs: Any,
    ) -> SomnaGuardAgent:
        """Create a ``SomnaGuardAgent`` wrapping any Python callable."""
        return cls(fn=fn, verifier=verifier, **kwargs)

    @classmethod
    def from_openai_client(
        cls,
        client: OpenAIChatClientProtocol,
        *,
        model: str,
        verifier: DeterministicVerifier | CheckCallable,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra_create_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> SomnaGuardAgent:
        """Wrap an OpenAI or OpenAI-compatible client (Ollama, vLLM, OpenRouter) via duck typing."""
        return from_openai_client(
            client,
            model=model,
            verifier=verifier,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            extra_create_kwargs=extra_create_kwargs,
            **kwargs,
        )

    @classmethod
    def from_anthropic_client(
        cls,
        client: AnthropicMessagesClientProtocol,
        *,
        model: str,
        verifier: DeterministicVerifier | CheckCallable,
        max_tokens: int = 2048,
        system_prompt: str | None = None,
        temperature: float | None = None,
        extra_create_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> SomnaGuardAgent:
        """Wrap an Anthropic Messages client via duck typing (zero ``anthropic`` dependency)."""
        return from_anthropic_client(
            client,
            model=model,
            verifier=verifier,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
            temperature=temperature,
            extra_create_kwargs=extra_create_kwargs,
            **kwargs,
        )


def from_callable(
    fn: AgentCallable,
    verifier: DeterministicVerifier | CheckCallable,
    **kwargs: Any,
) -> SomnaGuardAgent:
    """Create a ``SomnaGuardAgent`` from any callable ``fn(prompt) -> str | tuple[str, PatchArtifact]``."""
    return SomnaGuardAgent(fn=fn, verifier=verifier, **kwargs)


def from_openai_client(
    client: OpenAIChatClientProtocol,
    *,
    model: str,
    verifier: DeterministicVerifier | CheckCallable,
    system_prompt: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    extra_create_kwargs: dict[str, Any] | None = None,
    **agent_kwargs: Any,
) -> SomnaGuardAgent:
    """Build a ``SomnaGuardAgent`` around a duck-typed OpenAI / OpenAI-compatible client.

    Works with ``openai.OpenAI``, ``AzureOpenAI``, Ollama, vLLM, or OpenRouter without
    requiring ``openai`` in SomnaGuard's dependencies.
    """
    if not isinstance(client, OpenAIChatClientProtocol):
        raise TypeError(
            "client must expose client.chat.completions.create(...) matching OpenAI's Chat API."
        )

    base_extra = dict(extra_create_kwargs or {})

    def _call(prompt_with_skills: str) -> str:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt_with_skills})
        req: dict[str, Any] = {
            "model": model,
            "messages": messages,
            **base_extra,
        }
        if temperature is not None:
            req["temperature"] = temperature
        if max_tokens is not None:
            req["max_tokens"] = max_tokens
        response = client.chat.completions.create(**req)
        return _extract_openai_text(response)

    return SomnaGuardAgent(fn=_call, verifier=verifier, **agent_kwargs)


def from_anthropic_client(
    client: AnthropicMessagesClientProtocol,
    *,
    model: str,
    verifier: DeterministicVerifier | CheckCallable,
    max_tokens: int = 2048,
    system_prompt: str | None = None,
    temperature: float | None = None,
    extra_create_kwargs: dict[str, Any] | None = None,
    **agent_kwargs: Any,
) -> SomnaGuardAgent:
    """Build a ``SomnaGuardAgent`` around a duck-typed Anthropic Messages client.

    Works with ``anthropic.Anthropic`` or compatible clients without requiring ``anthropic``
    in SomnaGuard's dependencies.
    """
    if not isinstance(client, AnthropicMessagesClientProtocol):
        raise TypeError(
            "client must expose client.messages.create(...) matching Anthropic's Messages API."
        )

    base_extra = dict(extra_create_kwargs or {})

    def _call(prompt_with_skills: str) -> str:
        req: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt_with_skills}],
            **base_extra,
        }
        if system_prompt:
            req["system"] = system_prompt
        if temperature is not None:
            req["temperature"] = temperature
        response = client.messages.create(**req)
        return _extract_anthropic_text(response)

    return SomnaGuardAgent(fn=_call, verifier=verifier, **agent_kwargs)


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
