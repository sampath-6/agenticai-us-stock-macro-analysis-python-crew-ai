"""CrewAI LLM wiring for Anthropic, with a local-Ollama fallback.

CrewAI 1.15 uses a native Anthropic provider (not LiteLLM), selected by the
`anthropic/` model prefix and authenticated from ANTHROPIC_API_KEY.

Its built-in default is claude-3-5-sonnet-20241022, which was retired in
October 2025 — every model here is set explicitly for that reason.

Fallback: every agent LLM is wrapped in FallbackLLM. A call first tries
Claude; if that raises for any reason (bad/expired key, rate limit, network
outage, retired model...), the error is logged and the identical call is
retried against a local Ollama model, so a chat turn degrades to a weaker
offline answer instead of failing outright. Set LOCAL_FALLBACK_ENABLED=0 to
disable and let Claude errors raise as before.
"""

from __future__ import annotations

import logging
from typing import Any

from crewai import LLM
from crewai.llms.base_llm import BaseLLM

from .config import settings

logger = logging.getLogger("fundamentals.llm")

ANALYST = "anthropic/claude-opus-4-8"
ROUTER = "anthropic/claude-haiku-4-5"


def _stub():
    from .llm_stub import StubLLM

    return StubLLM()


class FallbackLLM(BaseLLM):
    """Tries `primary` (Claude); on any error, logs it and retries the same
    call against `fallback` (a local Ollama model).

    Subclasses BaseLLM directly (not crewai.LLM) because LLM.__new__ routes
    "anthropic/..." model strings to a native-provider class that isn't an
    instance of any custom subclass — overriding .call() on an LLM subclass
    would silently never run. Composition avoids that: `primary`/`fallback`
    are ordinary crewai.LLM instances, each fully wired for its own provider.

    supports_function_calling/supports_stop_words/get_context_window_size
    forward to `primary` so the happy path (Claude succeeds) behaves exactly
    like calling primary directly — CrewAI's executor reads these once to
    pick native-tool-calling vs. ReAct prompting for the whole turn, before
    any fallback could be known to be needed.
    """

    primary: Any
    fallback: Any
    label: str = ""

    def _who(self, from_agent) -> str:
        """CrewAI passes the actual Agent invoking this call as `from_agent`
        (see agent_utils.get_llm_response) — its `.role` is the specific agent
        name (e.g. "Ratio Analyst", "Filing Librarian"), far more useful in
        logs than the coarse "analyst"/"router" tier label. Falls back to the
        tier label for calls with no agent context (the flow's bare router
        classification call, the hybrid-synthesis merge call).
        """
        role = getattr(from_agent, "role", None)
        return f"{role} ({self.label})" if role else self.label

    def call(
        self,
        messages,
        tools=None,
        callbacks=None,
        available_functions=None,
        from_task=None,
        from_agent=None,
        response_model=None,
    ):
        who = self._who(from_agent)
        try:
            return self.primary.call(
                messages,
                tools=tools,
                callbacks=callbacks,
                available_functions=available_functions,
                from_task=from_task,
                from_agent=from_agent,
                response_model=response_model,
            )
        except Exception as e:
            logger.error(
                "Claude call failed for %s (%s): %s",
                who, self.primary.model, e, exc_info=True,
            )
            logger.warning(
                "FALLBACK ACTIVE: %s registering with local model %s after "
                "Claude error above — answer quality will be lower than Claude.",
                who, self.fallback.model,
            )
            return self.fallback.call(
                messages,
                tools=tools,
                callbacks=callbacks,
                available_functions=available_functions,
                from_task=from_task,
                from_agent=from_agent,
                response_model=response_model,
            )

    def supports_function_calling(self) -> bool:
        fn = getattr(self.primary, "supports_function_calling", None)
        return bool(fn()) if callable(fn) else False

    def supports_stop_words(self) -> bool:
        return self.primary.supports_stop_words()

    def get_context_window_size(self) -> int:
        return self.primary.get_context_window_size()


def _with_local_fallback(claude_model: str, ollama_model: str, label: str) -> BaseLLM:
    primary = LLM(model=claude_model, api_key=settings.anthropic_api_key)
    if not settings.local_fallback_enabled:
        return primary
    fallback = LLM(model=f"ollama/{ollama_model}", base_url=settings.ollama_base_url)
    return FallbackLLM(
        model=f"fallback({claude_model} -> ollama/{ollama_model})",
        primary=primary,
        fallback=fallback,
        label=label,
    )


def analyst_llm():
    """For agents that reason over pre-computed numbers and write commentary.

    With LLM_STUB=1 in .env, returns the offline stub instead — the whole
    pipeline runs with canned answers and zero API calls. Otherwise wrapped
    with a local Ollama fallback unless LOCAL_FALLBACK_ENABLED=0.
    """
    if settings.llm_stub:
        return _stub()
    settings.require("anthropic_api_key")
    return _with_local_fallback(ANALYST, settings.ollama_analyst_model, "analyst")


def router_llm():
    """Classification only (numeric | narrative | hybrid) — no analysis."""
    if settings.llm_stub:
        return _stub()
    settings.require("anthropic_api_key")
    return _with_local_fallback(ROUTER, settings.ollama_router_model, "router")
