"""Offline stub LLM — exercises the full agent pipeline with zero API calls.

Enable with LLM_STUB=1 in .env. Every "model" response is canned and clearly
marked [STUB]; what's actually being tested is the machinery around the model:
flow routing, hierarchical crews, task chaining, guardrails, output plumbing.

Two behaviors:
  * Router prompts (detected by their fixed instruction line) are classified
    with the same keyword heuristic the flow uses as fallback — deterministic.
  * Everything else gets a ReAct-terminal "Final Answer" so agent executors
    complete immediately without tool loops. The canned answer includes a
    citation line so the citation guardrail passes — by design: run with the
    guardrail marker removed and you can watch the guardrail reject it.
"""

from __future__ import annotations

from crewai.llms.base_llm import BaseLLM

_NUMERIC_HINTS = (
    "ratio", "margin", "debt", "cash", "dividend", "revenue",
    "growth", "buyback", "inventory", "leverage",
    "valuation", "wacc", "dcf", "worth", "value per share",
)

STUB_ANSWER = (
    "Final Answer: [STUB — no LLM was called] This is a canned response "
    "proving the agent pipeline end-to-end: routing, delegation, task "
    "context, and guardrails all executed. Replace by unsetting LLM_STUB "
    "and providing ANTHROPIC_API_KEY. Reference for guardrail check: "
    "10-K filed 2026-02-27 (accn 0001628280-26-012830)."
)


_CALLS = 0  # module-level: BaseLLM is a pydantic model, so no mutable class attrs


def call_count() -> int:
    return _CALLS


class StubLLM(BaseLLM):
    def __init__(self, **data):
        data.setdefault("model", "stub/offline")
        super().__init__(**data)

    def call(self, messages, tools=None, callbacks=None, available_functions=None,
             from_task=None, from_agent=None, response_model=None):
        global _CALLS
        _CALLS += 1
        text = messages if isinstance(messages, str) else " ".join(
            str(m.get("content", "")) for m in messages if isinstance(m, dict)
        )
        low = text.lower()
        # The flow's router prompt ends with this fixed instruction.
        if "answer with one word: numeric, narrative, or hybrid" in low:
            # Classify ONLY the question line — the prompt's own instruction
            # text mentions "ratios, cash flows, debt" and would always match.
            q = next(
                (ln for ln in low.splitlines() if ln.startswith("question:")), low
            )
            return "hybrid" if any(w in q for w in _NUMERIC_HINTS) else "narrative"
        return STUB_ANSWER

    def supports_stop_words(self) -> bool:
        return False

    def get_context_window_size(self) -> int:
        return 200_000
