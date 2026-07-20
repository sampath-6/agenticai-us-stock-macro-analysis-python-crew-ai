"""AnalysisFlow — deterministic orchestration around the two crews.

Flow features exercised:

  @start          entry point (deterministic ingestion — no LLM)
  @router         branch on question type: numeric | narrative | hybrid
  @listen(label)  two branches subscribed to the SAME "hybrid" label
  and_(a, b)      join: synthesis fires only when BOTH hybrid branches finish
  Flow[State]     typed, shared Pydantic state across steps
  (@persist is available for resumable runs; off here to keep runs stateless)

Control flow lives here, in code. The LLM decides things only inside crews.
The router uses Haiku — it's a 3-way classification, not analysis.
"""

from __future__ import annotations

from typing import Callable

from crewai.flow.flow import Flow, and_, listen, router, start
from pydantic import BaseModel

from ..edgar.download import download_company
from ..llm import analyst_llm, router_llm
from ..rag.ingest import embed_company
from .crews import analysis_crew, research_crew

ROUTES = ("numeric", "narrative", "hybrid")

ROUTER_PROMPT = (
    "Classify this question about a public company into exactly one word.\n"
    "numeric: asks about financial figures, trends, ratios, cash flows, debt.\n"
    "narrative: asks about business description, risks, management "
    "explanations, what something consists of.\n"
    "hybrid: needs both figures and filing narrative.\n"
    "Question: {q}\n"
    "Answer with one word: numeric, narrative, or hybrid."
)


class AskState(BaseModel):
    company: str = ""
    question: str = ""
    route: str = ""
    narrative_findings: str = ""
    numeric_findings: str = ""
    answer: str = ""


class AnalysisFlow(Flow[AskState]):
    # A run can take minutes with a live LLM. `_on_event` (set by ask()) lets
    # a caller stream phase progress to the UI over SSE. It is deliberately not
    # part of AskState — callbacks aren't serializable and state stays pure.
    _on_event: Callable[[dict], None] | None = None

    def _notify(self, phase: str, message: str) -> None:
        cb = self._on_event
        if cb is None:
            return
        try:
            cb({"type": "status", "phase": phase, "message": message})
        except Exception:
            # Progress reporting must never break the analysis itself.
            pass

    # -- deterministic ingestion: plain Python, no agent involved -----------
    @start()
    def ensure_data(self):
        self._notify("ingest", "Ensuring filings are downloaded and indexed…")
        download_company(self.state.company)   # cached: skips existing files
        embed_company(self.state.company)      # cached: skips indexed filings
        return "ready"

    # -- routing: cheap model, hard fallback --------------------------------
    @router(ensure_data)
    def classify(self):
        try:
            raw = router_llm().call(ROUTER_PROMPT.format(q=self.state.question))
            word = str(raw).strip().lower().split()[-1].strip(".")
        except Exception:
            word = ""
        if word not in ROUTES:
            q = self.state.question.lower()
            numeric_hint = any(
                w in q for w in ("ratio", "margin", "debt", "cash", "dividend",
                                 "revenue", "growth", "buyback", "inventory",
                                 "valuation", "wacc", "dcf", "worth")
            )
            word = "hybrid" if numeric_hint else "narrative"
        self.state.route = word
        self._notify("route", f"Routed as {word}.")
        return word

    # -- single-crew branches ----------------------------------------------
    @listen("narrative")
    def narrative_only(self):
        self._notify("research", "Research crew reading the filing narrative…")
        out = research_crew().kickoff(
            inputs={"company": self.state.company, "question": self.state.question}
        )
        self.state.answer = out.raw
        return self.state.answer

    @listen("numeric")
    def numeric_only(self):
        self._notify("analysis", "Analyst desk working the numbers…")
        out = analysis_crew().kickoff(
            inputs={"company": self.state.company, "question": self.state.question}
        )
        self.state.answer = out.raw
        return self.state.answer

    # -- hybrid: both crews, then a join ------------------------------------
    # Two listeners on the same router label both fire; and_() below waits
    # for both before synthesizing. This is the crew-to-crew communication
    # seam: outputs meet in Flow state, not inside either crew.
    @listen("hybrid")
    def hybrid_research(self):
        self._notify("research", "Research crew reading the filing narrative…")
        out = research_crew().kickoff(
            inputs={"company": self.state.company, "question": self.state.question}
        )
        self.state.narrative_findings = out.raw
        return out.raw

    @listen("hybrid")
    def hybrid_numbers(self):
        self._notify("analysis", "Analyst desk working the numbers…")
        out = analysis_crew().kickoff(
            inputs={"company": self.state.company, "question": self.state.question}
        )
        self.state.numeric_findings = out.raw
        return out.raw

    @listen(and_(hybrid_research, hybrid_numbers))
    def hybrid_synthesize(self):
        self._notify("synthesize", "Merging narrative and financial findings…")
        merged = analyst_llm().call(
            "Merge these two reports into one coherent answer to the "
            f"question: {self.state.question}\n\n"
            "Keep every citation and every figure exactly as written — do not "
            "recompute or invent numbers. Note any contradiction explicitly. "
            "Describe and assess; no buy/sell/hold language.\n\n"
            f"--- Narrative report ---\n{self.state.narrative_findings}\n\n"
            f"--- Financial report ---\n{self.state.numeric_findings}"
        )
        self.state.answer = str(merged)
        return self.state.answer


def ask(
    company: str,
    question: str,
    on_event: Callable[[dict], None] | None = None,
) -> AskState:
    """Run the analysis Flow.

    `on_event`, if given, receives progress dicts as the Flow moves through
    its phases — the seam the async job API uses to stream SSE updates. It is
    called from whatever thread runs the Flow, so the callback must be
    thread-safe (the JobManager hands off to the event loop safely).
    """
    flow = AnalysisFlow()
    flow._on_event = on_event
    flow.kickoff(inputs={"company": company, "question": question})
    return flow.state
