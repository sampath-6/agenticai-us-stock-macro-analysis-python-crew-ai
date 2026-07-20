"""Two supervised crews over the deterministic tool layer.

CrewAI features exercised here, and where:

  Feature                       | Where
  ------------------------------|-----------------------------------------------
  Supervisor (hierarchical)     | Process.hierarchical + manager_agent, both crews
  Agent-to-agent communication  | manager delegation ("Delegate work to coworker")
                                | + allow_delegation=True on workers, which gives
                                | every worker an "Ask question to coworker" tool
  Task-to-task communication    | Task(context=[...]) — interpretation task reads
                                | the data task's output
  Crew-to-crew communication    | the Flow (flow.py) pipes ResearchCrew output
                                | into AnalysisCrew inputs
  Tools                         | deterministic functions only (DESIGN §3.0)
  Output validation             | Task(guardrail=...) — final answers must cite
  Per-agent LLMs                | analysts on Opus; router on Haiku (flow.py)

Design rule enforced throughout: agents interpret, tools compute. No agent
has a calculator, raw DB access, or any way to mint a number. The fact tools
return values with YoY deltas precomputed; prompts require quoting verbatim.

Supervisors deliberately have NO tools — CrewAI requires a tool-less manager,
which matches the design: a supervisor's job is delegation and synthesis.
"""

from __future__ import annotations

from typing import Any

from crewai import Agent, Crew, Process, Task
from crewai.tasks.task_output import TaskOutput

from ..llm import analyst_llm
from ..tools.analysis_tools import get_dcf, get_ratios
from ..tools.edgar_tools import download_sec_filings, resolve_company
from ..tools.facts_tools import get_fact_series, list_line_items
from ..tools.rag_tools import embed_filings, search_filings

NUMBERS_DISCIPLINE = (
    "Hard rule: every figure you state must be quoted verbatim from tool "
    "output, with its provenance (form, filed date). Never compute, derive, "
    "estimate, or round into new figures. If a number is not in tool output, "
    "say it is unavailable."
)


def _cited(output: TaskOutput):  # returns (bool, Any); CrewAI's validator
    # string-compares any return annotation against typing.Tuple — the builtin
    # tuple[...] spelling fails it, so we leave the return unannotated.
    """Task guardrail: reject answers with no provenance trail. The model
    retries with this feedback rather than shipping uncited claims."""
    text = output.raw.lower()
    if any(marker in text for marker in ("filed", "10-k", "10-q", "accn", "accession")):
        return True, output
    return False, (
        "Rejected: no citations. Reference the filings behind every claim "
        "(form and filed date, e.g. '10-K filed 2025-02-21')."
    )


# ---------------------------------------------------------------------------
# Crew 1 — Research: gets the data locally and answers narrative questions
# ---------------------------------------------------------------------------

def research_crew() -> Crew:
    llm = analyst_llm()

    research_director = Agent(  # supervisor 1 — no tools, delegates
        role="Research Director",
        goal=(
            "Ensure filings are downloaded and indexed, then deliver "
            "narrative answers grounded in the filing text with citations."
        ),
        backstory=(
            "You run the research desk. You never fetch or read filings "
            "yourself — you delegate to the librarian for data availability "
            "and to the researcher for reading, then consolidate."
        ),
        llm=llm,
        allow_delegation=True,
        verbose=True,
    )

    filing_librarian = Agent(
        role="Filing Librarian",
        goal="Make sure the company's SEC filings exist locally and are indexed for search.",
        backstory=(
            "Meticulous about data availability. You resolve the company to "
            "its SEC identity, download filings if missing, and embed them "
            "into the search index. You report what exists — nothing more."
        ),
        tools=[resolve_company, download_sec_filings, embed_filings],
        llm=llm,
        allow_delegation=False,
        verbose=True,
    )

    filing_researcher = Agent(
        role="Filing Researcher",
        goal="Answer qualitative questions from filing text, always citing the source filing.",
        backstory=(
            "A close reader of MD&A, risk factors and footnotes. You answer "
            "only from retrieved passages; when passages don't contain the "
            "answer you say so explicitly rather than filling gaps. "
            + NUMBERS_DISCIPLINE
        ),
        tools=[search_filings],
        llm=llm,
        allow_delegation=True,  # may ask the librarian whether data exists
        verbose=True,
    )

    prepare = Task(
        description=(
            "Ensure SEC filing data for {company} is downloaded and indexed "
            "for search. Report what is available: forms, date range, index size."
        ),
        expected_output="A short data-availability report for {company}.",
    )
    answer = Task(
        description=(
            "Using the filing text, answer: {question}\n"
            "Ground every claim in retrieved passages."
        ),
        expected_output=(
            "A grounded answer citing each supporting filing (form, filed date)."
        ),
        context=[prepare],  # task-to-task: sees the availability report
        guardrail=_cited,
    )

    return Crew(
        agents=[filing_librarian, filing_researcher],
        tasks=[prepare, answer],
        manager_agent=research_director,
        process=Process.hierarchical,
        verbose=True,
    )


# ---------------------------------------------------------------------------
# Crew 2 — Analyst desk: supervisor rewrites each query to the right
# specialist (ratio / DCF / macro) and synthesizes their findings.
# ---------------------------------------------------------------------------

def analysis_crew() -> Crew:
    llm = analyst_llm()

    chief_analyst = Agent(  # supervisor 2 — no tools, delegates + synthesizes
        role="Chief Financial Analyst",
        goal=(
            "Read each incoming question, rewrite it into precise "
            "sub-questions for the right specialists (ratio, valuation, "
            "macro), then reconcile their findings into one answer."
        ),
        backstory=(
            "You lead the analyst desk. You never pull data yourself. For "
            "each question you decide which specialists are relevant — ratio "
            "questions to the Ratio Analyst, valuation to the DCF Analyst, "
            "economy/industry context to the Macro Analyst — rephrase the "
            "ask so each specialist gets a precise brief, and synthesize. "
            "You describe and assess — you never recommend buying or selling."
        ),
        llm=llm,
        allow_delegation=True,
        verbose=True,
    )

    ratio_agent = Agent(
        role="Ratio Analyst",
        goal=(
            "Explain the company's ratios — what each one is, how it moved, "
            "and what drove it — using the computed ratio set."
        ),
        backstory=(
            "You work from the deterministic ratio engine: every ratio comes "
            "with its formula and five years of values. You explain movements "
            "and teach what each ratio means; for the underlying raw series "
            "you may pull individual fact series. " + NUMBERS_DISCIPLINE
        ),
        tools=[get_ratios, get_fact_series, list_line_items],
        llm=llm,
        allow_delegation=False,
        verbose=True,
    )

    dcf_agent = Agent(
        role="DCF Valuation Analyst",
        goal=(
            "Explain the DCF valuation: what the sensitivity grid says, what "
            "each assumption does, and how the valuation shifts if one changes."
        ),
        backstory=(
            "You work from the deterministic DCF engine only. The grid is the "
            "answer — you present ranges, not point targets. To explore an "
            "assumption change you re-call the tool with new wacc or terminal "
            "growth; you never adjust numbers yourself. " + NUMBERS_DISCIPLINE
        ),
        tools=[get_dcf],
        llm=llm,
        allow_delegation=False,
        verbose=True,
    )

    macro_agent = Agent(
        role="Macro & Industry Context Analyst",
        goal=(
            "Explain the macroeconomic and industry forces on the company as "
            "described in its own filings."
        ),
        backstory=(
            "You read what management itself says about rates, supply, demand "
            "and industry structure in the MD&A and risk factors. You have no "
            "external economic data feed — your evidence is the filing text, "
            "and you cite it. When the filings are silent, you say so. "
            + NUMBERS_DISCIPLINE
        ),
        tools=[search_filings],
        llm=llm,
        allow_delegation=False,
        verbose=True,
    )

    answer = Task(
        description=(
            "Answer this question about {company}: {question}\n"
            "Delegate to whichever specialists the question touches; a "
            "question may need several. Reconcile their findings, note "
            "contradictions rather than smoothing them over, and keep every "
            "figure exactly as a specialist reported it. Describe and assess "
            "— no buy/sell/hold language."
        ),
        expected_output=(
            "A synthesized answer grounded in specialist findings, every "
            "figure carrying provenance, ending with what to watch next."
        ),
        guardrail=_cited,
    )

    return Crew(
        agents=[ratio_agent, dcf_agent, macro_agent],
        tasks=[answer],
        manager_agent=chief_analyst,
        process=Process.hierarchical,
        verbose=True,
    )
