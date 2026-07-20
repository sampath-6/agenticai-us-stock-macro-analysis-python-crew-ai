# Fundamental Analysis Engine — Design

**Status:** design draft, pre-implementation
**Scope:** single-user local app. SEC EDGAR (US issuers), 5 years of history, ratio + capital-allocation + DCF analysis, with a RAG layer over filing narrative.

---

## 1. Reframing the idea

The working title says "macro analysis," but nothing in the requirement is macroeconomic. Every item on the list — turnover ratios, debt/equity, dividends vs. reinvestment, capital allocation, DCF, inventory management, retained earnings — is **fundamental analysis of a single issuer's financial statements**. That is a different discipline with different sources. Suggest renaming to `fundamental-analysis` before the name calcifies into package paths and API routes.

The second reframe matters more:

> **This is not a RAG application. It is a deterministic financial engine with a RAG sidecar.**

Sort the requirements by what actually answers them:

| Requirement | Answered by | Why |
|---|---|---|
| Debt/equity, current ratio, asset ratios | Computed from XBRL | Pure arithmetic on tagged facts |
| Inventory turnover, DSO/DPO/CCC | Computed from XBRL | Needs averaging over periods — arithmetic |
| Dividends vs. reinvestment, capital allocation | Computed from cash flow statement | Sum and ratio of tagged cash flows |
| Retained earnings trajectory | Computed from XBRL | Direct tag + roll-forward |
| DCF valuation | Computed, assumption-driven | Deterministic model over projected FCF |
| **"What does other income infer?"** | **RAG over footnotes** | The *number* is tagged; the *composition* is prose |
| **Order book / backlog** | **RAG over MD&A** | See §6 — often not tagged at all |
| "Is management's story consistent with the numbers?" | RAG + computed, together | Cross-check narrative against arithmetic |

Roughly 85% of the requirement is math. If you build RAG-first and ask Chroma "what was FY23 inventory turnover," you will get confidently wrong answers — embeddings retrieve *similar text*, they do not do arithmetic and they do not reliably read table cells. **Numbers come from SQL. Prose comes from Chroma. The LLM narrates over both and computes neither.**

---

## 2. Verified findings that constrain the design

These were probed live against EDGAR (Apple, CIK 0000320193) before writing this doc. They are not assumptions.

### 2.1 Concept drift — no single tag spans 5 years

Apple's revenue lives under three different us-gaap concepts across history:

```
SalesRevenueNet                                   210 facts, FY2009-2018
Revenues                                           11 facts, FY2018 only
RevenueFromContractWithCustomerExcludingAssessedTax  113 facts, FY2019-2026
```

A naïve `facts["us-gaap"]["Revenues"]` fetch returns **11 facts from one year** and silently produces a 5-year chart with a 4-year hole. Every line item needs a **resolution chain**: an ordered list of candidate concepts, tried in priority order, with provenance recorded for which one supplied each period. This is the single highest-risk area in the build — get it wrong and every downstream ratio is quietly wrong.

### 2.2 Restatements — facts are duplicated 3x

Apple's FY revenue: **37 facts across only 21 distinct periods.** Each fiscal year is re-reported in the two subsequent 10-Ks as a comparative column. Naïve ingestion triple-counts.

Dedupe on `(concept, start, end, form)`, then choose by `filed` date. But which one you pick is a **product decision, not a bug fix**:
- **Latest `filed`** → as-currently-restated. Consistent for trend charts.
- **Earliest `filed`** → as-originally-reported. What the market actually saw at the time.

Store *all* versions, expose the choice as a flag, default to latest. The delta between them is itself a signal worth surfacing — a company that restates often is telling you something.

### 2.3 `companyfacts` carries no segment dimensions

The fact objects contain exactly these keys:

```
{accn, start, end, val, fy, fp, form, filed, frame}
```

There is **no segment or geography axis**. Every fact is consolidated-entity-only.

**Resolved:** "sections" means *UI grouping* (liquidity / leverage / efficiency / profitability / returns), not business segments. `companyfacts` covers this completely — no raw XBRL instance parsing needed, and ingestion stays on the tidy JSON endpoint.

Consequence to hold onto: **no per-segment analysis is possible in this design.** No iPhone-vs-Services margin, no geographic breakdown. If that's ever wanted, it's a new ingestion path (parsing the XBRL instance document attached to each filing for its dimensional contexts), not a query change. Worth saying out loud in the UI rather than letting a consolidated number get read as a segment one.

### 2.4 Order book is often not disclosed at all

Apple has **zero** `RemainingPerformanceObligation` or `Backlog` tags. For issuers where backlog matters (industrials, defense, capital goods) it's sometimes tagged as `RevenueRemainingPerformanceObligation`, but frequently it exists only as prose in MD&A — or isn't disclosed. Treat order book as: try the tag → fall back to RAG → **explicitly report "not disclosed."** Never let the LLM improvise a number here.

---

## 3. Architecture — CrewAI Flow + Crews

### 3.0 The load-bearing rule

> **Agents orchestrate and interpret. Deterministic tools compute. An agent must never produce a number.**

This is the whole design. Get it wrong and the app is unfixable in a way that's hard to detect — it will return plausible, confidently wrong ratios.

The proposed agent list needs re-sorting against it:

| You proposed | Verdict | Why |
|---|---|---|
| "DCF calculation agent" | **Tool, not an agent** | DCF is arithmetic over projected cash flows. An LLM asked to "calculate DCF" will hallucinate the number and explain it fluently. There is no upside — only a nondeterministic wrapper around a deterministic function. |
| "Fetching from internet agent" | **Tool, not an agent** | EDGAR ingestion is a rate-limited API call with a fixed URL pattern and a fixed dedupe rule (§2.2). No judgment. An agent adds LLM latency, cost, and a way to fetch the wrong CIK. |
| "Cash flow analysis agent" | **Split** | The waterfall math is a tool. Reading the output and writing "payout has exceeded FCF three years running, funded by debt" is genuine agent work. |

So the rule in practice: **the ratio engine and DCF engine from §5–6 become CrewAI `@tool` functions.** They keep their purity, their unit tests, and their provenance. Agents call them and narrate the results.

### 3.1 Flow for the pipeline, Crew for the judgment

CrewAI has two primitives, and the docs draw the line exactly where this project needs it:

| | Flow | Crew |
|---|---|---|
| Execution | Event-driven, branching, loops | Agents working tasks |
| Control | You write the control flow | The LLM decides |
| Use for | Ingestion, computation, routing | Interpretation, synthesis |

Ingestion → concept resolution → dedupe → ratios → DCF is a **fixed pipeline with zero judgment calls**. That is a Flow, and most of it is plain Python. Only the final interpretation layer is a Crew.

```
                    Angular UI
                        │ REST + JWT (async job + SSE)
                    FastAPI
                        │
        ┌───────────────┴────────────────┐
        │   AnalysisFlow (deterministic) │
        │                                │
        │  @start   ingest_edgar()  ─────┼──► tools: fetch, resolve, dedupe
        │  @listen  compute_ratios() ────┼──► tools: pure ratio fns
        │  @listen  compute_dcf()   ─────┼──► tools: DCF + sensitivity
        │  @router  route_question()     │    (numeric | narrative | hybrid)
        │  @listen  InterpretationCrew   │
        └───────────────┬────────────────┘
                        │ .kickoff(inputs={facts, ratios, dcf})
        ┌───────────────┴────────────────┐
        │      InterpretationCrew        │
        │  manager: Chief Analyst        │
        │   ├─ Capital Allocation Analyst│
        │   ├─ Efficiency Analyst        │
        │   ├─ Leverage Analyst          │
        │   └─ Narrative Analyst (RAG)   │
        └────────────────────────────────┘
                        │
              DuckDB (facts) │ Chroma (prose)
```

Everything above the Crew box is deterministic. **The Crew receives already-computed numbers as input and only writes prose about them.** It has no tool that can produce a new figure.

### 3.2 Your "multiple supervisors"

CrewAI's supervisor concept is `Process.hierarchical` with a `manager_agent` that delegates to workers. That gives you **one** supervisor per crew. Multiple supervisors = **a Flow orchestrating multiple crews**, which is what the diagram shows and is the right shape.

Start with **one** crew and one manager, though. Four specialist analysts is already 5+ LLM round-trips per analysis. Add crews when a single crew demonstrably underperforms — not upfront.

### 3.3 Agents that earn their place

An agent is justified only when the task needs judgment that can't be expressed as a function:

- **Chief Analyst (manager)** — delegates, synthesizes the section reports into one view.
- **Capital Allocation Analyst** — reads the waterfall, judges whether payout is sustainable and whether buybacks are real or dilution-masking.
- **Efficiency Analyst** — reads turnover trends, judges whether inventory build is growth or trouble.
- **Leverage Analyst** — reads the debt profile, judges whether leverage is funding growth or covering shortfall.
- **Narrative Analyst** — the only agent with a retrieval tool. Answers "what does other income consist of?" from the footnotes, and diffs risk factors year over year.

Each gets `allow_delegation=False` except the manager. Each gets **only** the tools its section needs — a leverage analyst with a DCF tool will use it.

### 3.4 Cost and latency — the thing that bites

Every agent turn is an LLM call. A 5-agent hierarchical crew is **~8–15 calls and 60–150 seconds** per full analysis. That has two consequences:

1. **The REST API cannot be synchronous.** `POST /analyze` returns a job ID immediately; the UI subscribes to `GET /analyze/{id}/stream` (SSE) for progress. A blocking request will hit browser and proxy timeouts.
2. **Cache aggressively.** Ratios for a given `(cik, fy)` never change once ingested. Compute once, store in DuckDB, and let the crew read them. Re-running the Flow should re-run the *crew*, not the pipeline.

Model choice: `claude-opus-4-8` for the manager and analysts. For the router (a classification task), `claude-haiku-4-5` is enough and much faster.

### 3.5 Non-negotiable guardrails

- **No agent gets a calculator, a code interpreter, or raw DB access.** Numbers arrive as Flow inputs, pre-computed.
- **Every tool returns provenance** alongside its value — accession number, form, period — and the agents are instructed to cite it.
- **Validate the output.** After the crew returns, assert every number in its prose appears in the Flow's computed inputs. A figure that doesn't match is a hallucination and should fail loudly, not ship. Trusting the prompt here is not enough.

### 3.6 Layer responsibilities

- **EDGAR client** *(tool)* — HTTP only. Rate limiting, retries, caching, `User-Agent`. Knows nothing about finance.
- **Normalizer** *(plain Python, in the Flow)* — raw JSON → typed facts. Resolves concept chains, dedupes restatements, stamps provenance.
- **Fact store (DuckDB)** — one long/tidy table. Never overwritten in place; ingestion is append + version.
- **Ratio engine** *(tools)* — **pure functions.** `f(facts) → ratio`. No I/O, no DB, no LLM. Correctness is won or lost here, and purity is what makes it testable against hand-checked numbers.
- **DCF engine** *(tool)* — deterministic, assumptions in / valuation out.
- **RAG layer** *(one tool, Narrative Analyst only)* — Chroma over filing *narrative only*. Never over financial tables.
- **Router** *(`@router` in the Flow)* — classifies the question, dispatches to SQL or Chroma or both.

**Why DuckDB over SQLite:** the workload is analytical — window functions over time series for averaging, growth, and rolling ratios. DuckDB is columnar, embedded, zero-config, and reads Parquet natively. Same "just a local file" simplicity, far better fit. SQLite stays for auth/app state if you want the separation.

### 3.7 Verified API shapes

Probed against the live CrewAI docs — `crewai` 1.15.3.

```python
# Tools — the computation layer
from crewai.tools import tool

@tool("Compute inventory turnover")
def inventory_turnover(cik: str, fy: int) -> dict:
    """COGS / average inventory for a fiscal year. Returns value plus provenance."""
    ...  # pure function; no LLM anywhere near this

# Flow — the deterministic pipeline
from crewai.flow.flow import Flow, listen, start, router
from pydantic import BaseModel

class AnalysisState(BaseModel):
    cik: str = ""
    facts: dict = {}
    ratios: dict = {}

class AnalysisFlow(Flow[AnalysisState]):
    @start()
    def ingest(self):
        self.state.facts = fetch_and_normalize(self.state.cik)

    @listen(ingest)
    def compute(self, _):
        self.state.ratios = run_ratio_engine(self.state.facts)

    @listen(compute)
    def interpret(self, _):
        return InterpretationCrew().crew().kickoff(
            inputs={"ratios": self.state.ratios}   # numbers arrive pre-computed
        )
```

Note `@persist` for state across restarts, and `or_()` / `and_()` for join conditions — both useful once ingestion fans out across companies.

---

## 4. Data model

```sql
-- Companies
company(cik PK, ticker, name, sic, fiscal_year_end)

-- The core fact table (long format, one row per fact-version)
fact(
  cik, concept, taxonomy,      -- e.g. 'us-gaap', 'InventoryNet'
  unit,                        -- 'USD', 'shares', 'USD/shares'
  period_start, period_end,    -- null start = instant (balance sheet)
  fy, fp, form,                -- 2024, 'FY'|'Q1'..'Q4', '10-K'|'10-Q'
  value,
  accn, filed,                 -- provenance: which filing, when
  is_latest BOOL,              -- computed: latest filed for this period
  PRIMARY KEY (cik, concept, period_start, period_end, accn)
)

-- Resolution audit — which concept actually supplied each line item
line_item_resolution(cik, line_item, fy, resolved_concept, fallback_depth)

-- Filing documents, for RAG provenance
filing(accn PK, cik, form, filed, period, url, doc_type)

-- DCF scenarios are user data, versioned, never auto-overwritten
dcf_scenario(id, cik, name, assumptions JSON, created_at)
```

Chroma metadata per chunk — this is what makes citation possible:

```python
{"cik": ..., "accn": ..., "form": "10-K", "fy": 2024,
 "section": "Item 7 MD&A" | "Item 1A Risk Factors" | "Note 12 Debt",
 "filed": "2024-11-01", "url": ...}
```

Filter by `cik` + `fy` **before** vector search, always. Unfiltered similarity search across companies and years is how you get FY2019 risk factors answering an FY2024 question.

---

## 5. The ratio engine

Group ratios into the sections the UI renders. Each is a pure function with an explicit numerator/denominator provenance trail, so the UI can always answer "where did this number come from?"

**Liquidity** — current, quick, cash ratio, working capital
**Leverage** — debt/equity, net debt/EBITDA, interest coverage, debt/assets
**Efficiency** — inventory turnover, DSO, DPO, **cash conversion cycle**, asset turnover, fixed-asset turnover
**Profitability** — gross/operating/net margin, ROA, **ROE (DuPont-decomposed)**, ROIC
**Capital allocation** — the core of your ask, see below
**Per-share** — EPS trend, book value/share, FCF/share

### Two things to get right

**Averaging balance-sheet items.** Inventory turnover is `COGS / average inventory`, not `COGS / ending inventory`. Income-statement items are *flows over a period*; balance-sheet items are *instants*. Mixing them without averaging is the most common ratio bug in existence. Encode this in the type system if you can — make `Instant` and `Duration` distinct types so the compiler catches it.

**Sign conventions.** `PaymentsOfDividends` is reported positive in XBRL but is a cash *outflow*. Normalize signs at ingestion, once, centrally — not in each ratio.

### Capital allocation (your "is cash draining out in dividends or reinvesting?")

This deserves its own view, not a ratio row. Build a **sources and uses waterfall** per year:

```
Operating Cash Flow
  ├─→ Maintenance capex (proxy: D&A)
  ├─→ Growth capex (capex − D&A, floored at 0)
  ├─→ Acquisitions
  ├─→ Dividends
  ├─→ Buybacks
  ├─→ Debt paydown
  └─→ Δ Cash
```

Then the interpretive layer, which is what you actually want:
- **Reinvestment rate** = (capex + acquisitions) / OCF
- **Shareholder return rate** = (dividends + buybacks) / OCF
- **Payout sustainability** = dividends / FCF — **>1 sustained is the red flag**
- **Buyback quality** — shares repurchased vs. *share count actually falling*. If buybacks are large but count is flat, they're funding dilution, not returning capital. This is one of the highest-signal checks available and almost nobody computes it.
- **Retained earnings vs. market value created** — Buffett's test: for every $1 retained over 5 years, how much market value was created?

### Anti-goal

The engine describes; it does not recommend. No buy/sell/hold, no price targets, no "this stock is undervalued." It reports that payout exceeds FCF and lets the user draw the conclusion. Keep this boundary in the prompt *and* in the UI copy — it's the difference between an analysis tool and unlicensed investment advice.

---

## 6. DCF

Deterministic. The LLM must never produce the number — it may only explain the output.

```
Inputs (all user-editable, all defaulted from history):
  revenue growth  ← default: 5yr CAGR
  operating margin ← default: 5yr median
  tax rate        ← default: 5yr effective median
  capex % revenue ← default: 5yr median
  ΔNWC % revenue  ← default: 5yr median
  WACC            ← default: CAPM-ish, but see below
  terminal growth ← default: 2.5%

Output: FCF projection → PV → EV → equity value → per share
```

Two honesty requirements:

1. **Sensitivity is mandatory, not optional.** Ship a WACC × terminal-growth grid by default. A single DCF number is false precision; the grid shows the honest range, which for most companies spans 3x. Make the grid the primary display and the point estimate secondary.
2. **WACC cannot come from EDGAR.** Beta and equity risk premium are market data, not filing data. Either accept a user input, or add a market-data source — but don't silently hardcode 10% and present the output as derived from filings.

---

## 7. The RAG layer — deliberately narrow

**What goes in Chroma:** Item 1 (Business), Item 1A (Risk Factors), Item 3 (Legal), Item 7 (MD&A), and the **footnotes** — debt, revenue recognition, segments, commitments. The footnotes are where "what does other income infer?" is actually answered.

**What never goes in Chroma:** the financial statement tables. They're already in DuckDB, structured and exact. Embedding them adds a way to get them wrong.

**Chunking:** section-aware, never fixed-size. Split on filing item boundaries, then on subheadings, target ~1000 tokens with overlap. A risk factor cut in half retrieves as two incoherent fragments.

**The highest-value RAG feature** isn't Q&A — it's **risk-factor diff across years.** Embed each year's Item 1A, then diff FY2023 against FY2024: what was added, dropped, or reworded? New risk factors are a leading indicator, and this is nearly impossible to do by hand across 5 years. It's the thing this app can do that a spreadsheet can't.

---

## 8. Query routing

```
Question → classifier
  ├─ numeric   → SQL against DuckDB → LLM narrates the result
  ├─ narrative → Chroma (filtered by cik+fy) → LLM answers with citation
  └─ hybrid    → both → LLM synthesizes
```

"How's inventory management?" is **hybrid**: turnover trend from SQL + the inventory footnote from Chroma + management's own explanation from MD&A. That combination is the app's actual product.

Hard rule: **every number in an answer carries a provenance link** — accession number, form, period. If the LLM emits a figure not present in the SQL result or a retrieved chunk, that's a bug, and it's worth an automated check in the response path rather than trusting the prompt.

---

## 9. Auth

Single user, single configured email. Keep it genuinely simple and don't build a user system:

- Email + password hash (argon2) in `.env` / local config. **One** account, provisioned by a CLI command, not a signup route.
- `POST /auth/login` → short-lived access JWT (15 min) + refresh token.
- Middleware validates `sub` against the one configured email. Any other subject → 401.
- No registration endpoint, no password reset, no roles. Binding to a single configured identity *is* the authorization model.
- Bind to `127.0.0.1` by default.

Since it's local and single-user, JWT is arguably ceremony over a session cookie — but it's fine, it's cheap, and it keeps the door open if this ever leaves localhost.

---

## 10. Angular UI

- **Overview** — 5yr financials, key ratios, health flags
- **Ratios** — sectioned (liquidity/leverage/efficiency/profitability), sparkline per ratio, click → the exact facts and filing behind it
- **Capital Allocation** — the waterfall, reinvestment vs. return, payout sustainability, buyback-quality check
- **DCF** — assumption sliders, live recompute, sensitivity grid front and center
- **Filings** — filing list, risk-factor year-over-year diff
- **Ask** — chat, with citations rendered as links to the source filing

One UI principle worth committing to: **every displayed number is clickable down to its filing.** In financial tooling, unsourceable numbers are worse than absent ones — they get trusted.

---

## 11. Build order

Each phase ends somewhere useful.

| Phase | Deliverable | Proves |
|---|---|---|
| **0** | **Python 3.13 venv** (see §12.1), rename repo, un-nest the Angular folder, scaffold FastAPI + DuckDB + Angular | Wiring |
| **1** | EDGAR client + normalizer + **concept resolution + dedupe** — plain Python, no CrewAI | The hard part, first |
| **2** | Ratio engine as pure fns, hand-verified vs. Apple's real 10-K | Correctness |
| **3** | REST + JWT + Overview/Ratios UI | Usable end-to-end |
| **4** | Capital allocation waterfall | Your core ask |
| **5** | DCF + sensitivity grid | Valuation |
| **6** | **Wrap phases 1–5 as CrewAI `@tool`s; add `AnalysisFlow`** | Orchestration over a working core |
| **7** | **One `InterpretationCrew`** (manager + 2 analysts) + async job API + SSE | Agents earn their keep |
| **8** | Filing text → chunker → Chroma; Narrative Analyst; Ask tab | Narrative |
| **9** | Risk-factor diff; more specialist analysts if warranted | The differentiator |

**Phase 1 and 2 are the whole project.** Concept resolution and ratio correctness are where this succeeds or fails. RAG is phase 6 for a reason — it's the part that *feels* like the innovation and is actually the least load-bearing. Building it first is the most common way projects like this end up as an impressive demo that quietly reports the wrong debt/equity ratio.

**Validation gate for phase 2:** pick 3 companies across different sectors, hand-compute 10 ratios each from the actual PDF 10-K, and assert against them in tests. If the engine can't reproduce numbers you calculated by hand, nothing downstream matters.

---

## 12. EDGAR operational notes

```
Ticker→CIK    https://www.sec.gov/files/company_tickers.json
All facts     https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json
One concept   https://data.sec.gov/api/xbrl/companyconcept/CIK##########/us-gaap/{tag}.json
Filing index  https://data.sec.gov/submissions/CIK##########.json
Full-text     https://efts.sec.gov/LATEST/search-index?q=...
```

- **`User-Agent` header is mandatory** and must include a real contact email. Requests without it get blocked.
- **10 req/sec limit.** Token-bucket it centrally in the client; don't scatter `sleep()` calls.
- CIK is **zero-padded to 10 digits** in URLs.
- `companyfacts` is ~3.7MB for Apple. Cache the raw JSON to disk keyed by CIK + fetch date — re-fetching during ratio development wastes time and goodwill.
- Fiscal ≠ calendar. Apple's FY2024 ends 2024-09-28. Never assume December.
- Prefer the bulk `companyfacts` call over per-concept calls: one request instead of ~500.

---

## 13. Open questions

1. ~~**§2.3 — "sections"**~~ — **resolved: UI ratio grouping.** Scope unchanged; `companyfacts` is sufficient; no segment analysis in scope.
2. **Restatement default:** as-restated or as-originally-reported?
3. **LLM provider:** Claude API assumed. Embeddings need a separate choice — Chroma's default local model (`all-MiniLM-L6-v2`) is free, offline, adequate; Voyage is better for retrieval quality. Local default is the right call unless retrieval disappoints.
4. **Refresh cadence:** on-demand, or scheduled polling for new filings?
5. **Market data:** needed for WACC and for the retained-earnings-vs-market-value test. In scope?
