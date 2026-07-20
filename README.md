# Fundamentals API (Python backend)

A FastAPI service that pulls a public company's SEC filings, computes
deterministic financial ratios and a DCF valuation, indexes filing narrative
for semantic search, and answers free-form questions through a supervised
CrewAI agent pipeline. Serves the Angular chat UI in
[`stock-macro-analysis-ui-angular`](../stock-macro-analysis-ui-angular).

Core design rule: **agents interpret, tools compute.** No LLM ever calculates
a ratio, discounts a cash flow, or invents a number — every figure an agent
states comes verbatim from a deterministic tool with its provenance (filing
form + date).

## Architecture at a glance

```
Angular UI  --HTTP/SSE-->  FastAPI (api/main.py)
                               |
                 +-------------+--------------+
                 |                             |
          session/job store              agents/flow.py (CrewAI Flow)
          (sqlite, data/app.db)                |
                 |                    +--------+---------+
        deterministic engines         |                  |
   analysis/ratios.py, dcf.py   research_crew()   analysis_crew()
                 |                  (narrative)      (numeric/DCF)
        edgar/ (download+resolve)        |                  |
        data/companies/<TICKER_CIK>/     v                  v
                 |                 rag/store.py       tools/*.py -> the
        rag/ingest.py -> Chroma    (Chroma search)    same deterministic
        (data/chroma/, narrative                       engines above
         chunks only)
```

- **Deterministic layer** (no LLM): `edgar/` downloads and caches SEC filings
  and XBRL facts; `analysis/ratios.py` and `analysis/dcf.py` compute the
  numbers; `rag/ingest.py` + `rag/store.py` chunk filing HTML into a Chroma
  vector index for narrative search.
- **Agent layer** (LLM, only for chat questions): `agents/flow.py` is a
  CrewAI `Flow` that routes each question (numeric / narrative / hybrid) to
  one or both of two hierarchical crews in `agents/crews.py`, each backed by
  the tools in `tools/*.py` which just call the deterministic layer.
- **API layer**: `api/main.py` (routes), `api/auth.py` (JWT), `api/jobs.py`
  (background job runner + SSE), `api/store.py` (chat session/message
  persistence, sqlite).

## Tech stack / key packages

| Concern | Package |
|---|---|
| Web framework | `fastapi`, `uvicorn`, `starlette` |
| Agent orchestration | `crewai` (Flow + hierarchical Crews), `crewai-cli` |
| LLM provider | `anthropic` (native CrewAI Anthropic provider — Claude Opus for analysts, Claude Haiku for routing), with a local Ollama fallback (`qwen2.5:3b-instruct` / `qwen2.5:1.5b`) if a live Claude call errors |
| Vector search | `chromadb` (embedded/local, bundled `all-MiniLM-L6-v2` via `onnxruntime` — no embedding API key needed) |
| Filing parsing | `beautifulsoup4` + `lxml` (HTML → text), `pdfplumber`/`pdfminer.six` (PDF support) |
| Auth | `PyJWT`, `argon2-cffi` (password hashing scaffold, unused by default) |
| Data/config | `pydantic`, `pydantic-settings`, `python-dotenv` |
| Storage | `sqlite3` (stdlib, chat sessions/messages), local JSON/HTML files under `data/companies/`, Chroma files under `data/chroma/` |
| HTTP client | `requests` (EDGAR), `httpx`/`aiohttp` (transitive via SDKs) |

Full pinned list: [`requirements.txt`](requirements.txt).

## Data flow

1. **Resolve** — `edgar/resolve.py` maps a ticker, name fragment, or raw CIK
   to a SEC `Company` (cik, ticker, name) via `company_tickers.json`.
   Ambiguous matches raise rather than guess.
2. **Download** — `edgar/download.py` fetches `submissions.json` (filing
   index) and `companyfacts.json` (all XBRL facts) plus the actual filing
   documents (10-K/10-Q/8-K/DEF 14A) from `data.sec.gov` /
   `www.sec.gov`, into `data/companies/<TICKER>_<CIK>/`. Filings are
   immutable on EDGAR, so re-runs skip files that already exist.
3. **Compute** — `analysis/ratios.py` derives ~5 years of liquidity,
   leverage, efficiency, profitability and capital-allocation ratios
   straight from `companyfacts.json` (instant vs. duration XBRL concepts
   handled explicitly; missing inputs are reported as "unavailable", never
   guessed). `analysis/dcf.py` projects 5 years of FCF from historical
   revenue CAGR × median FCF margin, applies a WACC × terminal-growth
   sensitivity grid (Gordon growth terminal value), and reports Bear/Base/Bull
   scenarios — the grid is the answer, not a single point estimate.
4. **Index** — `rag/ingest.py` strips filing HTML to text, chunks it
   paragraph-aware (~1000 tokens, overlapping), and embeds it into a local
   Chroma collection (`rag/store.py`) with metadata (cik, form, filing date,
   accession) for provenance. Only narrative goes here — numbers never do.
5. **Ask** — a chat question runs `agents/flow.py`'s `AnalysisFlow`:
   - `@start` ensures data is downloaded/indexed (deterministic, no LLM).
   - `@router` (Claude Haiku) classifies the question as `numeric`,
     `narrative`, or `hybrid`, with a keyword-based fallback if the model
     call fails or returns an unexpected word.
   - `numeric` → `analysis_crew()` (Ratio Analyst, DCF Analyst, Macro
     Analyst under a tool-less Chief Financial Analyst supervisor).
   - `narrative` → `research_crew()` (Filing Librarian, Filing Researcher
     under a tool-less Research Director supervisor).
   - `hybrid` → both crews run, then `analyst_llm()` merges their reports
     into one synthesized answer.
   - Every crew task carries a `guardrail` that rejects any answer with no
     filing citation, forcing a retry.

## Agents & tools (CrewAI)

| Crew | Supervisor (no tools, delegates) | Workers | Tools used |
|---|---|---|---|
| Research | Research Director | Filing Librarian, Filing Researcher | `resolve_company`, `download_sec_filings`, `embed_filings`, `search_filings` |
| Analysis | Chief Financial Analyst | Ratio Analyst, DCF Analyst, Macro & Industry Analyst | `get_ratios`, `get_dcf`, `get_fact_series`, `list_line_items`, `search_filings` |

All tools (`tools/*.py`) are thin wrappers around the deterministic engines —
an agent can never compute a figure itself, only request one.

`agents/trace.py` taps CrewAI's event bus to record "which agent did what"
(agent/task/tool start & finish events) per run; this is what powers
`GET /traces` and the UI's Architecture panel.

## Local LLM fallback (Ollama)

Every agent LLM (`llm.py`) is wrapped in `FallbackLLM`, which tries Claude
first; if that call raises for any reason — invalid/expired key, rate limit,
network outage, a retired model string — the error is logged and the
identical call is retried against a local Ollama model instead, so a chat
turn degrades to a weaker offline answer rather than failing the whole run.

| Role | Claude (primary) | Local fallback (Ollama) |
|---|---|---|
| Router (`router_llm()`) | `claude-haiku-4-5` | `qwen2.5:1.5b` |
| Analyst/worker agents (`analyst_llm()`) | `claude-opus-4-8` | `qwen2.5:3b-instruct` |

Requires [Ollama](https://ollama.com) running locally with those two models
pulled:

```bash
ollama pull qwen2.5:1.5b
ollama pull qwen2.5:3b-instruct
```

Controlled by `.env`: `LOCAL_FALLBACK_ENABLED` (default `1`), `OLLAMA_BASE_URL`
(default `http://localhost:11434`), `OLLAMA_ROUTER_MODEL`,
`OLLAMA_ANALYST_MODEL`. Set `LOCAL_FALLBACK_ENABLED=0` to let Claude errors
raise as before (no local dependency needed in that case).

The Claude failure is logged at `ERROR` and the switch itself at `WARNING`
under the `fundamentals.llm` logger, so both are visible in the server
console/logs without extra configuration:

```
ERROR fundamentals.llm: Claude call failed for analyst (claude-opus-4-8): ...
WARNING fundamentals.llm: FALLBACK ACTIVE: analyst switching to local model qwen2.5:3b-instruct after Claude error above — answer quality will be lower than Claude.
```

Design note: `FallbackLLM` subclasses CrewAI's `BaseLLM` directly (the same
pattern `llm_stub.py`'s `StubLLM` uses) rather than `crewai.LLM`, because
`LLM.__new__` routes an `"anthropic/..."` model string to a native-provider
class that isn't an instance of any custom subclass — a `.call()` override
on an `LLM` subclass would silently never execute. `FallbackLLM` instead
holds the primary and fallback as ordinary `crewai.LLM` instances and forwards
`supports_function_calling()` / `supports_stop_words()` /
`get_context_window_size()` to the primary, so the happy path (Claude
succeeds) behaves identically to calling Claude directly.

## API endpoints

Base URL: `http://127.0.0.1:8000` (loopback only — see Security below).

| Method | Path | Auth | Purpose |
|---|---|---|---|
| POST | `/auth/login` | — | Body `{email}`. Issues a JWT if it matches the single configured `AUTH_EMAIL`. |
| GET | `/auth/me` | JWT | Returns the authenticated email. |
| GET | `/sessions` | JWT | List chat sessions, newest first, with message counts. |
| POST | `/sessions` | JWT | Body `{company, kind: "ratios"\|"dcf"}`. Resolves the company, downloads its filings, computes the opening ratios/DCF briefing synchronously (no LLM), and returns the created session with that first assistant message. |
| DELETE | `/sessions/{id}` | JWT | Delete a session (cascades to its messages). |
| GET | `/sessions/{id}/messages` | JWT | List all messages in a session. |
| POST | `/sessions/{id}/messages` | JWT | Body `{question}`. Persists the user message, enqueues a background analysis job, returns `{job_id, session_id, status}` immediately (202). |
| GET | `/jobs/{job_id}` | JWT | Poll fallback: job status/result/error. |
| GET | `/jobs/{job_id}/stream` | JWT | Server-Sent Events stream of phase-progress events, ending with a `done` event carrying the persisted assistant message. |
| GET | `/traces` | JWT | Recent chat runs that triggered a live agent crew, with per-step "which agent did what" detail. `?limit=` (default 10). |
| GET | `/health` | — | `{status, llm_stub, anthropic_key_present}`. |

### Why chat is async (job + SSE)

A live-LLM hybrid question can run 8–15 agent/tool calls and take 60–150s —
too long for a synchronous request. `POST /sessions/{id}/messages` enqueues a
job and returns instantly; the UI opens `GET /jobs/{id}/stream` (via `fetch()`
+ `ReadableStream`, not `EventSource`, so the JWT can go in the
`Authorization` header instead of a URL query param) and renders phase events
(`ingest` → `route` → `research`/`analysis` → `synthesize`) as they arrive.
The final answer is persisted to sqlite regardless of whether the SSE
connection survives, so a dropped stream never loses the turn — the client
just re-fetches messages.

Jobs are in-process only (a Python dict + `asyncio.Queue`, no Redis, no job
table) — this is a single-user, loopback app by design.

## Security posture

- API binds `127.0.0.1` only (`api/run.py`) — the single biggest control.
- CORS locked to one configured origin (`CORS_ORIGIN`, default the Angular
  dev server), never `*`.
- Every non-auth route requires a JWT (`HS256`) whose `sub` matches the one
  `AUTH_EMAIL` in `.env`. There is no signup, user table, or password reset —
  nothing to enumerate. Login is by email only by product decision (an
  Argon2id password-hash path exists in config/deps but isn't wired in).
- No LLM-generated SQL anywhere; the sessions store uses parameterized
  queries only.
- Agents can never mint a figure — every number is quoted from a tool with
  provenance, enforced by a task guardrail that rejects uncited answers.

## Local data layout

```
data/
  app.db                     sqlite: chat sessions + messages (+ payload/trace JSON)
  chroma/                    Chroma's persistent vector index (narrative chunks)
  companies/<TICKER>_<CIK>/
    meta.json                resolved identity + last download summary
    submissions.json         SEC filing index
    companyfacts.json        all XBRL facts (the numbers)
    embed_report.json        last embedding run summary
    filings/<FORM>/*.htm     downloaded filing documents
```

## Configuration (`.env`)

Copy `.env.example` to `.env` and fill in:

| Variable | Purpose |
|---|---|
| `ANTHROPIC_API_KEY` | Claude API key (CrewAI's native Anthropic provider reads this exact name). |
| `LLM_STUB` | `1` runs the whole agent pipeline offline with canned `StubLLM` responses — no API calls, useful for testing routing/crews/guardrails. |
| `LOCAL_FALLBACK_ENABLED` | `1` (default) retries a failed Claude call against local Ollama (`qwen2.5:1.5b`/`qwen2.5:3b-instruct`) instead of raising. See [Local LLM fallback](#local-llm-fallback-ollama). |
| `OLLAMA_BASE_URL` / `OLLAMA_ROUTER_MODEL` / `OLLAMA_ANALYST_MODEL` | Local fallback endpoint and model names. Defaults assume `ollama serve` on its default port with both models pulled. |
| `EDGAR_USER_AGENT` | Required by SEC EDGAR — must include a real contact email or requests are blocked. |
| `AUTH_EMAIL` | The one email allowed to log in. |
| `AUTH_PASSWORD_HASH` | Argon2id hash slot (unused by the current email-only login). |
| `JWT_SECRET` | HS256 signing secret. Generate with `python -c "import secrets; print(secrets.token_urlsafe(64))"`. |
| `HOST` / `PORT` | Default `127.0.0.1:8000`. |
| `CORS_ORIGIN` | Default `http://localhost:4200` (the Angular dev server). |

## Running

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in JWT_SECRET, AUTH_EMAIL, ANTHROPIC_API_KEY or LLM_STUB=1, EDGAR_USER_AGENT
python -m src.fundamentals.api.run       # serves http://127.0.0.1:8000
```

### Logs

Logging is configured in code ([`logging_setup.py`](src/fundamentals/logging_setup.py)) —
no shell redirection needed. On startup (via either `run.py` or the `uvicorn`
CLI) a rotating file handler is attached to the root logger, so HTTP requests,
uvicorn startup, our `fundamentals.*` loggers (including the Claude→Ollama
fallback `ERROR`/`WARNING` lines), and any stdlib-logging library all land in
one file:

```
logs/stock-macro-analysis-crewai.log      # 5 MB per file, 5 rotated backups
```

Everything is also echoed to the console. Location/level are overridable via
`LOGS_DIR`, `LOG_FILE_NAME`, `LOG_LEVEL` in `.env`. Python has no log4j (that's
a Java library); this uses the standard-library `logging` module, its direct
equivalent (handler = appender, formatter = layout, logger = logger). Note:
CrewAI's verbose crew/agent boxes are printed via Rich, not the logging
module, so they show on the console but not in the file — the fallback signal
(which named agent switched to which local model) does land in the file.

### CLI (bypasses the API/agents — direct ingestion & testing)

```bash
python -m src.fundamentals.cli resolve "penske automotive"
python -m src.fundamentals.cli download PAG --years 5 --forms 10-K,10-Q
python -m src.fundamentals.cli embed PAG --forms 10-K
python -m src.fundamentals.cli search PAG "supply chain risk" --k 4
python -m src.fundamentals.cli ask PAG "How has gross margin trended?"   # needs ANTHROPIC_API_KEY or LLM_STUB=1
```

## Companies bundled in `data/`

Sample downloaded data ships for LAD (Lithia Motors), MSFT, NKE, PAG (Penske
Automotive), and STLA (Stellantis — a 20-F foreign private issuer, so the
ratio/DCF engines intentionally raise `NoAnnualData` for it since they only
parse US-GAAP 10-K concepts).
