"""FastAPI backend for the Angular chat UI.

Security posture (DESIGN security notes):
  - binds 127.0.0.1 (run.py) — the single biggest control
  - CORS locked to the Angular dev origin, not "*"
  - every non-auth route requires a JWT whose sub is the one configured email
  - no LLM-generated SQL anywhere; sessions store uses parameterized queries

Each chat session is bound to one company (picked at session creation); each
message is a question routed through the agent Flow. With LLM_STUB=1 answers
are canned and instant; with a real key a hybrid question can take minutes, so
posting a message enqueues a background job (see jobs.py) and the UI streams
phase progress + the final answer over SSE (DESIGN §3.4).

Run:  python -m src.fundamentals.api.run
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ..config import settings
from ..edgar.resolve import AmbiguousCompany, CompanyNotFound, resolve
from ..logging_setup import setup_logging
from . import store
from .auth import LoginRequest, TokenResponse, current_user, issue_token
from .jobs import jobs

# Configure file + console logging as soon as the app module is imported, so
# it is in place whether the server is started via run.py or the uvicorn CLI.
setup_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Capture the running event loop so job worker threads can hand progress
    # events back to it (see jobs.JobManager).
    jobs.bind_loop(asyncio.get_running_loop())
    yield


app = FastAPI(title="Fundamentals API", version="0.1", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.cors_origin],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- auth -------------------------------------------------------------------

@app.post("/auth/login", response_model=TokenResponse)
def login(body: LoginRequest) -> TokenResponse:
    return issue_token(body.email)


@app.get("/auth/me")
def me(user: str = Depends(current_user)) -> dict:
    return {"email": user}


# --- sessions ---------------------------------------------------------------

class CreateSession(BaseModel):
    company: str = Field(min_length=1, max_length=80)
    kind: str = Field(default="ratios", pattern="^(ratios|dcf)$")


@app.get("/sessions")
def sessions(user: str = Depends(current_user)) -> list[dict]:
    return store.list_sessions()


@app.post("/sessions", status_code=201)
async def create_session(body: CreateSession, user: str = Depends(current_user)) -> dict:
    try:
        c = resolve(body.company)
    except (AmbiguousCompany, CompanyNotFound) as e:
        raise HTTPException(422, str(e))

    label = "DCF & Ratios" if body.kind == "ratios" else "DCF"
    sess = store.create_session(
        company=c.name, ticker=c.ticker,
        title=f"{c.ticker} · {label}", kind=body.kind,
    )

    # Preemptive briefing: download data if needed, run the deterministic
    # engine, and open the session with the finished numbers. No LLM — the
    # chat exists to discuss these, not to generate them.
    # Returns (text, payload): text is the fallback/agent-readable form,
    # payload the structured JSON the UI renders visually.
    def _briefing() -> tuple[str, str]:
        import json as _json
        from dataclasses import asdict

        from ..analysis import dcf as dcf_mod
        from ..analysis import ratios as ratios_mod
        from ..edgar.download import download_company

        def _dcf_payload(res) -> dict:
            d = asdict(res)
            d["kind"] = "dcf"
            d["grid"] = {
                f"{w:.0%}": {f"{g:.1%}": v for g, v in row.items()}
                for w, row in res.grid.items()
            }
            return d

        download_company(c.ticker)  # cached after first time
        if body.kind == "dcf":
            res = dcf_mod.compute_dcf(c.ticker)
            return dcf_mod.format_briefing(res), _json.dumps(_dcf_payload(res))

        rep = ratios_mod.compute_ratios(c.ticker)
        d = {
            "kind": "ratios",
            "company": rep.company,
            "ticker": rep.ticker,
            "years": rep.years,
            "reportable_segments": rep.reportable_segments,
            "categories": {
                cat: {
                    "summary": rep.summaries.get(cat, ""),
                    "ratios": [
                        {
                            "name": r.name,
                            "formula": r.formula,
                            "by_year": r.by_year,
                            "operands": r.operands or None,
                            "unavailable": r.unavailable_reason or None,
                        }
                        for r in ratios
                    ],
                }
                for cat, ratios in rep.categories.items()
            },
        }
        # DCF valuation rides along as a section of the same briefing — the
        # projection scenarios are computed on this initial load, next to the
        # ratios, so one company view carries both.
        text = ratios_mod.format_briefing(rep)
        try:
            dres = dcf_mod.compute_dcf(c.ticker)
            d["dcf"] = _dcf_payload(dres)
            text += "\n\n" + dcf_mod.format_briefing(dres)
        except Exception as e:
            d["dcf"] = None
            text += f"\n\n(DCF valuation could not be computed: {e})"
        return text, _json.dumps(d)

    try:
        briefing, payload = await run_in_threadpool(_briefing)
        store.add_message(
            sess["id"], "assistant", briefing, route="briefing", payload=payload
        )
    except Exception as e:
        store.add_message(
            sess["id"], "assistant",
            f"Could not compute the opening {label} briefing: {e}", route="error",
        )
    return store.get_session(sess["id"])


@app.delete("/sessions/{session_id}", status_code=204)
def delete_session(session_id: str, user: str = Depends(current_user)) -> None:
    if not store.delete_session(session_id):
        raise HTTPException(404, "No such session")


@app.get("/sessions/{session_id}/messages")
def messages(session_id: str, user: str = Depends(current_user)) -> list[dict]:
    if not store.get_session(session_id):
        raise HTTPException(404, "No such session")
    return store.list_messages(session_id)


# --- runtime traceability -----------------------------------------------------

@app.get("/traces")
def traces(limit: int = 10, user: str = Depends(current_user)) -> list[dict]:
    """Recent chat runs with a captured agent trace — "which agent did what",
    newest first. Deterministic briefings never appear here (no crew runs to
    trace); this is populated only when a live chat question runs a crew."""
    import json as _json

    out = []
    for row in store.list_traces(limit):
        trace = _json.loads(row["trace"])
        out.append({
            "message_id": row["id"],
            "session_id": row["session_id"],
            "ticker": row["ticker"],
            "company": row["company"],
            "created_at": row["created_at"],
            **trace,  # question, route, steps
        })
    return out


# --- chat -------------------------------------------------------------------

class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


@app.post("/sessions/{session_id}/messages", status_code=202)
async def chat(
    session_id: str, body: ChatRequest, user: str = Depends(current_user)
) -> dict:
    """Enqueue an analysis job and return immediately (DESIGN §3.4).

    A live-LLM run takes minutes, so this never blocks: it persists the user's
    message, starts a background job, and returns its id. The UI then opens the
    SSE stream below for phase progress and the final answer.
    """
    sess = store.get_session(session_id)
    if not sess:
        raise HTTPException(404, "No such session")

    store.add_message(session_id, "user", body.question)
    job = jobs.start(session_id, sess["ticker"], body.question)
    return {"job_id": job.id, "session_id": session_id, "status": job.status}


@app.get("/jobs/{job_id}")
def job_status(job_id: str, user: str = Depends(current_user)) -> dict:
    """Poll fallback for clients that can't (or lost the) SSE stream."""
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "No such job")
    return {
        "job_id": job.id,
        "session_id": job.session_id,
        "status": job.status,
        "error": job.error,
        "result": job.result,
    }


@app.get("/jobs/{job_id}/stream")
async def job_stream(job_id: str, user: str = Depends(current_user)) -> StreamingResponse:
    """Server-Sent Events: one `data:` line of JSON per phase event, ending
    with a `{"type": "done", "message": ...}` carrying the persisted answer.

    Auth note: EventSource can't send an Authorization header, so the Angular
    client consumes this with fetch()+ReadableStream and keeps the Bearer
    token in the header — the JWT never goes in the URL.
    """
    if jobs.get(job_id) is None:
        raise HTTPException(404, "No such job")

    async def gen():
        async for event in jobs.stream(job_id):
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "llm_stub": settings.llm_stub,
        "anthropic_key_present": bool(settings.anthropic_api_key),
    }
