"""Retrieval tool over the Chroma narrative index.

The only tool that touches embeddings. Numbers do not live here.
"""

from __future__ import annotations

import json

from crewai.tools import tool

from ..edgar.resolve import CompanyNotFound, resolve
from ..rag.ingest import embed_company
from ..rag.store import search


@tool("Embed downloaded filings into the search index")
def embed_filings(company: str, forms: str = "10-K") -> str:
    """Index a company's already-downloaded SEC filings for semantic search.
    Run after downloading and before searching. Already-indexed filings are
    skipped, so repeat calls are cheap.

    Args:
        company: Ticker, name, or CIK.
        forms: Comma-separated form types to index (default "10-K").
    """
    form_tuple = tuple(f.strip().upper() for f in forms.split(",") if f.strip())
    try:
        rep = embed_company(company, forms=form_tuple or ("10-K",))
    except (CompanyNotFound, FileNotFoundError) as e:
        return json.dumps({"error": str(e)})
    return json.dumps(rep.__dict__, indent=1)


@tool("Search company filings")
def search_filings(company: str, query: str, form: str = "", top_k: int = 5) -> str:
    """Semantic search over a company's downloaded SEC filing text (MD&A, risk
    factors, footnotes). Use for qualitative questions — business description,
    what a line item consists of, management's explanation of a trend, risks.
    Do NOT use to look up financial figures; use the financial fact tools.

    Each result includes the source filing (form, date, accession) — cite it.

    Args:
        company: Ticker, name, or CIK.
        query: What to look for, phrased as meaning, e.g. "components of other
            income" or "floorplan financing arrangements".
        form: Optional filter, e.g. "10-K".
        top_k: Number of passages to return (default 5).
    """
    try:
        c = resolve(company)
    except CompanyNotFound as e:
        return json.dumps({"error": str(e)})
    hits = search(query, cik=c.cik, form=form or None, n_results=top_k)
    if not hits:
        return json.dumps(
            {"error": f"No indexed filings for {c.ticker}. Embed them first."}
        )
    return json.dumps(
        [
            {
                "citation": f"{h['form']} filed {h['filing_date']} (accn {h['accession']})",
                "relevance": round(1 - h["distance"], 3),
                "text": h["text"][:1500],
            }
            for h in hits
        ],
        indent=1,
    )
