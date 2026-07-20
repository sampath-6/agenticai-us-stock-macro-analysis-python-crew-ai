"""CrewAI tools for EDGAR ingestion.

These are deterministic: the LLM chooses *when* to call them and with what
company, never what they return. No agent computes anything here.
"""

from __future__ import annotations

import json
from dataclasses import asdict

from crewai.tools import tool

from ..edgar.download import DEFAULT_FORMS, DEFAULT_YEARS, default_since_year, download_company
from ..edgar.resolve import AmbiguousCompany, CompanyNotFound, resolve


@tool("Resolve company to SEC CIK")
def resolve_company(company: str) -> str:
    """Resolve a ticker, company name, or CIK to its official SEC identity.

    Use before downloading, to confirm which issuer is meant. Returns JSON with
    cik, ticker, name and the folder slug. Raises if the reference is ambiguous
    rather than guessing at an issuer.

    Args:
        company: A ticker ("PAG"), a name fragment ("penske automotive"),
            or a raw CIK ("1019849").
    """
    try:
        c = resolve(company)
    except (AmbiguousCompany, CompanyNotFound) as e:
        return json.dumps({"error": str(e)})
    return json.dumps(
        {"cik": c.cik, "ticker": c.ticker, "name": c.name, "folder": c.slug}
    )


@tool("Download SEC filings for a company")
def download_sec_filings(
    company: str, years: int = DEFAULT_YEARS, forms: str = "10-K,10-Q"
) -> str:
    """Download a company's recent SEC filings into a dedicated local folder.

    Creates data/companies/<TICKER>_<CIK>/ containing companyfacts.json (all
    XBRL financial facts), submissions.json (the filing index), and filings/
    organised by form type. Already-downloaded filings are skipped, so calling
    this repeatedly is cheap.

    Args:
        company: Ticker, company name, or CIK.
        years: How many years of filings to fetch. Defaults to 5.
        forms: Comma-separated SEC form types, e.g. "10-K,10-Q".
    """
    form_tuple = tuple(f.strip().upper() for f in forms.split(",") if f.strip())
    try:
        rep = download_company(
            company,
            forms=form_tuple or DEFAULT_FORMS,
            since_year=default_since_year(years),
        )
    except (AmbiguousCompany, CompanyNotFound) as e:
        return json.dumps({"error": str(e)})
    return json.dumps(asdict(rep), indent=2)
