"""Agent tools over the deterministic ratio and DCF engines.

The engines compute; these tools serialize. An agent calling them receives
finished figures with formulas and provenance — nothing to derive.
"""

from __future__ import annotations

import json
from dataclasses import asdict

from crewai.tools import tool

from ..analysis.dcf import compute_dcf
from ..analysis.ratios import compute_ratios
from ..edgar.resolve import AmbiguousCompany, CompanyNotFound


@tool("Get all financial ratios by category")
def get_ratios(company: str) -> str:
    """Get the full computed ratio set for a company, grouped by category
    (liquidity, leverage, efficiency, profitability, capital allocation),
    with 5 years of values and the formula for each. Quote these verbatim;
    ratios marked unavailable are genuinely not disclosed — say so.

    Args:
        company: Ticker, name, or CIK.
    """
    try:
        rep = compute_ratios(company)
    except (AmbiguousCompany, CompanyNotFound, FileNotFoundError) as e:
        return json.dumps({"error": str(e)})
    return json.dumps(
        {
            "company": rep.company,
            "ticker": rep.ticker,
            "years": rep.years,
            "categories": {
                cat: [
                    {
                        "name": r.name,
                        "formula": r.formula,
                        "by_year": r.by_year,
                        "unavailable": r.unavailable_reason or None,
                    }
                    for r in ratios
                ]
                for cat, ratios in rep.categories.items()
            },
        },
        indent=1,
    )


@tool("Get DCF valuation with sensitivity grid")
def get_dcf(company: str, wacc: float = 0.10, terminal_growth: float = 0.025) -> str:
    """Get the deterministic DCF valuation for a company: sensitivity grid
    (WACC × terminal growth), central case, and the history-derived
    assumptions. Present the GRID as the answer — a single point value is
    false precision. Never adjust these numbers; to explore an assumption
    change, call again with different wacc/terminal_growth.

    Args:
        company: Ticker, name, or CIK.
        wacc: Discount rate assumption (default 0.10).
        terminal_growth: Terminal growth assumption (default 0.025).
    """
    try:
        res = compute_dcf(company, wacc=wacc, terminal_growth=terminal_growth)
    except (AmbiguousCompany, CompanyNotFound, FileNotFoundError, ValueError) as e:
        return json.dumps({"error": str(e)})
    d = asdict(res)
    d["grid"] = {f"{w:.0%}": {f"{g:.1%}": v for g, v in row.items()}
                 for w, row in res.grid.items()}
    return json.dumps(d, indent=1)
