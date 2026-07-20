"""Deterministic financial-fact tools over the downloaded companyfacts.json.

This is the interim numbers layer until the full normalizer + DuckDB engine
lands. It already handles the two data hazards verified in DESIGN §2:

  - Concept drift: line items resolve through an ordered fallback chain
    (Apple's revenue lives under three different tags across years).
  - Restatements: the same period appears in up to three filings; we dedupe
    on (start, end) keeping the latest-filed value.

Every figure returned carries provenance (concept, form, filed date). YoY
changes are computed here, in Python — agents quote them, never derive them.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from crewai.tools import tool

from ..config import settings
from ..edgar.resolve import CompanyNotFound, resolve

# Ordered fallback chains for common line items (DESIGN §2.1).
LINE_ITEMS: dict[str, list[str]] = {
    "revenue": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
    ],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "operating_income": ["OperatingIncomeLoss"],
    "operating_cash_flow": [
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    ],
    "capex": [
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
    ],
    "dividends_paid": ["PaymentsOfDividends", "PaymentsOfDividendsCommonStock"],
    "buybacks": ["PaymentsForRepurchaseOfCommonStock"],
    "total_debt": [
        "LongTermDebt",
        "LongTermDebtNoncurrent",
        "DebtInstrumentCarryingAmount",
    ],
    "total_equity": [
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ],
    "total_assets": ["Assets"],
    "inventory": ["InventoryNet", "InventoryCarryingValue"],
    "retained_earnings": ["RetainedEarningsAccumulatedDeficit"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue"],
    "interest_expense": ["InterestExpense", "InterestExpenseDebt", "InterestExpenseNonoperating"],
    "cogs": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"],
    # Items below serve the ratio/DCF engines (analysis/); they are also
    # queryable through the chat tool for free.
    "current_assets": ["AssetsCurrent"],
    "current_liabilities": ["LiabilitiesCurrent"],
    "receivables": ["AccountsReceivableNetCurrent", "ReceivablesNetCurrent"],
    "gross_profit": ["GrossProfit"],
    "pretax_income": [
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
    ],
    "tax_expense": ["IncomeTaxExpenseBenefit"],
    "depreciation": [
        "DepreciationDepletionAndAmortization",
        "DepreciationAmortizationAndAccretionNet",
        "Depreciation",
    ],
    "shares_diluted": ["WeightedAverageNumberOfDilutedSharesOutstanding"],
}


def _facts_path(slug: str) -> Path:
    return settings.companies_dir / slug / "companyfacts.json"


def _is_annual(e: dict) -> bool:
    """True if this fact covers an annual period (or is a balance-sheet instant).

    Critical subtlety (verified live): in companyfacts, `fy`/`fp` describe the
    FILING, not the fact — every value reported in a 10-K carries fp="FY",
    including its quarterly disclosures. Filtering on fp alone returns four
    quarters masquerading as fiscal years. The reliable test is the actual
    period length.
    """
    start, end = e.get("start"), e.get("end")
    if not end:
        return False
    if not start:
        return True  # instant fact (balance sheet at period end)
    days = (date.fromisoformat(end) - date.fromisoformat(start)).days
    return 330 <= days <= 380


def _annual_series(facts: dict, concepts: list[str]) -> tuple[str, list[dict]]:
    """Resolve through the chain; return (winning_concept, deduped FY series)."""
    gaap = facts.get("facts", {}).get("us-gaap", {})
    merged: dict[tuple, dict] = {}
    used = []
    for concept in concepts:
        node = gaap.get(concept)
        if not node:
            continue
        for unit, entries in node.get("units", {}).items():
            for e in entries:
                if e.get("form") != "10-K" or not _is_annual(e):
                    continue
                key = (e.get("start"), e.get("end"))
                # Restatement dedupe: keep the latest-filed value per period.
                if key not in merged or e["filed"] > merged[key]["filed"]:
                    merged[key] = {**e, "concept": concept, "unit": unit}
        if merged and not used:
            used.append(concept)
        # Keep earlier-priority values; later chain entries only fill gaps.
    rows = sorted(merged.values(), key=lambda r: r["end"])
    return (used[0] if used else ""), rows


@tool("List known financial line items")
def list_line_items() -> str:
    """List the financial line items available from the fact tool, e.g.
    revenue, net_income, operating_cash_flow, dividends_paid, total_debt.
    Call this first if unsure what to ask get_fact_series for."""
    return json.dumps(sorted(LINE_ITEMS.keys()))


@tool("Get annual financial fact series")
def get_fact_series(company: str, line_item: str, years: int = 5) -> str:
    """Get a company's annual (fiscal-year) values for one financial line item,
    from its SEC XBRL facts. Returns each year's value, the YoY change already
    computed, and provenance (XBRL concept, form, filed date). Quote these
    numbers verbatim — do not recalculate or derive new figures from them.

    Args:
        company: Ticker, name, or CIK.
        line_item: One of the keys from list_line_items, e.g. "revenue",
            "operating_cash_flow", "dividends_paid", "inventory".
        years: How many recent fiscal years to return (default 5).
    """
    try:
        c = resolve(company)
    except CompanyNotFound as e:
        return json.dumps({"error": str(e)})

    path = _facts_path(c.slug)
    if not path.exists():
        return json.dumps(
            {"error": f"No downloaded data for {c.ticker}. Run the download tool first."}
        )
    item = line_item.strip().lower()
    if item not in LINE_ITEMS:
        return json.dumps(
            {"error": f"Unknown line item {line_item!r}.",
             "known_items": sorted(LINE_ITEMS)}
        )

    facts = json.loads(path.read_text(encoding="utf-8"))
    concept, rows = _annual_series(facts, LINE_ITEMS[item])
    if not rows:
        return json.dumps(
            {"error": f"{c.ticker} reports none of the tags for {item!r}.",
             "tags_tried": LINE_ITEMS[item]}
        )

    series = []
    prev = None
    for r in rows:
        yoy = None
        if prev not in (None, 0):
            yoy = round(100 * (r["val"] - prev) / abs(prev), 1)
        series.append(
            {
                # Derived from the period end, NOT r["fy"] — that field names
                # the filing's fiscal year, which is wrong for comparatives.
                "fiscal_year": int(r["end"][:4]),
                "period_end": r["end"],
                "value": r["val"],
                "unit": r["unit"],
                "yoy_change_pct": yoy,
                "provenance": f"{r['concept']} | {r['form']} filed {r['filed']}",
            }
        )
        prev = r["val"]

    # YoY is computed over the full history above, THEN windowed — so the
    # first year shown still has a valid delta.
    series = series[-max(1, years):]

    return json.dumps(
        {"company": c.name, "ticker": c.ticker, "line_item": item,
         "resolved_concept": concept, "series": series},
        indent=1,
    )
