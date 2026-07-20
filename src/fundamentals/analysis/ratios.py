"""Deterministic ratio engine — pure computation over XBRL annual facts.

DESIGN §5 rules enforced here:
  - Balance-sheet items are INSTANTS; flow items are DURATIONS. Every ratio
    mixing them uses the average of opening and closing balance.
  - A ratio whose input is missing is reported as unavailable with the missing
    item named — never silently skipped, never guessed.
  - No LLM anywhere near this module. Agents receive these numbers finished.

Categories mirror the UI grouping decision (§2.3): liquidity, leverage,
efficiency, profitability, capital allocation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from statistics import median

from ..edgar.resolve import resolve
from ..tools.facts_tools import LINE_ITEMS, _annual_series, _facts_path


class NoAnnualData(Exception):
    """Raised when a company's XBRL facts carry no usable 10-K annual data.

    The usual cause: a foreign private issuer (e.g. Stellantis, Shell, ASML)
    files Form 20-F under IFRS instead of Form 10-K under US-GAAP — being
    listed on a US exchange (NYSE/Nasdaq) does not change that filer status.
    This engine only resolves us-gaap concepts from 10-K annual periods, so
    an FPI's facts resolve to nothing. Raised here, not discovered as a bare
    IndexError three call-sites away.
    """

# Which line items are balance-sheet instants (need averaging in mixed ratios).
_INSTANT_ITEMS = {
    "inventory", "total_assets", "total_equity", "total_debt", "cash",
    "current_assets", "current_liabilities", "receivables", "retained_earnings",
}


# Ratios whose value is a dollar amount rather than a pure multiple.
_MONEY = {"Free cash flow ($)"}


@dataclass
class Ratio:
    name: str
    formula: str
    by_year: dict[int, float | None] = field(default_factory=dict)
    # Per year, the numerator/denominator that produced the ratio — the
    # "1M / 2M = 0.5" the user sees on expand. Shape:
    #   {year: {"num": {"label", "value"}, "den": {...}, "op": "/" | "−"}}
    operands: dict[int, dict] = field(default_factory=dict)
    unavailable_reason: str = ""

    @property
    def latest(self) -> float | None:
        vals = [v for v in self.by_year.values() if v is not None]
        years = [y for y, v in self.by_year.items() if v is not None]
        return self.by_year[max(years)] if years else None


@dataclass
class RatioReport:
    company: str
    ticker: str
    cik: int
    years: list[int] = field(default_factory=list)
    categories: dict[str, list[Ratio]] = field(default_factory=dict)
    # One deterministic interpretive line per category (the specialist's read,
    # phrased only over numbers this engine computed — never invented).
    summaries: dict[str, str] = field(default_factory=dict)
    # Reportable operating segments (from NumberOfReportableSegments). The
    # per-segment figures themselves are NOT in companyfacts — consolidated
    # only — so ratios here are company-wide; this count anchors the honest
    # "why no business-line split" note in the UI.
    reportable_segments: int | None = None


def _build_table(
    facts: dict, years: int
) -> tuple[dict[str, dict[int, float]], list[int]]:
    """item -> {fiscal_year: value}, plus the sorted year window."""
    table: dict[str, dict[int, float]] = {}
    all_years: set[int] = set()
    for item, chain in LINE_ITEMS.items():
        _, rows = _annual_series(facts, chain)
        series = {int(r["end"][:4]): float(r["val"]) for r in rows}
        if series:
            table[item] = series
            all_years |= set(series)
    window = sorted(all_years)[-(years + 1):]  # +1: averaging needs prior year
    return table, window


def _reportable_segments(facts: dict) -> int | None:
    """Latest annual NumberOfReportableSegments, if the company tags it.

    This is the ONLY segment signal companyfacts carries — a count, not the
    per-segment financials. It exists to justify, not enable, a business-line
    breakdown (see edgar-data-gotchas: no segment axis in companyfacts)."""
    node = facts.get("facts", {}).get("us-gaap", {}).get("NumberOfReportableSegments")
    if not node:
        return None
    best_end, best_val = "", None
    for entries in node.get("units", {}).values():
        for e in entries:
            if e.get("form") == "10-K" and e.get("end", "") > best_end:
                best_end, best_val = e["end"], int(e["val"])
    return best_val


class _Calc:
    """Per-year accessor with instant-averaging and missing-input tracking.

    ratio()/diff() also record the operands they combined so the engine can
    surface the arithmetic behind each figure — the "1M / 2M = 0.5" view.
    """

    def __init__(self, table: dict[str, dict[int, float]]) -> None:
        self.table = table
        self.missing: set[str] = set()
        self.num: tuple[str, float | None] | None = None
        self.den: tuple[str, float | None] | None = None
        self.op: str = "/"

    def flow(self, item: str, year: int) -> float | None:
        v = self.table.get(item, {}).get(year)
        if v is None:
            self.missing.add(item)
        return v

    def avg(self, item: str, year: int) -> float | None:
        """Average of opening and closing balance for an instant item."""
        cur = self.table.get(item, {}).get(year)
        prev = self.table.get(item, {}).get(year - 1)
        if cur is None:
            self.missing.add(item)
            return None
        return (cur + prev) / 2 if prev is not None else cur

    def instant(self, item: str, year: int) -> float | None:
        v = self.table.get(item, {}).get(year)
        if v is None:
            self.missing.add(item)
        return v

    def ratio(
        self, num_label: str, num_val: float | None,
        den_label: str, den_val: float | None,
    ) -> float | None:
        self.num, self.den, self.op = (num_label, num_val), (den_label, den_val), "/"
        if num_val is None or den_val in (None, 0):
            return None
        return num_val / den_val

    def diff(
        self, a_label: str, a_val: float | None,
        b_label: str, b_val: float | None,
    ) -> float | None:
        self.num, self.den, self.op = (a_label, a_val), (b_label, b_val), "−"
        if a_val is None or b_val is None:
            return None
        return a_val - b_val


def _ratio(name: str, formula: str, years: list[int], fn) -> Ratio:
    r = Ratio(name=name, formula=formula)
    missing_all: set[str] = set()
    for y in years:
        try:
            val, missing, operands = fn(y)
        except ZeroDivisionError:
            val, missing, operands = None, set(), None
        r.by_year[y] = round(val, 3) if val is not None else None
        if operands is not None:
            r.operands[y] = operands
        missing_all |= missing
    if all(v is None for v in r.by_year.values()):
        r.unavailable_reason = (
            f"not disclosed (missing: {', '.join(sorted(missing_all))})"
            if missing_all else "not derivable from reported tags"
        )
    return r


def _trend(series: list[float | None]) -> str:
    """Direction of a ratio over the window, first→last available value."""
    pts = [v for v in series if v is not None]
    if len(pts) < 2 or pts[0] == 0:
        return "flat"
    change = (pts[-1] - pts[0]) / abs(pts[0])
    if change > 0.08:
        return "rising"
    if change < -0.08:
        return "falling"
    return "roughly flat"


def _fmt_val(name: str, v: float | None) -> str:
    if v is None:
        return "—"
    if name in _MONEY:
        return f"${v / 1e9:.2f}B" if abs(v) >= 1e9 else f"${v / 1e6:.0f}M"
    return f"{v:.2f}"


def _summarize(ratios: list[Ratio], years: list[int]) -> str:
    """One deterministic sentence describing a category — latest value and
    direction per ratio. Only reports numbers already computed above."""
    parts = []
    for r in ratios:
        label = r.name.replace(" ($)", "")  # keep "Free cash flow", drop the tag
        if r.unavailable_reason:
            parts.append(f"{label} not disclosed")
            continue
        series = [r.by_year.get(y) for y in years]
        parts.append(f"{label} {_fmt_val(r.name, r.latest)} ({_trend(series)})")
    return "; ".join(parts) + "." if parts else ""


def compute_ratios(query: str, years: int = 5) -> RatioReport:
    company = resolve(query)
    facts = json.loads(_facts_path(company.slug).read_text(encoding="utf-8"))
    table, window = _build_table(facts, years)
    yrs = window[1:] if len(window) > years else window  # drop the avg-only year

    if not yrs:
        raise NoAnnualData(
            f"No 10-K annual XBRL facts found for {company.ticker} ({company.name}) "
            f"in the last {years} years. This usually means it's a foreign private "
            f"issuer filing Form 20-F (IFRS) rather than Form 10-K (US-GAAP) — being "
            f"listed on a US exchange doesn't change that. This engine currently "
            f"reads 10-K / US-GAAP facts only."
        )

    def make(name, formula, fn):
        return _ratio(name, formula, yrs, fn)

    def wrap(f):
        """Run f against a fresh calc; report (value, missing_items, operands).

        Operands are whatever the ratio's last ratio()/diff() call recorded —
        the arithmetic the UI reveals on expand."""
        def run(y):
            c = _Calc(table)
            v = f(c, y)
            operands = None
            if c.num is not None and c.den is not None:
                operands = {
                    "num": {"label": c.num[0], "value": c.num[1]},
                    "den": {"label": c.den[0], "value": c.den[1]},
                    "op": c.op,
                }
            return v, c.missing, operands
        return run

    def sub(c, a_item, b_item, y):
        """current − inventory style numerator (None if either side absent)."""
        a, b = c.instant(a_item, y), c.instant(b_item, y)
        return None if a is None or b is None else a - b

    def fcf(c, y):
        ocf, capex = c.flow("operating_cash_flow", y), c.flow("capex", y)
        return None if ocf is None or capex is None else ocf - capex

    report = RatioReport(
        company=company.name, ticker=company.ticker, cik=company.cik, years=yrs
    )
    report.categories = {
        "liquidity": [
            make("Current ratio", "current assets / current liabilities",
                 wrap(lambda c, y: c.ratio(
                     "current assets", c.instant("current_assets", y),
                     "current liabilities", c.instant("current_liabilities", y)))),
            make("Quick ratio", "(current assets − inventory) / current liabilities",
                 wrap(lambda c, y: c.ratio(
                     "current assets − inventory", sub(c, "current_assets", "inventory", y),
                     "current liabilities", c.instant("current_liabilities", y)))),
            make("Cash ratio", "cash / current liabilities",
                 wrap(lambda c, y: c.ratio(
                     "cash", c.instant("cash", y),
                     "current liabilities", c.instant("current_liabilities", y)))),
        ],
        "leverage": [
            make("Debt / equity", "total debt / shareholders' equity",
                 wrap(lambda c, y: c.ratio(
                     "total debt", c.instant("total_debt", y),
                     "shareholders' equity", c.instant("total_equity", y)))),
            make("Debt / assets", "total debt / total assets",
                 wrap(lambda c, y: c.ratio(
                     "total debt", c.instant("total_debt", y),
                     "total assets", c.instant("total_assets", y)))),
            make("Interest coverage", "operating income / interest expense",
                 wrap(lambda c, y: c.ratio(
                     "operating income", c.flow("operating_income", y),
                     "interest expense", c.flow("interest_expense", y)))),
        ],
        "efficiency": [
            make("Inventory turnover", "COGS / average inventory",
                 wrap(lambda c, y: c.ratio(
                     "COGS", c.flow("cogs", y),
                     "average inventory", c.avg("inventory", y)))),
            make("Days inventory", "365 × average inventory / COGS",
                 wrap(lambda c, y: c.ratio(
                     "365 × average inventory",
                     None if c.avg("inventory", y) is None else 365 * c.avg("inventory", y),
                     "COGS", c.flow("cogs", y)))),
            make("Asset turnover", "revenue / average total assets",
                 wrap(lambda c, y: c.ratio(
                     "revenue", c.flow("revenue", y),
                     "average total assets", c.avg("total_assets", y)))),
            make("Receivables days", "365 × average receivables / revenue",
                 wrap(lambda c, y: c.ratio(
                     "365 × average receivables",
                     None if c.avg("receivables", y) is None else 365 * c.avg("receivables", y),
                     "revenue", c.flow("revenue", y)))),
        ],
        "profitability": [
            make("Gross margin", "gross profit / revenue",
                 wrap(lambda c, y: c.ratio(
                     "gross profit", c.flow("gross_profit", y),
                     "revenue", c.flow("revenue", y)))),
            make("Operating margin", "operating income / revenue",
                 wrap(lambda c, y: c.ratio(
                     "operating income", c.flow("operating_income", y),
                     "revenue", c.flow("revenue", y)))),
            make("Net margin", "net income / revenue",
                 wrap(lambda c, y: c.ratio(
                     "net income", c.flow("net_income", y),
                     "revenue", c.flow("revenue", y)))),
            make("Return on equity", "net income / average equity",
                 wrap(lambda c, y: c.ratio(
                     "net income", c.flow("net_income", y),
                     "average equity", c.avg("total_equity", y)))),
            make("Return on assets", "net income / average assets",
                 wrap(lambda c, y: c.ratio(
                     "net income", c.flow("net_income", y),
                     "average assets", c.avg("total_assets", y)))),
        ],
        "capital_allocation": [
            make("Free cash flow ($)", "operating cash flow − capex",
                 wrap(lambda c, y: c.diff(
                     "operating cash flow", c.flow("operating_cash_flow", y),
                     "capex", c.flow("capex", y)))),
            make("Dividend payout of FCF", "dividends / free cash flow",
                 wrap(lambda c, y: c.ratio(
                     "dividends", c.flow("dividends_paid", y),
                     "free cash flow", fcf(c, y)))),
            make("Shareholder return of OCF", "(dividends + buybacks) / operating cash flow",
                 wrap(lambda c, y: c.ratio(
                     "dividends + buybacks",
                     (c.flow("dividends_paid", y) or 0) + (c.flow("buybacks", y) or 0),
                     "operating cash flow", c.flow("operating_cash_flow", y)))),
            make("Reinvestment of OCF", "capex / operating cash flow",
                 wrap(lambda c, y: c.ratio(
                     "capex", c.flow("capex", y),
                     "operating cash flow", c.flow("operating_cash_flow", y)))),
        ],
    }
    report.summaries = {
        cat: _summarize(ratios, yrs) for cat, ratios in report.categories.items()
    }
    report.reportable_segments = _reportable_segments(facts)
    return report


# ---------------------------------------------------------------------------

def format_briefing(rep: RatioReport) -> str:
    """Render the report as the session's opening message. Deterministic text —
    exact numbers, no LLM. The chat exists to discuss these."""
    money = _MONEY
    lines = [
        f"Ratio overview — {rep.ticker} ({rep.company})",
        f"Fiscal years {rep.years[0]}–{rep.years[-1]}, computed from SEC XBRL filings.",
    ]
    if rep.reportable_segments:
        lines.append(
            f"Company-wide (consolidated) figures. {rep.ticker} reports "
            f"{rep.reportable_segments} operating segments; the SEC facts feed "
            "carries no per-segment breakdown, so these ratios are firm-level."
        )
    lines.append("")
    for cat, ratios in rep.categories.items():
        lines.append(f"■ {cat.replace('_', ' ').upper()}")
        summary = rep.summaries.get(cat)
        if summary:
            lines.append(f"  › {summary}")
        for r in ratios:
            if r.unavailable_reason:
                lines.append(f"  {r.name}: {r.unavailable_reason}")
                continue
            cells = []
            for y in rep.years:
                v = r.by_year.get(y)
                if v is None:
                    cells.append(f"{y}: —")
                elif r.name in money:
                    cells.append(f"{y}: {v / 1e6:,.0f}M")
                else:
                    cells.append(f"{y}: {v:,.2f}")
            lines.append(f"  {r.name}  [{r.formula}]")
            lines.append(f"    {'  '.join(cells)}")
        lines.append("")
    lines.append(
        "Ask about any of these — why a ratio moved, how it's computed, "
        "or what the filings say behind it."
    )
    return "\n".join(lines)
