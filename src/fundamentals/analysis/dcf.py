"""Deterministic DCF engine — assumptions in, valuation out.

DESIGN §6 rules:
  - The sensitivity grid IS the primary output. A single DCF number is false
    precision; the honest answer is the range across WACC × terminal growth.
  - Every assumption is derived from filing history and reported alongside the
    result, or is an explicit input. WACC cannot come from EDGAR — it defaults
    to 10% and is labeled an assumption, not a derivation.
  - No LLM. Agents explain this output; they never produce it.

Model: project FCF as (revenue grown at historical CAGR) × (median historical
FCF margin), 5 explicit years, Gordon terminal value, discounted at WACC.
Equity value = EV − net debt; per share on diluted shares.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from statistics import median

from ..edgar.resolve import resolve
from ..tools.facts_tools import LINE_ITEMS, _annual_series, _facts_path

PROJECTION_YEARS = 5
WACC_GRID = (0.08, 0.09, 0.10, 0.11, 0.12)
GROWTH_GRID = (0.015, 0.02, 0.025, 0.03, 0.035)

# Scenario spread applied to the base (history-derived) projection inputs.
# Bear/Bull flex the two things a 5-year projection actually turns on — how
# fast revenue grows and what FCF margin it converts at — while WACC and
# terminal growth are held constant (the sensitivity grid flexes those).
SCENARIO_GROWTH_SPREAD = 0.03   # ±3 percentage points on revenue growth
SCENARIO_MARGIN_SPREAD = 0.15   # ±15% relative on FCF margin
GROWTH_CAP = 0.15


@dataclass
class DcfScenario:
    name: str  # "Bear" | "Base" | "Bull"
    revenue_growth: float
    fcf_margin: float
    projected_fcf: list[float] = field(default_factory=list)  # per projection year
    pv_fcf: list[float] = field(default_factory=list)         # PV of each year
    terminal_value: float = 0.0
    pv_terminal: float = 0.0
    enterprise_value: float = 0.0
    equity_value: float = 0.0
    value_per_share: float | None = None


@dataclass
class DcfResult:
    company: str
    ticker: str
    # derived-from-history assumptions
    revenue_cagr: float = 0.0
    revenue_cagr_capped: bool = False
    fcf_margin: float = 0.0
    latest_revenue: float = 0.0
    net_debt: float = 0.0
    shares_diluted: float = 0.0
    history_years: list[int] = field(default_factory=list)
    projection_years: list[int] = field(default_factory=list)
    # explicit assumptions
    wacc: float = 0.10
    terminal_growth: float = 0.025
    # outputs
    projected_fcf: list[float] = field(default_factory=list)
    enterprise_value: float = 0.0
    equity_value: float = 0.0
    value_per_share: float | None = None
    # three projection scenarios (bear/base/bull) — the "different projections"
    scenarios: list[DcfScenario] = field(default_factory=list)
    summary: str = ""
    # sensitivity: {wacc: {g: per_share_or_equity_value}}
    grid: dict[float, dict[float, float | None]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def _series(facts: dict, item: str) -> dict[int, float]:
    _, rows = _annual_series(facts, LINE_ITEMS[item])
    return {int(r["end"][:4]): float(r["val"]) for r in rows}


@dataclass
class _Projection:
    """Full workings of one projection — path, discounting, and the bridge."""
    path: list[float]
    pv_fcf: list[float]
    terminal: float
    pv_terminal: float
    ev: float
    equity: float
    per_share: float | None


def _project(revenue: float, growth: float, margin: float, wacc: float, g: float,
             net_debt: float, shares: float | None) -> _Projection:
    if wacc <= g:
        raise ValueError("WACC must exceed terminal growth")
    path, pv_fcf = [], []
    for t in range(1, PROJECTION_YEARS + 1):
        fcf_t = revenue * (1 + growth) ** t * margin
        path.append(fcf_t)
        pv_fcf.append(fcf_t / (1 + wacc) ** t)
    terminal = path[-1] * (1 + g) / (wacc - g)
    pv_terminal = terminal / (1 + wacc) ** PROJECTION_YEARS
    ev = sum(pv_fcf) + pv_terminal
    equity = ev - net_debt
    per_share = equity / shares if shares else None
    return _Projection(path, pv_fcf, terminal, pv_terminal, ev, equity, per_share)


def compute_dcf(query: str, years: int = 5, wacc: float = 0.10,
                terminal_growth: float = 0.025) -> DcfResult:
    company = resolve(query)
    facts = json.loads(_facts_path(company.slug).read_text(encoding="utf-8"))

    rev = _series(facts, "revenue")
    ocf = _series(facts, "operating_cash_flow")
    capex = _series(facts, "capex")
    debt = _series(facts, "total_debt")
    cash = _series(facts, "cash")
    shares = _series(facts, "shares_diluted")

    window = sorted(rev)[-years:]
    res = DcfResult(company=company.name, ticker=company.ticker,
                    wacc=wacc, terminal_growth=terminal_growth,
                    history_years=window)

    if len(window) < 3:
        res.notes.append("Insufficient revenue history for a DCF.")
        return res

    first, last = rev[window[0]], rev[window[-1]]
    cagr = (last / first) ** (1 / (len(window) - 1)) - 1
    if cagr > 0.15:
        res.notes.append(
            f"Historical CAGR {cagr:.1%} capped at 15% for projection — "
            f"extrapolating high growth for 5 more years is rarely defensible."
        )
        cagr, res.revenue_cagr_capped = 0.15, True
    res.revenue_cagr = round(cagr, 4)
    res.latest_revenue = last

    margins = [
        (ocf[y] - capex[y]) / rev[y]
        for y in window if y in ocf and y in capex and rev.get(y)
    ]
    if not margins:
        res.notes.append("FCF margin not derivable (missing OCF or capex).")
        return res
    res.fcf_margin = round(median(margins), 4)
    if res.fcf_margin <= 0:
        res.notes.append(
            "Median FCF margin is non-positive — a growth-based DCF is not "
            "meaningful; the grid is omitted rather than shown as noise."
        )
        return res

    latest_debt = debt.get(window[-1], 0.0)
    latest_cash = cash.get(window[-1], 0.0)
    res.net_debt = latest_debt - latest_cash
    res.shares_diluted = shares.get(window[-1], 0.0)
    if not res.shares_diluted:
        res.notes.append("Diluted share count unavailable — per-share omitted.")

    res.projection_years = [window[-1] + t for t in range(1, PROJECTION_YEARS + 1)]
    shares_or_none = res.shares_diluted or None

    base = _project(last, cagr, res.fcf_margin, wacc, terminal_growth,
                    res.net_debt, shares_or_none)
    res.enterprise_value, res.equity_value = round(base.ev), round(base.equity)
    res.value_per_share = round(base.per_share, 2) if base.per_share is not None else None
    res.projected_fcf = [round(f) for f in base.path]

    # Three projection scenarios: bear/base/bull flex revenue growth & FCF
    # margin around the history-derived base. The base scenario reproduces the
    # central case exactly.
    def _scenario(name: str, growth: float, margin: float) -> DcfScenario:
        p = _project(last, growth, margin, wacc, terminal_growth,
                     res.net_debt, shares_or_none)
        return DcfScenario(
            name=name, revenue_growth=round(growth, 4), fcf_margin=round(margin, 4),
            projected_fcf=[round(f) for f in p.path],
            pv_fcf=[round(f) for f in p.pv_fcf],
            terminal_value=round(p.terminal), pv_terminal=round(p.pv_terminal),
            enterprise_value=round(p.ev), equity_value=round(p.equity),
            value_per_share=round(p.per_share, 2) if p.per_share is not None else None,
        )

    bear_growth = max(0.0, cagr - SCENARIO_GROWTH_SPREAD)
    bull_growth = min(GROWTH_CAP, cagr + SCENARIO_GROWTH_SPREAD)
    res.scenarios = [
        _scenario("Bear", bear_growth, res.fcf_margin * (1 - SCENARIO_MARGIN_SPREAD)),
        _scenario("Base", cagr, res.fcf_margin),
        _scenario("Bull", bull_growth, res.fcf_margin * (1 + SCENARIO_MARGIN_SPREAD)),
    ]
    res.summary = _summarize(res)

    for w in WACC_GRID:
        res.grid[w] = {}
        for g in GROWTH_GRID:
            if w <= g:
                res.grid[w][g] = None
                continue
            p = _project(last, cagr, res.fcf_margin, w, g,
                         res.net_debt, shares_or_none)
            res.grid[w][g] = (
                round(p.per_share, 2) if p.per_share is not None else round(p.equity)
            )

    res.notes.append(
        "WACC is an assumption (default 10%), not derived from filings — "
        "beta and the equity risk premium are market data EDGAR does not carry."
    )
    return res


def _summarize(res: DcfResult) -> str:
    """Deterministic DCF-analyst read: base value, the bear–bull range, and the
    assumptions driving it. Describes only numbers the engine computed."""
    if not res.scenarios:
        return ""
    per_share = all(s.value_per_share is not None for s in res.scenarios)

    def val(s: DcfScenario) -> float:
        return s.value_per_share if per_share else s.equity_value  # type: ignore[return-value]

    def fmt(v: float) -> str:
        return f"${v:,.2f}/sh" if per_share else f"${v / 1e6:,.0f}M equity"

    base = next(s for s in res.scenarios if s.name == "Base")
    lo = min(res.scenarios, key=val)
    hi = max(res.scenarios, key=val)
    return (
        f"Base case {fmt(val(base))} on {base.revenue_growth:.1%} revenue growth "
        f"and a {base.fcf_margin:.1%} FCF margin. Across bear-to-bull projections "
        f"the range is {fmt(val(lo))} to {fmt(val(hi))}, holding WACC at "
        f"{res.wacc:.0%} and terminal growth at {res.terminal_growth:.1%} "
        "(the grid below flexes those two instead)."
    )


def format_briefing(res: DcfResult) -> str:
    """Session-opening DCF summary. Grid first — it is the honest answer."""
    L = [f"DCF valuation — {res.ticker} ({res.company})", ""]
    if not res.grid:
        L.append("A DCF could not be produced:")
        L += [f"  • {n}" for n in res.notes]
        return "\n".join(L)

    if res.summary:
        L += [res.summary, ""]

    per_share = res.value_per_share is not None
    if res.scenarios:
        py = res.projection_years
        L.append(f"Projection scenarios — FCF projected {py[0]}–{py[-1]}, "
                 "discounted to a valuation:")
        L.append(
            "  " + "".join(f"{s.name:>12}" for s in res.scenarios)
        )
        L.append("  growth  " + "".join(f"{s.revenue_growth:>11.1%} " for s in res.scenarios).rstrip())
        L.append("  margin  " + "".join(f"{s.fcf_margin:>11.1%} " for s in res.scenarios).rstrip())
        label = "value/sh" if per_share else "equity"
        def _sv(s: DcfScenario) -> str:
            if per_share:
                return f"{s.value_per_share:>11,.2f} "
            return f"{s.equity_value / 1e6:>10,.0f}M "
        L.append(f"  {label:<7} " + "".join(_sv(s) for s in res.scenarios).rstrip())
        L.append("")

    unit = "value per share" if res.value_per_share is not None else "equity value"
    L.append(f"Sensitivity grid ({unit}) — WACC (rows) × terminal growth (cols):")
    gs = list(GROWTH_GRID)
    L.append("        " + "  ".join(f"{g:>7.1%}" for g in gs))
    for w, row in res.grid.items():
        cells = "  ".join(
            f"{row[g]:>7,.2f}" if row[g] is not None else f"{'—':>7}" for g in gs
        )
        L.append(f"  {w:>5.1%} {cells}")
    L += [
        "",
        f"Central case (WACC {res.wacc:.0%}, terminal growth {res.terminal_growth:.1%}):",
        f"  Enterprise value : {res.enterprise_value / 1e6:,.0f}M",
        f"  − Net debt       : {res.net_debt / 1e6:,.0f}M",
        f"  = Equity value   : {res.equity_value / 1e6:,.0f}M",
    ]
    if res.value_per_share is not None:
        L.append(f"  Per diluted share: {res.value_per_share:,.2f}")
    L += [
        "",
        "Assumptions derived from filing history "
        f"(FY{res.history_years[0]}–FY{res.history_years[-1]}):",
        f"  Revenue growth   : {res.revenue_cagr:.1%}"
        + (" (capped)" if res.revenue_cagr_capped else ""),
        f"  FCF margin       : {res.fcf_margin:.1%} (median of OCF − capex over revenue)",
        f"  Latest revenue   : {res.latest_revenue / 1e6:,.0f}M",
    ]
    L += [f"  Note: {n}" for n in res.notes]
    L += [
        "",
        "The grid is the answer — a single DCF number is false precision. "
        "Ask to change any assumption and I'll explain what moves.",
    ]
    return "\n".join(L)
