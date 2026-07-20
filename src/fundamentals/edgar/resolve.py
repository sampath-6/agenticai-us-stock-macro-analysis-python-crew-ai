"""Resolve a user-typed company reference to a CIK.

Accepts a ticker ("PAG"), a name fragment ("penske automotive"), or a raw CIK.
Ambiguity is surfaced, never guessed at — picking the wrong issuer silently is
worse than asking.

Caveat worth knowing: company_tickers.json only covers issuers with a listed
ticker. Debt-only filers (no ticker) are absent from it entirely.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from .client import EdgarClient


@dataclass(frozen=True)
class Company:
    cik: int
    ticker: str
    name: str

    @property
    def slug(self) -> str:
        """Folder name: PAG_0001019849 — ticker for humans, CIK for uniqueness."""
        safe = re.sub(r"[^A-Za-z0-9]+", "-", self.ticker or self.name)[:24].strip("-")
        return f"{safe.upper()}_{self.cik:010d}"


class AmbiguousCompany(Exception):
    def __init__(self, query: str, matches: list[Company]) -> None:
        self.matches = matches
        listing = "; ".join(f"{m.ticker} ({m.name})" for m in matches[:8])
        super().__init__(
            f"{len(matches)} companies match {query!r}: {listing}. "
            f"Re-run with an exact ticker."
        )


class CompanyNotFound(Exception):
    pass


@lru_cache(maxsize=1)
def _index() -> list[Company]:
    with EdgarClient() as c:
        raw = c.company_tickers()
    return [
        Company(cik=int(v["cik_str"]), ticker=v["ticker"].upper(), name=v["title"])
        for v in raw.values()
    ]


def resolve(query: str) -> Company:
    q = query.strip()
    if not q:
        raise CompanyNotFound("empty company reference")

    companies = _index()

    # Raw CIK
    if q.isdigit():
        cik = int(q)
        for c in companies:
            if c.cik == cik:
                return c
        # A CIK not in the ticker map may still be a valid filer.
        with EdgarClient() as cl:
            sub = cl.submissions(cik)
        tickers = sub.get("tickers") or [""]
        return Company(cik=cik, ticker=tickers[0], name=sub.get("name", str(cik)))

    # Exact ticker — the unambiguous path
    for c in companies:
        if c.ticker == q.upper():
            return c

    # Name substring
    matches = [c for c in companies if q.lower() in c.name.lower()]
    if not matches:
        raise CompanyNotFound(
            f"No SEC filer with a listed ticker matches {query!r}. "
            f"Note: private or debt-only filers have no ticker and are not in this index."
        )
    if len(matches) > 1:
        exact = [c for c in matches if c.name.lower() == q.lower()]
        if len(exact) == 1:
            return exact[0]
        raise AmbiguousCompany(query, matches)
    return matches[0]
