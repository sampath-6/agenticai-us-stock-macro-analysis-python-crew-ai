"""Download a company's SEC filings into a per-company folder.

Layout produced:

    data/companies/PAG_0001019849/
        meta.json              <- resolved identity + what this run fetched
        companyfacts.json      <- all XBRL facts (the numbers)
        submissions.json       <- filing index
        filings/
            10-K/2024-02-14_0001019849-24-000012_pag-20231231.htm
            10-Q/...

Filings on EDGAR are immutable once filed, so re-running is cheap: existing
files are skipped, not refetched.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from ..config import settings
from .client import EdgarClient
from .resolve import Company, resolve

DEFAULT_FORMS = ("10-K", "10-Q")
DEFAULT_YEARS = 5


def default_since_year(years: int = DEFAULT_YEARS) -> int:
    return datetime.now(timezone.utc).year - years


@dataclass
class DownloadReport:
    company: str
    ticker: str
    cik: int
    folder: str
    sic: str = ""
    sic_description: str = ""
    fiscal_year_end: str = ""
    companyfacts_bytes: int = 0
    submissions_bytes: int = 0
    filings_downloaded: int = 0
    filings_skipped: int = 0
    bytes_downloaded: int = 0
    forms: dict[str, int] = field(default_factory=dict)
    earliest_filing: str = ""
    latest_filing: str = ""
    fetched_at: str = ""


def company_dir(c: Company) -> Path:
    return settings.companies_dir / c.slug


def download_company(
    query: str,
    *,
    forms: tuple[str, ...] = DEFAULT_FORMS,
    since_year: int | None = None,
    max_filings: int | None = None,
) -> DownloadReport:
    """Resolve `query`, then pull its SEC files into a dedicated folder.

    Defaults to the last 5 years of filings.
    """
    if since_year is None:
        since_year = default_since_year()
    company = resolve(query)
    dest = company_dir(company)
    (dest / "filings").mkdir(parents=True, exist_ok=True)

    rep = DownloadReport(
        company=company.name,
        ticker=company.ticker,
        cik=company.cik,
        folder=str(dest),
        fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )

    with EdgarClient() as client:
        # 1. Filing index
        subs = client.submissions(company.cik)
        sub_path = dest / "submissions.json"
        sub_path.write_text(json.dumps(subs, indent=1), encoding="utf-8")
        rep.submissions_bytes = sub_path.stat().st_size
        rep.sic = str(subs.get("sic") or "")
        rep.sic_description = subs.get("sicDescription") or ""
        rep.fiscal_year_end = subs.get("fiscalYearEnd") or ""

        # 2. The numbers
        facts = client.company_facts(company.cik)
        facts_path = dest / "companyfacts.json"
        facts_path.write_text(json.dumps(facts, indent=1), encoding="utf-8")
        rep.companyfacts_bytes = facts_path.stat().st_size

        # 3. Filing documents. `recent` holds ~1000 most recent; older filings
        #    live in additional shards listed under filings.files.
        index: list[dict] = []
        recent = subs["filings"]["recent"]
        index.extend(_rows(recent))
        for shard in subs["filings"].get("files", []):
            older = client.get_json(f"https://data.sec.gov/submissions/{shard['name']}")
            index.extend(_rows(older))

        wanted = [
            row
            for row in index
            if row["form"] in forms
            and row["filingDate"][:4].isdigit()
            and int(row["filingDate"][:4]) >= since_year
            and row["primaryDocument"]
        ]
        wanted.sort(key=lambda r: r["filingDate"], reverse=True)
        if max_filings:
            wanted = wanted[:max_filings]

        for row in wanted:
            form_dir = dest / "filings" / row["form"].replace("/", "-")
            fname = f"{row['filingDate']}_{row['accessionNumber']}_{row['primaryDocument']}"
            fname = fname.replace("/", "_")
            target = form_dir / fname
            existed = target.exists() and target.stat().st_size > 0
            url = client.filing_doc_url(
                company.cik, row["accessionNumber"], row["primaryDocument"]
            )
            size = client.download_to(url, target)
            if existed:
                rep.filings_skipped += 1
            else:
                rep.filings_downloaded += 1
                rep.bytes_downloaded += size
            rep.forms[row["form"]] = rep.forms.get(row["form"], 0) + 1

        if wanted:
            dates = [r["filingDate"] for r in wanted]
            rep.earliest_filing, rep.latest_filing = min(dates), max(dates)

    (dest / "meta.json").write_text(
        json.dumps(asdict(rep), indent=2), encoding="utf-8"
    )
    return rep


def _rows(block: dict) -> list[dict]:
    """submissions.json stores filings column-wise; transpose to rows."""
    cols = ("form", "filingDate", "accessionNumber", "primaryDocument")
    if not all(k in block for k in cols):
        return []
    return [dict(zip(cols, vals)) for vals in zip(*(block[c] for c in cols))]
