"""CLI for driving ingestion without the agent layer.

    python -m src.fundamentals.cli resolve  "penske automotive"
    python -m src.fundamentals.cli download PAG
    python -m src.fundamentals.cli download PAG --since 2015 --forms 10-K
"""

from __future__ import annotations

import argparse
import sys

from .edgar.download import DEFAULT_YEARS, default_since_year, download_company
from .edgar.resolve import AmbiguousCompany, CompanyNotFound, resolve


def main(argv: list[str] | None = None) -> int:
    # Filing text contains characters (zero-width spaces etc.) that Windows'
    # cp1252 console can't encode; don't let printing a result crash the CLI.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    p = argparse.ArgumentParser(prog="fundamentals")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("resolve", help="Resolve a company reference to a CIK")
    r.add_argument("company")

    d = sub.add_parser("download", help="Download SEC filings into a company folder")
    d.add_argument("company")
    d.add_argument(
        "--years", type=int, default=DEFAULT_YEARS, help="how many years back (default 5)"
    )
    d.add_argument("--since", type=int, default=None, help="explicit earliest filing year")
    d.add_argument("--forms", default="10-K,10-Q", help="comma-separated form types")
    d.add_argument("--max", type=int, default=None, help="cap number of filings")

    e = sub.add_parser("embed", help="Index downloaded filings into Chroma")
    e.add_argument("company")
    e.add_argument("--forms", default="10-K", help="form types to index (default 10-K)")

    q = sub.add_parser("ask", help="Ask the agent crews a question (needs ANTHROPIC_API_KEY)")
    q.add_argument("company")
    q.add_argument("question")

    s = sub.add_parser("search", help="Raw semantic search over indexed filings (no LLM)")
    s.add_argument("company")
    s.add_argument("query")
    s.add_argument("--k", type=int, default=4)

    a = p.parse_args(argv)

    try:
        if a.cmd == "resolve":
            c = resolve(a.company)
            print(f"{c.ticker:8} CIK {c.cik:010d}  {c.name}")
            print(f"folder: {c.slug}")
            return 0

        if a.cmd == "embed":
            from .rag.ingest import embed_company

            forms = tuple(f.strip().upper() for f in a.forms.split(",") if f.strip())
            rep = embed_company(a.company, forms=forms)
            print(f"{rep.company}")
            print(f"  files embedded : {rep.files_embedded} (skipped {rep.files_skipped})")
            print(f"  chunks added   : {rep.chunks_added}")
            print(f"  index total    : {rep.chunks_total_in_collection} chunks")
            for line in rep.details:
                print(f"    {line}")
            return 0

        if a.cmd == "search":
            from .edgar.resolve import resolve as _resolve
            from .rag.store import search as _search

            c = _resolve(a.company)
            for h in _search(a.query, cik=c.cik, n_results=a.k):
                print(f"--- {h['form']} filed {h['filing_date']}  "
                      f"(relevance {1 - h['distance']:.3f})")
                print(h["text"][:400].replace("\n", " "), "...\n")
            return 0

        if a.cmd == "ask":
            from .agents.flow import ask

            state = ask(a.company, a.question)
            print(f"\n[route: {state.route}]\n")
            print(state.answer)
            return 0

        forms = tuple(f.strip().upper() for f in a.forms.split(",") if f.strip())
        since = a.since if a.since is not None else default_since_year(a.years)
        print(f"Resolving {a.company!r} ... (filings from {since})")
        rep = download_company(
            a.company, forms=forms, since_year=since, max_filings=a.max
        )
        print(f"\n{rep.ticker} — {rep.company}")
        print(f"  CIK            {rep.cik:010d}")
        print(f"  SIC            {rep.sic} ({rep.sic_description})")
        print(f"  Fiscal yr end  {rep.fiscal_year_end}")
        print(f"  Folder         {rep.folder}")
        print(f"  companyfacts   {rep.companyfacts_bytes:,} bytes")
        print(f"  submissions    {rep.submissions_bytes:,} bytes")
        print(f"  Filings        {rep.filings_downloaded} new, {rep.filings_skipped} cached")
        for form, n in sorted(rep.forms.items()):
            print(f"     {form:6} {n}")
        print(f"  Range          {rep.earliest_filing} -> {rep.latest_filing}")
        print(f"  Downloaded     {rep.bytes_downloaded / 1e6:.1f} MB")
        return 0

    except (AmbiguousCompany, CompanyNotFound) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
