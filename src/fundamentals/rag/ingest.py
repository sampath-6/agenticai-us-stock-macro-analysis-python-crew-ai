"""Embed downloaded filing documents into Chroma.

Pipeline: filing .htm -> visible text -> paragraph-aware chunks -> Chroma with
metadata {cik, ticker, form, filing_date, accession, source}. Chunks carry
enough provenance that any retrieved passage can be cited back to its filing.

Financial statement tables are NOT specially parsed here — numbers come from
companyfacts.json via deterministic tools. This index exists for narrative:
MD&A, risk factors, footnote prose.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from bs4 import BeautifulSoup

from ..edgar.resolve import resolve
from .store import collection
from ..config import settings

CHUNK_CHARS = 4000  # ~1000 tokens
OVERLAP_CHARS = 400
MIN_CHUNK_CHARS = 200  # drop boilerplate scraps
ADD_BATCH = 500


@dataclass
class EmbedReport:
    company: str = ""
    files_embedded: int = 0
    files_skipped: int = 0
    chunks_added: int = 0
    chunks_total_in_collection: int = 0
    details: list[str] = field(default_factory=list)


def _html_to_text(path: Path) -> str:
    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="ignore"), "lxml")
    for tag in soup(["script", "style"]):
        tag.decompose()
    text = soup.get_text("\n")
    text = re.sub(r"[ \t\xa0]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _chunks(text: str) -> list[str]:
    """Split on paragraph boundaries, packing up to CHUNK_CHARS with overlap.

    Paragraph-aware so a risk factor isn't sliced mid-sentence into two
    incoherent fragments (DESIGN §7: chunking quality is retrieval quality).
    """
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    out: list[str] = []
    buf = ""
    for p in paras:
        if len(buf) + len(p) + 2 <= CHUNK_CHARS:
            buf = f"{buf}\n\n{p}" if buf else p
            continue
        # Flush what we have (keeping a tail as overlap), then take p into the
        # buffer unconditionally — a paragraph longer than a whole chunk gets
        # sliced below rather than lost. (Inline-XBRL filings often extract as
        # one enormous paragraph; the original code silently dropped those.)
        if buf:
            out.append(buf)
            buf = buf[-OVERLAP_CHARS:] if OVERLAP_CHARS else ""
        buf = f"{buf}\n\n{p}" if buf else p
        while len(buf) > CHUNK_CHARS:
            out.append(buf[:CHUNK_CHARS])
            buf = buf[CHUNK_CHARS - OVERLAP_CHARS:]
    if buf.strip():
        out.append(buf)
    return [c for c in out if len(c) >= MIN_CHUNK_CHARS]


def _parse_filename(name: str) -> tuple[str, str]:
    """'2024-02-16_0001019849-24-000033_pag-20231231.htm' -> (date, accession)."""
    m = re.match(r"(\d{4}-\d{2}-\d{2})_([\d-]+)_", name)
    return (m.group(1), m.group(2)) if m else ("", "")


def embed_company(query: str, *, forms: tuple[str, ...] = ("10-K",)) -> EmbedReport:
    """Embed a downloaded company's filings. Idempotent per file: already-
    embedded documents (matched by accession) are skipped, not re-embedded."""
    company = resolve(query)
    folder = settings.companies_dir / company.slug
    if not (folder / "filings").is_dir():
        raise FileNotFoundError(
            f"No downloaded filings at {folder}. Run download first."
        )

    coll = collection()
    rep = EmbedReport(company=f"{company.ticker} {company.name}")

    for form in forms:
        form_dir = folder / "filings" / form.replace("/", "-")
        if not form_dir.is_dir():
            continue
        for doc in sorted(form_dir.glob("*.htm")):
            filing_date, accession = _parse_filename(doc.name)
            existing = coll.get(where={"accession": accession}, limit=1)
            if existing["ids"]:
                rep.files_skipped += 1
                continue

            chunks = _chunks(_html_to_text(doc))
            ids = [f"{accession}:{i}" for i in range(len(chunks))]
            metas = [
                {
                    "cik": company.cik,
                    "ticker": company.ticker,
                    "form": form,
                    "filing_date": filing_date,
                    "accession": accession,
                    "source": doc.name,
                    "chunk": i,
                }
                for i in range(len(chunks))
            ]
            for lo in range(0, len(chunks), ADD_BATCH):
                hi = lo + ADD_BATCH
                coll.add(ids=ids[lo:hi], documents=chunks[lo:hi], metadatas=metas[lo:hi])
            rep.files_embedded += 1
            rep.chunks_added += len(chunks)
            rep.details.append(f"{form} {filing_date}: {len(chunks)} chunks")

    rep.chunks_total_in_collection = coll.count()
    (folder / "embed_report.json").write_text(
        json.dumps(rep.__dict__, indent=2), encoding="utf-8"
    )
    return rep
