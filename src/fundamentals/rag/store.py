"""Chroma vector store — embedded mode, one collection for filing narrative.

PersistentClient keeps everything under data/chroma/ as local files; no server
process. Embeddings use Chroma's bundled local model (all-MiniLM-L6-v2 via
onnxruntime) — free, offline after the first model download, no API key.

Only narrative text belongs here. The numbers live in companyfacts.json /
DuckDB and are served by deterministic tools — never embedded (see DESIGN §7).
"""

from __future__ import annotations

from functools import lru_cache

import chromadb

from ..config import settings

COLLECTION = "filing_narrative"


@lru_cache(maxsize=1)
def client() -> chromadb.ClientAPI:
    settings.chroma_path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(settings.chroma_path))


def collection() -> chromadb.Collection:
    # cosine space suits normalized sentence embeddings better than the
    # default l2
    return client().get_or_create_collection(
        COLLECTION, metadata={"hnsw:space": "cosine"}
    )


def search(
    query: str,
    *,
    cik: int | None = None,
    form: str | None = None,
    n_results: int = 6,
) -> list[dict]:
    """Query the narrative index, pre-filtered by company/form via metadata.

    Filtering BEFORE similarity search matters: without it, FY2019 text from
    another company can outrank the passage you actually want.
    """
    clauses = []
    if cik is not None:
        clauses.append({"cik": cik})
    if form is not None:
        clauses.append({"form": form})
    where = clauses[0] if len(clauses) == 1 else ({"$and": clauses} if clauses else None)

    res = collection().query(
        query_texts=[query], n_results=n_results, where=where
    )
    out = []
    for i in range(len(res["ids"][0])):
        out.append(
            {
                "text": res["documents"][0][i],
                "distance": res["distances"][0][i],
                **res["metadatas"][0][i],
            }
        )
    return out
