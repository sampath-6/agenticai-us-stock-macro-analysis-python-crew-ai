"""Rate-limited SEC EDGAR HTTP client.

Two SEC rules are non-negotiable and both are enforced here rather than at
call sites, so there is exactly one place to get them right:

  1. Every request carries a User-Agent with a real contact email. Without one
     SEC returns 403 (verified).
  2. No more than 10 requests/second. Exceeding it gets the IP blocked.

The client knows nothing about finance — it fetches bytes.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from pathlib import Path

import httpx

from ..config import settings

DATA = "https://data.sec.gov"
WWW = "https://www.sec.gov"

MAX_REQUESTS_PER_SEC = 8  # SEC allows 10; leave headroom.


class _RateLimiter:
    """Sliding-window limiter, shared across threads."""

    def __init__(self, max_per_sec: int) -> None:
        self._max = max_per_sec
        self._times: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        with self._lock:
            now = time.monotonic()
            while self._times and now - self._times[0] > 1.0:
                self._times.popleft()
            if len(self._times) >= self._max:
                sleep_for = 1.0 - (now - self._times[0])
                if sleep_for > 0:
                    time.sleep(sleep_for)
                now = time.monotonic()
                while self._times and now - self._times[0] > 1.0:
                    self._times.popleft()
            self._times.append(time.monotonic())


_limiter = _RateLimiter(MAX_REQUESTS_PER_SEC)


class EdgarClient:
    def __init__(self) -> None:
        settings.require("edgar_user_agent")
        self._c = httpx.Client(
            timeout=60,
            follow_redirects=True,
            headers={
                "User-Agent": settings.edgar_user_agent,
                "Accept-Encoding": "gzip, deflate",
            },
        )

    def get(self, url: str, *, retries: int = 3) -> httpx.Response:
        last: Exception | None = None
        for attempt in range(retries):
            _limiter.acquire()
            try:
                r = self._c.get(url)
                if r.status_code == 429:
                    time.sleep(2 ** attempt)
                    continue
                r.raise_for_status()
                return r
            except (httpx.HTTPError, httpx.TransportError) as e:
                last = e
                time.sleep(2 ** attempt)
        raise RuntimeError(f"EDGAR GET failed after {retries} tries: {url}") from last

    def get_json(self, url: str) -> dict:
        return self.get(url).json()

    def download_to(self, url: str, dest: Path) -> int:
        """Fetch url to dest. Skips if already present (EDGAR filings are immutable)."""
        if dest.exists() and dest.stat().st_size > 0:
            return dest.stat().st_size
        r = self.get(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(r.content)
        return len(r.content)

    # --- endpoints -----------------------------------------------------------

    def company_tickers(self) -> dict:
        return self.get_json(f"{WWW}/files/company_tickers.json")

    def submissions(self, cik: int) -> dict:
        return self.get_json(f"{DATA}/submissions/CIK{cik:010d}.json")

    def company_facts(self, cik: int) -> dict:
        return self.get_json(f"{DATA}/api/xbrl/companyfacts/CIK{cik:010d}.json")

    @staticmethod
    def filing_doc_url(cik: int, accession: str, document: str) -> str:
        # Archives uses the UNPADDED cik and the accession with dashes stripped.
        return f"{WWW}/Archives/edgar/data/{cik}/{accession.replace('-', '')}/{document}"

    def close(self) -> None:
        self._c.close()

    def __enter__(self) -> "EdgarClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
