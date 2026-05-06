"""Concurrent page fetcher with timeouts and basic safety.

Uses httpx with a per-request timeout. URLs pointing to non-HTTP(S)
schemes or to local addresses are rejected to avoid SSRF.
"""
from __future__ import annotations

import ipaddress
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx

from config import CONFIG


@dataclass
class FetchedPage:
    url: str
    status: int
    html: str
    error: str | None = None


def _is_safe_url(url: str) -> bool:
    try:
        p = urlparse(url)
    except Exception:
        return False
    if p.scheme not in ("http", "https"):
        return False
    host = p.hostname or ""
    if not host:
        return False
    # Block obvious local / metadata addresses without doing DNS.
    if host in ("localhost", "metadata.google.internal"):
        return False
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            return False
    except ValueError:
        pass
    return True


class PageFetcher:
    def __init__(self, max_workers: int | None = None, timeout: float | None = None) -> None:
        self.max_workers = max_workers or CONFIG.search.max_workers
        self.timeout = timeout or CONFIG.search.fetch_timeout

    def fetch_many(self, urls: list[str]) -> list[FetchedPage]:
        urls = [u for u in urls if _is_safe_url(u)]
        if not urls:
            return []
        results: list[FetchedPage] = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            futures = {ex.submit(self._fetch_one, u): u for u in urls}
            for fut in as_completed(futures):
                results.append(fut.result())
        return results

    def _fetch_one(self, url: str) -> FetchedPage:
        headers = {
            "User-Agent": CONFIG.search.user_agent,
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": "ja,en;q=0.8",
        }
        try:
            with httpx.Client(timeout=self.timeout, headers=headers, follow_redirects=True) as client:
                resp = client.get(url)
                ctype = resp.headers.get("content-type", "")
                if "html" not in ctype and "text" not in ctype:
                    return FetchedPage(url=url, status=resp.status_code, html="", error=f"non-text: {ctype}")
                return FetchedPage(url=url, status=resp.status_code, html=resp.text)
        except Exception as e:
            return FetchedPage(url=url, status=0, html="", error=str(e))
