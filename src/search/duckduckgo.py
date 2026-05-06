"""DuckDuckGo HTML search scraper.

Uses the static `html.duckduckgo.com` endpoint which does not require
JavaScript or an API key. Returns deduplicated SearchResult objects.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import parse_qs, unquote, urlparse

import httpx
from bs4 import BeautifulSoup

from config import CONFIG


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str
    source: str = "duckduckgo"


class DuckDuckGoSearch:
    BASE = "https://html.duckduckgo.com/html/"

    def __init__(self, timeout: float | None = None, user_agent: str | None = None) -> None:
        self.timeout = timeout or CONFIG.search.fetch_timeout
        self.user_agent = user_agent or CONFIG.search.user_agent

    def search(self, query: str, max_results: int | None = None) -> list[SearchResult]:
        max_results = max_results or CONFIG.search.max_results_per_query
        headers = {
            "User-Agent": self.user_agent,
            "Accept-Language": "ja,en;q=0.8",
        }
        try:
            with httpx.Client(
                timeout=self.timeout,
                headers=headers,
                follow_redirects=True,
            ) as client:
                resp = client.post(self.BASE, data={"q": query, "kl": "wt-wt"})
                # DDG returns 202 + an "anomaly" page when it suspects
                # automation. Detect that explicitly and bail so the
                # multi-backend wrapper can fall back to Bing.
                if resp.status_code == 202 or "anomaly" in resp.text[:5000].lower():
                    print(f"[search] DDG anomaly response for '{query}' — falling through")
                    return []
                resp.raise_for_status()
                html = resp.text
        except Exception as e:
            print(f"[search] DDG request failed for '{query}': {e}")
            return []

        return self._parse(html)[:max_results]

    @staticmethod
    def _parse(html: str) -> list[SearchResult]:
        soup = BeautifulSoup(html, "lxml")
        results: list[SearchResult] = []
        seen: set[str] = set()
        for res in soup.select("div.result"):
            # DDG marks ads with a separate "result--ad" class — skip them.
            klass = " ".join(res.get("class", []))
            if "result--ad" in klass or "result--no-result" in klass:
                continue
            a = res.select_one("a.result__a")
            snip = res.select_one(".result__snippet")
            if not a:
                continue
            raw_url = a.get("href", "")
            url = _unwrap_redirect(raw_url)
            if not url or url in seen:
                continue
            if _is_ad_url(url):
                continue
            seen.add(url)
            title = a.get_text(strip=True)
            snippet = snip.get_text(" ", strip=True) if snip else ""
            results.append(SearchResult(title=title, url=url, snippet=snippet))
        return results


_AD_HOSTS = {
    "duckduckgo.com",  # /y.js redirector for sponsored results
    "www.bing.com",    # bing aclick/aads
}
_AD_PATH_FRAGMENTS = ("/y.js", "/aclick", "/aads", "/aclk")


def _is_ad_url(url: str) -> bool:
    try:
        p = urlparse(url)
    except Exception:
        return False
    host = (p.hostname or "").lower()
    path = p.path or ""
    if host in _AD_HOSTS and any(frag in path for frag in _AD_PATH_FRAGMENTS):
        return True
    if any(frag in url for frag in _AD_PATH_FRAGMENTS):
        return True
    return False


def _unwrap_redirect(url: str) -> str:
    """DDG wraps results in /l/?uddg=<encoded> — unwrap to the real URL."""
    if not url:
        return ""
    if url.startswith("//"):
        url = "https:" + url
    parsed = urlparse(url)
    if parsed.netloc.endswith("duckduckgo.com") and parsed.path.startswith("/l/"):
        qs = parse_qs(parsed.query)
        target = qs.get("uddg", [None])[0]
        if target:
            return unquote(target)
    return url
