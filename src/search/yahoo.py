"""Yahoo Japan search backend.

Yahoo Japan has its own crawler with strong coverage of jp domains and
isn't currently bot-blocking simple GET requests with a normal UA. We
prefer it for Japanese-flavored queries.
"""
from __future__ import annotations

import re
from urllib.parse import parse_qs, unquote, urlparse

import httpx
from bs4 import BeautifulSoup

from config import CONFIG
from .duckduckgo import SearchResult


class YahooJapanSearch:
    URL = "https://search.yahoo.co.jp/search"

    def __init__(self, timeout: float | None = None, user_agent: str | None = None) -> None:
        self.timeout = timeout or CONFIG.search.fetch_timeout
        self.user_agent = user_agent or CONFIG.search.user_agent

    def search(self, query: str, max_results: int | None = None) -> list[SearchResult]:
        max_results = max_results or CONFIG.search.max_results_per_query
        headers = {
            "User-Agent": self.user_agent,
            "Accept-Language": "ja,en;q=0.8",
            "Accept": "text/html,application/xhtml+xml",
        }
        try:
            with httpx.Client(timeout=self.timeout, headers=headers, follow_redirects=True) as c:
                r = c.get(self.URL, params={"p": query, "ei": "UTF-8"})
                if r.status_code == 429:
                    print(f"[search] Yahoo!Japan rate-limited (429) for '{query}'")
                    return []
                r.raise_for_status()
                html = r.text
        except Exception as e:
            print(f"[search] Yahoo!Japan failed for '{query}': {e}")
            return []

        return self._parse(html)[:max_results]

    @staticmethod
    def _parse(html: str) -> list[SearchResult]:
        soup = BeautifulSoup(html, "lxml")
        results: list[SearchResult] = []
        seen: set[str] = set()
        # Yahoo wraps each organic result in div.Algo. The headline link
        # is the first <a> with an http(s) href.
        for blk in soup.select("div.Algo, div.sw-Card"):
            a = blk.find("a", href=re.compile(r"^https?://"))
            if not a:
                continue
            url = _unwrap_yahoo(a.get("href", ""))
            if not url or url in seen:
                continue
            if "search.yahoo.co.jp" in url:
                continue
            seen.add(url)
            title = a.get_text(" ", strip=True)
            # Yahoo's title sometimes includes the host slammed onto the
            # title — trim by stripping after the first https:/ marker.
            title = re.sub(r"\s*https?:/.*$", "", title).strip()
            # Pull a snippet: usually the next <p> or .sw-Card__summary.
            snip_el = blk.select_one("p, .sw-Card__summary, .sw-Card__body")
            snippet = snip_el.get_text(" ", strip=True) if snip_el else ""
            results.append(SearchResult(
                title=title[:140] or url, url=url, snippet=snippet, source="yahoo-jp"
            ))
        return results


def _unwrap_yahoo(href: str) -> str:
    """Yahoo sometimes wraps in /r/...?u=<encoded>; otherwise the href
    is the raw target."""
    try:
        p = urlparse(href)
    except Exception:
        return href
    if "yahoo.co.jp" in (p.hostname or "") and p.path.startswith("/r/"):
        qs = parse_qs(p.query)
        u = qs.get("u", [None])[0] or qs.get("RU", [None])[0]
        if u:
            return unquote(u)
    return href
