"""Bing HTML search backend.

Used as a fallback when DuckDuckGo is rate-limiting / showing the
anomaly page. Visits the Bing front page first to acquire session
cookies, then issues a normal search request and parses
`li.b_algo h2 a` blocks.

Bing wraps URLs in a `/ck/a?...&u=a1<base64>&...` redirector — we
decode the base64 to recover the real target URL.
"""
from __future__ import annotations

import base64
from urllib.parse import parse_qs, urlparse

import httpx
from bs4 import BeautifulSoup

from config import CONFIG
from .duckduckgo import SearchResult


class BingSearch:
    URL = "https://www.bing.com/search"
    HOME = "https://www.bing.com/"

    def __init__(self, timeout: float | None = None, user_agent: str | None = None) -> None:
        self.timeout = timeout or CONFIG.search.fetch_timeout
        self.user_agent = user_agent or CONFIG.search.user_agent

    def search(self, query: str, max_results: int | None = None) -> list[SearchResult]:
        max_results = max_results or CONFIG.search.max_results_per_query
        headers = {
            "User-Agent": self.user_agent,
            "Accept-Language": "ja,en;q=0.8",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        }
        params = {"q": query, "mkt": "ja-JP", "cc": "jp"}
        try:
            with httpx.Client(timeout=self.timeout, headers=headers, follow_redirects=True) as c:
                c.get(self.HOME)
                resp = c.get(self.URL, params=params)
                resp.raise_for_status()
                html = resp.text
        except Exception as e:
            print(f"[search] Bing request failed for '{query}': {e}")
            return []

        results = self._parse(html)
        # Always filter out probably-zh pages — Bing tends to mix
        # zhihu/baidu results into Japanese search bingets.
        results = [r for r in results if not _is_likely_zh(r.title, r.snippet, r.url)]
        return results[:max_results]

    @staticmethod
    def _parse(html: str) -> list[SearchResult]:
        soup = BeautifulSoup(html, "lxml")
        out: list[SearchResult] = []
        seen: set[str] = set()
        for li in soup.select("li.b_algo"):
            a = li.select_one("h2 a")
            if not a:
                continue
            raw_href = a.get("href", "")
            url = _decode_bing_redirect(raw_href) or raw_href
            if not url or not url.startswith(("http://", "https://")) or url in seen:
                continue
            seen.add(url)
            title = a.get_text(strip=True)
            snip_el = li.select_one(".b_caption p, p")
            snippet = snip_el.get_text(" ", strip=True) if snip_el else ""
            out.append(SearchResult(title=title, url=url, snippet=snippet, source="bing"))
        return out


_KANA_RE_RANGE = ("ぁ", "ヿ")
# Distinctive Simplified Chinese characters that don't appear (or are
# extremely rare) in Japanese contexts.
_ZH_DISTINCTIVE = set(
    "评说让没让对从这从这们个吗呢你怎样啊吧呀什么"
    "现实经济级别难题马儿网络国际际东西网"
)
_ZH_HOSTS = (
    "zhihu.com", "baidu.com", "bilibili.com", "weibo.com",
    "csdn.net", "163.com", "qq.com", "sohu.com", "sina.com",
    "douban.com", "ifeng.com", "tencent.com", "cnki.net",
    "jianshu.com", "segmentfault.com",
)


def _has_kana(text: str) -> bool:
    return any(_KANA_RE_RANGE[0] <= c <= _KANA_RE_RANGE[1] for c in text)


def _is_likely_zh(title: str, snippet: str, url: str) -> bool:
    """Drop results that look like Simplified Chinese pages."""
    low = url.lower()
    if any(h in low for h in _ZH_HOSTS):
        return True
    # Locale path segment in the URL (e.g. /zh/, /zh-cn/, /cn/).
    if any(seg in low for seg in ("/zh/", "/zh-cn/", "/zh_cn/", "/zh-tw/", "/cn/")):
        return True
    blob = f"{title} {snippet}"
    if not blob.strip():
        return False
    han = sum(1 for c in blob if "一" <= c <= "鿿")
    kana = sum(1 for c in blob if _KANA_RE_RANGE[0] <= c <= _KANA_RE_RANGE[1])
    if han >= 5 and kana == 0:
        return True
    if any(c in _ZH_DISTINCTIVE for c in blob):
        return True
    return False


def _decode_bing_redirect(href: str) -> str | None:
    """Bing search results are wrapped in /ck/a?...&u=a1<base64>&..."""
    if "/ck/a" not in href:
        return None
    try:
        qs = parse_qs(urlparse(href).query)
        u = qs.get("u", [None])[0]
        if u and u.startswith("a1"):
            payload = u[2:]
            # Add padding for urlsafe_b64decode.
            payload += "=" * (-len(payload) % 4)
            decoded = base64.urlsafe_b64decode(payload).decode("utf-8", errors="replace")
            if decoded.startswith(("http://", "https://")):
                return decoded
    except Exception:
        return None
    return None
