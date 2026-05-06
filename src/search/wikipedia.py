"""Wikipedia search backend (Japanese + English fallback).

Wikipedia provides a public, no-key API that doesn't bot-block scraping
clients, so it makes a reliable supplemental source — especially for
factual/definitional queries. Multilingual search is achieved by trying
ja.wikipedia.org first, then en.wikipedia.org if no hits are found.
"""
from __future__ import annotations

import httpx

from config import CONFIG
from .duckduckgo import SearchResult


_API = "https://{lang}.wikipedia.org/w/api.php"


class WikipediaSearch:
    def __init__(self, timeout: float | None = None) -> None:
        self.timeout = timeout or CONFIG.search.fetch_timeout

    def search(self, query: str, max_results: int | None = None) -> list[SearchResult]:
        max_results = max_results or CONFIG.search.max_results_per_query
        headers = {"User-Agent": "LocalAgenticSearch/0.1 (educational; +https://localhost)"}

        # We try several query forms so a phrasing like
        # "日本のプロ野球球団は" can still find the canonical article
        # 「日本のプロ野球」.
        candidates = [query]
        bare = query.rstrip("？?。は をがでに ").strip()
        if bare and bare != query:
            candidates.append(bare)
        # If the query is a kana-rich Japanese phrase, also try the
        # head-noun chunk (drop trailing が/は/を/...).
        head = bare.split()[0] if bare else ""
        if head and head not in candidates:
            candidates.append(head)

        for lang in ("ja", "en"):
            url = _API.format(lang=lang)
            for q in candidates:
                try:
                    with httpx.Client(timeout=self.timeout, headers=headers, follow_redirects=True) as c:
                        r = c.get(url, params={
                            "action": "query",
                            "list": "search",
                            "srsearch": q,
                            "format": "json",
                            "srlimit": max_results,
                            "utf8": 1,
                        })
                        r.raise_for_status()
                        j = r.json()
                except Exception as e:
                    print(f"[search] wikipedia ({lang}) failed for '{q}': {e}")
                    continue

                hits = j.get("query", {}).get("search", [])
                if not hits:
                    continue
                return [
                    SearchResult(
                        title=h["title"],
                        url=f"https://{lang}.wikipedia.org/wiki/{h['title'].replace(' ', '_')}",
                        snippet=_strip_tags(h.get("snippet", "")),
                        source=f"wikipedia-{lang}",
                    )
                    for h in hits[:max_results]
                ]
        return []


def _strip_tags(html: str) -> str:
    import re
    return re.sub(r"<[^>]+>", "", html or "").strip()
