"""Search backend with automatic fallback chain.

We try DuckDuckGo first (fast, comprehensive). If DDG returns the
"anomaly" page or empty results, we transparently fall back to Bing,
then optionally Wikipedia. The orchestrator only sees a unified
`search()` returning the same SearchResult shape regardless of backend.
"""
from __future__ import annotations

import threading
import time

from .bing import BingSearch
from .duckduckgo import DuckDuckGoSearch, SearchResult
from .wikipedia import WikipediaSearch
from .yahoo import YahooJapanSearch


class MultiBackendSearch:
    def __init__(self) -> None:
        self.ddg = DuckDuckGoSearch()
        self.bing = BingSearch()
        self.yahoo = YahooJapanSearch()
        self.wiki = WikipediaSearch()
        # Adaptive: a backend that fails twice in a row gets demoted.
        self._strikes: dict[str, int] = {"ddg": 0, "bing": 0, "yahoo": 0}
        # Per-backend last-request timestamp for in-process throttling.
        self._last_call: dict[str, float] = {}
        self._call_lock = threading.Lock()
        # Tiny in-memory cache so a re-asked question doesn't hammer
        # the same endpoint twice. TTL is short — we just want to ride
        # out an immediate retry.
        self._cache: dict[tuple[str, str, int], tuple[float, list[SearchResult]]] = {}
        self._cache_ttl = 600  # seconds

    _MIN_GAP = {"ddg": 2.0, "bing": 0.4, "yahoo": 1.5, "wiki": 0.2}

    def _throttle(self, name: str) -> None:
        gap = self._MIN_GAP.get(name, 0.0)
        with self._call_lock:
            last = self._last_call.get(name, 0.0)
            now = time.time()
            wait = (last + gap) - now
            if wait > 0:
                time.sleep(wait)
            self._last_call[name] = time.time()

    def _cache_get(self, key) -> list[SearchResult] | None:
        v = self._cache.get(key)
        if not v:
            return None
        ts, res = v
        if time.time() - ts > self._cache_ttl:
            self._cache.pop(key, None)
            return None
        return res

    def _cache_put(self, key, res: list[SearchResult]) -> None:
        self._cache[key] = (time.time(), res)

    def search(self, query: str, max_results: int | None = None) -> list[SearchResult]:
        """Adaptive multi-backend search.

        Order:
          1. Yahoo Japan if the query has any Japanese characters
             (their crawler indexes jp domains best, no bot blocking).
          2. DuckDuckGo (great for English / general).
          3. Bing as another fallback.
          4. Wikipedia API as supplement when results are sparse.
        """
        order: list[tuple[str, object]] = []
        if _has_japanese(query):
            order.append(("yahoo", self.yahoo))
        order.append(("ddg", self.ddg))
        order.append(("bing", self.bing))
        if not _has_japanese(query):
            # For English queries Yahoo Japan rarely helps but is okay
            # as a last fallback before Wikipedia.
            order.append(("yahoo", self.yahoo))

        # Demote backends that have been failing recently this session.
        order.sort(key=lambda x: self._strikes.get(x[0], 0))

        merged: list[SearchResult] = []
        seen_urls: set[str] = set()

        def _add(res: list[SearchResult]) -> None:
            for r in res:
                if r.url in seen_urls:
                    continue
                seen_urls.add(r.url)
                merged.append(r)

        for name, backend in order:
            cache_key = (name, query, max_results or 0)
            cached = self._cache_get(cache_key)
            if cached is not None:
                _add(cached)
                if len(merged) >= (max_results or 8) // 2:
                    break
                continue
            self._throttle(name)
            try:
                results = backend.search(query, max_results=max_results)
            except Exception as e:
                print(f"[search] {name} threw: {e}")
                results = []
            self._cache_put(cache_key, results)
            if results:
                _add(results)
                self._strikes[name] = 0
                if len(merged) >= (max_results or 8) // 2:
                    break
            else:
                self._strikes[name] = self._strikes.get(name, 0) + 1

        # Always supplement with Wikipedia. We prepend wiki hits ONLY
        # when the article title closely matches the query (e.g. the
        # canonical 「日本のプロ野球」 article); otherwise append, so
        # near-misses (FastCGI when user asked for FastAPI) don't push
        # better results down.
        try:
            wiki_res = self.wiki.search(query, max_results=max_results)
        except Exception as e:
            print(f"[search] wikipedia threw: {e}")
            wiki_res = []

        bare_topic = query.rstrip("？?。は をがでに ").strip().lower()
        relevant_wiki: list[SearchResult] = []
        less_relevant_wiki: list[SearchResult] = []
        for r in wiki_res:
            if r.url in seen_urls:
                continue
            seen_urls.add(r.url)
            t = r.title.lower()
            if bare_topic and (bare_topic in t or t in bare_topic):
                relevant_wiki.append(r)
            else:
                less_relevant_wiki.append(r)

        merged = relevant_wiki + merged + less_relevant_wiki
        return merged


def _has_japanese(text: str) -> bool:
    return any(("ぁ" <= c <= "ヿ") or ("一" <= c <= "鿿") for c in text)

    def _order(self) -> list[tuple[str, object]]:
        """Adaptive priority: a backend that has failed repeatedly
        moves to the back of the queue for this session."""
        if self._ddg_strikes >= 2 and self._bing_strikes < 2:
            return [("bing", self.bing), ("ddg", self.ddg), ("wiki", self.wiki)]
        if self._bing_strikes >= 2 and self._ddg_strikes < 2:
            return [("ddg", self.ddg), ("bing", self.bing), ("wiki", self.wiki)]
        return [("ddg", self.ddg), ("bing", self.bing), ("wiki", self.wiki)]
