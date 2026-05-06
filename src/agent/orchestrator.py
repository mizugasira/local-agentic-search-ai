"""Multithreaded Agentic Search orchestrator.

Pipeline (Just-in-time):
  1. Plan sub-queries from the user question.
  2. Concurrently execute each sub-query against DuckDuckGo.
  3. Concurrently fetch the top pages (worker pool).
  4. Extract main text from each page.
  5. Cross-verify findings across sources.
  6. Build a context-grounded prompt and stream the model output.

The orchestrator emits structured `AgentEvent`s so the server (and UI)
can render every step transparently.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from typing import Iterator

from config import CONFIG
from src.model.inference import InferenceEngine
from src.search.duckduckgo import SearchResult
from src.search.extractor import extract_main_text
from src.search.fetcher import FetchedPage, PageFetcher
from src.search.multi_backend import MultiBackendSearch

from .planner import SubQuery, plan_subqueries
from .synthesizer import synthesize
from .verifier import Finding, verify_findings


@dataclass
class AgentEvent:
    type: str
    data: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"type": self.type, "data": self.data}


@dataclass
class _Source:
    id: int
    url: str
    title: str
    snippet: str
    content: str = ""
    fetched: bool = False
    error: str | None = None
    query: str = ""

    def to_public(self) -> dict:
        return {
            "id": self.id,
            "url": self.url,
            "title": self.title,
            "snippet": self.snippet,
            "fetched": self.fetched,
            "error": self.error,
            "query": self.query,
            "content_preview": (self.content[:240] + "...") if len(self.content) > 240 else self.content,
        }


class AgentOrchestrator:
    def __init__(self, engine: InferenceEngine | None = None) -> None:
        self.engine = engine or InferenceEngine()
        self.search = MultiBackendSearch()
        self.fetcher = PageFetcher()
        self.cfg_a = CONFIG.agent
        self.cfg_s = CONFIG.search

    # ------------------------------------------------------------------
    def run(self, question: str) -> Iterator[AgentEvent]:
        t0 = time.time()
        yield AgentEvent("status", {"phase": "plan", "message": "クエリを計画中..."})

        plan = plan_subqueries(question, max_subqueries=self.cfg_a.max_subqueries)
        yield AgentEvent(
            "plan",
            {"subqueries": [{"text": p.text, "rationale": p.rationale} for p in plan]},
        )

        # 1. Concurrent search across sub-queries.
        yield AgentEvent("status", {"phase": "search", "message": f"{len(plan)}件のクエリを並列検索..."})
        results_per_query = self._search_concurrent(plan)

        # Flatten into deduplicated sources.
        sources: list[_Source] = []
        seen_urls: set[str] = set()
        next_id = 1
        for sub, results in results_per_query:
            for r in results:
                if r.url in seen_urls:
                    continue
                seen_urls.add(r.url)
                sources.append(
                    _Source(
                        id=next_id,
                        url=r.url,
                        title=r.title,
                        snippet=r.snippet,
                        query=sub.text,
                    )
                )
                next_id += 1

        if not sources:
            yield AgentEvent("error", {
                "message": (
                    "検索結果を取得できませんでした。"
                    "DuckDuckGo / Bing / Wikipedia いずれもブロックまたは結果ゼロでした。"
                    "数十秒〜数分待ってから再試行するか、別のキーワードでお試しください。"
                )
            })
            return

        # Cap how many pages we will actually fetch.
        sources = sources[: max(self.cfg_s.max_pages_to_fetch, 3) * len(plan)]
        yield AgentEvent(
            "sources",
            {"sources": [s.to_public() for s in sources]},
        )

        # 2. Concurrent fetch + extract.
        yield AgentEvent("status", {"phase": "fetch", "message": f"{len(sources)}ページを並列取得・解析..."})
        self._fetch_and_extract(sources)
        yield AgentEvent(
            "sources_updated",
            {"sources": [s.to_public() for s in sources]},
        )

        fetched = [s for s in sources if s.fetched and s.content]
        if not fetched:
            yield AgentEvent("error", {"message": "ページ本文を取得できませんでした。"})
            return

        # 3. Cross-source verification.
        yield AgentEvent("status", {"phase": "verify", "message": "情報源間の整合性を検証..."})
        findings = verify_findings(
            question,
            [(s.id, s.url, s.content) for s in fetched],
            min_consensus=self.cfg_a.min_consensus_sources,
        )
        yield AgentEvent(
            "findings",
            {"findings": [asdict(f) for f in findings]},
        )

        # 4. Synthesize answer.
        yield AgentEvent("status", {"phase": "synthesize", "message": "回答を生成中..."})
        if self.engine.is_loaded:
            prompt = self._build_prompt(question, fetched, findings)
            for chunk in self.engine.stream_generate(
                prompt,
                max_new_tokens=self.cfg_a.answer_max_tokens,
            ):
                yield AgentEvent("token", {"text": chunk})
        else:
            # Untrained model -> use the deterministic extractive synthesizer.
            answer = synthesize(
                question,
                [(s.id, s.url, s.content) for s in fetched],
                snippets=[(s.id, s.snippet) for s in sources if s.snippet],
                findings=[asdict(f) for f in findings],
                source_meta=[
                    {
                        **s.to_public(),
                        "content": s.content,  # full extracted content for ideation
                    }
                    for s in sources
                ],
            )
            # Stream a chunk at a time so the UI reveals it progressively.
            chunk_size = 24
            for i in range(0, len(answer), chunk_size):
                yield AgentEvent("token", {"text": answer[i : i + chunk_size]})

        yield AgentEvent(
            "done",
            {
                "elapsed_sec": round(time.time() - t0, 2),
                "model_loaded": self.engine.is_loaded,
            },
        )

    # ------------------------------------------------------------------
    def _search_concurrent(
        self, plan: list[SubQuery]
    ) -> list[tuple[SubQuery, list[SearchResult]]]:
        out: list[tuple[SubQuery, list[SearchResult]]] = []
        with ThreadPoolExecutor(max_workers=min(len(plan), self.cfg_s.max_workers)) as ex:
            futs = {ex.submit(self.search.search, p.text): p for p in plan}
            for fut in as_completed(futs):
                p = futs[fut]
                try:
                    out.append((p, fut.result()))
                except Exception as e:
                    print(f"[agent] search failed for {p.text!r}: {e}")
                    out.append((p, []))
        return out

    def _fetch_and_extract(self, sources: list[_Source]) -> None:
        url_to_source = {s.url: s for s in sources}
        pages = self.fetcher.fetch_many(list(url_to_source.keys()))
        for page in pages:
            s = url_to_source.get(page.url)
            if s is None:
                continue
            if page.error or not page.html:
                s.error = page.error or f"status {page.status}"
                continue
            s.content = extract_main_text(page.html, max_chars=self.cfg_s.max_content_chars)
            s.fetched = bool(s.content)
            if not s.fetched:
                s.error = "no extractable content"

    def _build_prompt(
        self,
        question: str,
        sources: list[_Source],
        findings: list[Finding],
    ) -> str:
        parts: list[str] = []
        parts.append(
            "あなたは検索結果を根拠に正確な日本語で回答するアシスタントです。"
            "推測ではなく出典に基づいて答え、必要に応じて [出典 #ID] の形で根拠を明示してください。\n"
        )
        parts.append("CONTEXT:")
        for s in sources[: self.cfg_s.max_pages_to_fetch]:
            parts.append(f"[SOURCE {s.id}] {s.title}  ({s.url})")
            parts.append(s.content)
            parts.append("")

        if findings:
            parts.append("VERIFIED:")
            for f in findings[:6]:
                cites = ",".join(f"#{i}" for i in f.source_ids)
                parts.append(f"- ({f.confidence}) {f.sentence}  [{cites}]")
            parts.append("")

        parts.append(f"QUESTION: {question}")
        parts.append("ANSWER:")
        return "\n".join(parts)
