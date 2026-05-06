from .duckduckgo import DuckDuckGoSearch, SearchResult
from .fetcher import PageFetcher, FetchedPage
from .extractor import extract_main_text

__all__ = [
    "DuckDuckGoSearch",
    "SearchResult",
    "PageFetcher",
    "FetchedPage",
    "extract_main_text",
]
