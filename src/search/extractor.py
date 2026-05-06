"""Extract clean main text from fetched HTML.

Heuristic, but pickier than the v1:
1. Drop tags that are pure boilerplate (script/style/nav/aside/...).
2. Strip <a>-heavy blocks (link density > 0.5) — usually nav/menu.
3. Score block candidates by length, long-line ratio, paragraph count.
4. Per-line filter: drop short lines, drop lines that are only
   hashtags / pipe-separators / breadcrumbs.
"""
from __future__ import annotations

import re

from bs4 import BeautifulSoup, Tag


_DROP_TAGS = {
    "script", "style", "noscript", "header", "footer", "nav", "aside",
    "form", "svg", "button", "menu", "dialog", "iframe", "figure",
}
_BOILERPLATE_LINE_RE = re.compile(
    r"^\s*("
    r"#\S+(\s+#\S+)*"          # only hashtags
    r"|目次|もくじ|目 次|Table of Contents"
    r"|前の記事|次の記事|関連記事|あわせて読みたい|シェアする"
    r"|ログイン|サインアップ|登録|ホーム|HOME|トップ|TOP"
    r"|プライバシーポリシー|利用規約|お問い合わせ|©.*"
    r"|サイトマップ|広告|PR|Sponsored"
    r")\s*$",
    re.IGNORECASE,
)
_WS_RE = re.compile(r"[ \t]+")
_BR_RE = re.compile(r"\n{3,}")


def _link_density(tag: Tag) -> float:
    text_len = len(tag.get_text(strip=True))
    if text_len == 0:
        return 1.0
    link_len = sum(len(a.get_text(strip=True)) for a in tag.find_all("a"))
    return link_len / text_len


def _clean_lines(text: str) -> str:
    out: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            out.append("")
            continue
        if len(line) < 8 and not line.endswith(("。", "．", ".", "!", "?", "！", "？")):
            # Likely a nav element / single label.
            continue
        if _BOILERPLATE_LINE_RE.match(line):
            continue
        # Drop lines that are mostly punctuation / pipes.
        alnum = sum(1 for c in line if c.isalnum() or "぀" <= c <= "鿿")
        if alnum < max(6, len(line) // 4):
            continue
        out.append(line)
    return "\n".join(out)


def extract_main_text(html: str, max_chars: int = 4000) -> str:
    if not html:
        return ""
    try:
        soup = BeautifulSoup(html, "lxml")
    except Exception:
        return ""

    for t in soup(_DROP_TAGS):
        t.decompose()

    # Remove blocks that are >50% link text (nav, related-posts widgets).
    for tag in list(soup.find_all(["div", "section", "ul"])):
        try:
            if _link_density(tag) > 0.5 and len(tag.get_text(strip=True)) < 600:
                tag.decompose()
        except Exception:
            continue

    candidates: list[Tag] = []
    for sel in ["article", "main", "[role=main]"]:
        candidates.extend(soup.select(sel))
    if not candidates:
        candidates = soup.find_all(["section", "div"])

    best_text = ""
    best_score = -1
    for c in candidates:
        txt = c.get_text("\n", strip=True)
        lines = [ln for ln in txt.split("\n") if ln.strip()]
        if not lines:
            continue
        long_lines = sum(1 for ln in lines if len(ln) > 50)
        paragraphs = sum(1 for ln in lines if len(ln) > 80)
        score = len(txt) + long_lines * 60 + paragraphs * 120
        if score > best_score:
            best_score = score
            best_text = txt

    if not best_text:
        body = soup.body
        best_text = body.get_text("\n", strip=True) if body else soup.get_text("\n", strip=True)

    text = _WS_RE.sub(" ", best_text)
    text = _clean_lines(text)
    text = _BR_RE.sub("\n\n", text).strip()
    if len(text) > max_chars:
        text = text[:max_chars] + "..."
    return text
