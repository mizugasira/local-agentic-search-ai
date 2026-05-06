"""Domain-agnostic candidate extraction for ideation answers.

We never hardcode a topic vocabulary — instead we lean on three
general signals:

  1. Page TITLES: most listicles / how-to articles put the candidate
     in the title. We strip site-name suffixes / brackets / "の作り方"
     style tails and use the residue as a candidate.
  2. Title FREQUENCY: a name that appears (after cleanup) in 2+ result
     titles is much more likely to be a real candidate than a one-off.
  3. Snippet ENUMERATIONS: when a snippet is a comma-joined list of
     items, each chunk is a candidate.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field


@dataclass
class Candidate:
    name: str
    description: str = ""
    source_ids: list[int] = field(default_factory=list)
    score: float = 0.0


# Site-name boilerplate removed from titles. Keep this short and
# cross-domain — never add topic-specific tails here.
_SITE_SUFFIX_RE = re.compile(
    r"\s*[-|｜‐ー―]\s*\S{1,40}$"
)
_TITLE_PREFIX_BRACKETS_RE = re.compile(
    r"^[\[【［『「][^\]\)】］』」]{0,30}[\]\)】］』」]\s*"
)
_NUMBER_PREFIX_RE = re.compile(r"^\d+[位選\.\s]+")
_TRAILING_DOTS_RE = re.compile(r"[\.…]+$")
# Generic "categorical tail" suffixes that aren't part of a candidate
# name. (作り方 / レシピ / 解説 / まとめ / 入門 / 比較 / 使い方 / NN選)
_CATEGORICAL_TAIL_RE = re.compile(
    r"(?:の?(?:作り方|レシピ|料理|献立|メニュー|"
    r"使い方|やり方|始め方|手順|"
    r"特徴|効果|意味|歴史|意義|"
    r"おすすめ|人気|ランキング|選び方|比較|"
    r"完全ガイド|徹底解説|入門|まとめ|紹介|解説|"
    r"とは|について))?"
    r"(?:\s*\d+選|\s*\d+品|\s*\d+つ|\s*\d+個|\s*\d+選)?\s*$"
)
# Chunk-level rejects: language-fragment particles / verbs.
_NON_NAME_RE = re.compile(
    r"^(の|を|に|が|で|と|も|は)|(?:です|ます|である|だ)\s*$"
)


def _clean_title(title: str) -> str:
    s = (title or "").strip()
    # Take only the first segment of comma-joined site titles.
    s = re.split(r"[,，、｜|]", s, maxsplit=1)[0]
    s = _SITE_SUFFIX_RE.sub("", s)
    s = _TITLE_PREFIX_BRACKETS_RE.sub("", s)
    s = _NUMBER_PREFIX_RE.sub("", s)
    s = _TRAILING_DOTS_RE.sub("", s).strip()
    s = _CATEGORICAL_TAIL_RE.sub("", s).strip()
    return s


def _is_plausible(name: str) -> bool:
    if not name:
        return False
    if not (3 <= len(name) <= 30):
        return False
    if name.endswith(("?", "？", "！", "!", ":", "：")):
        return False
    if _NON_NAME_RE.match(name):
        return False
    # Mostly punctuation / very few alphanumeric / CJK chars.
    informative = sum(
        1 for c in name
        if c.isalnum()
        or "ぁ" <= c <= "ヿ"
        or "一" <= c <= "鿿"
    )
    if informative < 3:
        return False
    return True


def _find_context_sentence(content: str, name: str) -> str:
    if not content or not name:
        return ""
    boilerplate_re = re.compile(
        r"(保存します|後で利用|ログイン|お気に入り|シェア|"
        r"ブックマーク|サブスク|有料会員)"
    )
    for sent in re.split(r"(?<=[。．！？])\s*|\n+", content):
        sent = sent.strip()
        if name not in sent:
            continue
        if boilerplate_re.search(sent):
            continue
        if 12 <= len(sent) <= 200:
            return sent
    return ""


def extract_from_sources(
    sources: list[dict],
    snippet_pool: list[tuple[int, str]],
    top_k: int = 6,
    topic: str = "",
) -> list[Candidate]:
    """Build a ranked list of candidates without any topic dictionary."""
    counter: Counter[str] = Counter()
    name_to_sids: dict[str, list[int]] = {}
    name_to_desc: dict[str, str] = {}

    # 1) Titles ----------------------------------------------------------
    for src in sources:
        sid = int(src.get("id") or 0)
        title = src.get("title") or ""
        cleaned = _clean_title(title)
        if not _is_plausible(cleaned):
            continue
        # If the topic itself was the entire title, that's just the
        # query echo — skip.
        if topic and cleaned == topic:
            continue
        counter[cleaned] += 2  # title hit weighted higher than snippet
        name_to_sids.setdefault(cleaned, []).append(sid)
        if cleaned not in name_to_desc:
            name_to_desc[cleaned] = (src.get("snippet") or "").strip()

    # 2) Snippet enumerations -------------------------------------------
    for sid, snip in snippet_pool:
        if not snip:
            continue
        if snip.count("、") + snip.count(",") < 2:
            continue
        for token in re.split(r"[、,。\.・\s]+", snip):
            token = token.strip("「」『』()（）【】 ")
            if _is_plausible(token):
                counter[token] += 1
                name_to_sids.setdefault(token, []).append(sid)

    # 3) Build & rank ---------------------------------------------------
    raw: list[Candidate] = []
    for name, n in counter.most_common():
        sids = sorted(set(name_to_sids.get(name, [])))
        ctx = ""
        for src in sources:
            ctx = _find_context_sentence(src.get("content") or "", name)
            if ctx:
                break
        c = Candidate(
            name=name,
            description=ctx or name_to_desc.get(name, ""),
            source_ids=sids,
            score=n + len(sids) * 0.5,
        )
        raw.append(c)
        if len(raw) >= top_k * 4:
            break

    # De-duplicate near-equal names.
    deduped: list[Candidate] = []
    for c in raw:
        if any(_is_similar(c.name, x.name) for x in deduped):
            continue
        deduped.append(c)
        if len(deduped) >= top_k:
            break
    return deduped


def _longest_common_suffix(a: str, b: str) -> int:
    n = 0
    while n < len(a) and n < len(b) and a[-1 - n] == b[-1 - n]:
        n += 1
    return n


def _is_similar(a: str, b: str) -> bool:
    if a == b or a in b or b in a:
        return True
    if _longest_common_suffix(a, b) >= 4:
        return True
    ag = {a[i : i + 2] for i in range(len(a) - 1)} or {a}
    bg = {b[i : i + 2] for i in range(len(b) - 1)} or {b}
    if not ag or not bg:
        return False
    return len(ag & bg) / len(ag | bg) >= 0.55
