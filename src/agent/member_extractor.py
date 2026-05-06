"""Domain-agnostic list-item / member extraction.

Used by enumeration-style answers. We don't ship hardcoded entity
dictionaries — instead we look for *structural* signals in the
extracted text that indicate "this is a list":

  * 4+ list separators (、，,・) on a single line.
  * Repeated bullet/numbered markers in close proximity.
  * Sentences containing a count statement ("X件", "X個", "X種類", ...).

Item extraction inside a detected list is similarly generic: pull the
comma-separated chunks, drop chunks that look like sentences ("〜です。"
verbs, particles), and keep the noun-phrase-shaped tokens.
"""
from __future__ import annotations

import re
from collections import Counter


# 「・」 is a *compound-noun* separator in Japanese (e.g. セントラル・
# リーグ, オリックス・バファローズ) — using it as a list separator
# would slice items in half. Stick to Japanese / ASCII commas.
_LIST_SEP_RE = re.compile(r"[、，,]")
_BULLET_RE = re.compile(r"^\s*(?:[-*・]|\d+[\.）)])\s+")
_HEAD_PARTICLE_RE = re.compile(r"(?:[はがを]|には|では)")
_TAIL_VERB_RE = re.compile(
    r"(?:などがある|などです|などから|"
    r"から構成される|から構成されます|"
    r"などがあります|があります|があるが|"
    r"などが含まれる|に含まれる|で構成される|"
    r"です|ます|である|だ)"
    r"\.*\s*$"
)


# --- list-shaped sentence detection -----------------------------------
def find_member_list_sentences(
    content: str, min_separators: int = 4, max_len: int = 600,
) -> list[str]:
    """Return sentences that look like enumerations of items.

    The signal is purely structural — high separator density inside a
    single sentence, regardless of what the items are about.
    """
    if not content:
        return []
    out: list[str] = []
    for line in re.split(r"(?<=[。．！？])|\n+", content):
        line = line.strip()
        if not line or len(line) < 12 or len(line) > max_len:
            continue
        seps = len(_LIST_SEP_RE.findall(line))
        if seps >= min_separators:
            out.append(line)
    return out


# --- bullet-block detection -------------------------------------------
def find_bullet_blocks(content: str, *, min_items: int = 3) -> list[list[str]]:
    """Return contiguous bullet/numbered blocks (3+ items each).

    Works on cleaned-text output from the page extractor — many pages
    list items as paragraph-per-line bullets that survive extraction.
    """
    if not content:
        return []
    blocks: list[list[str]] = []
    current: list[str] = []
    for raw in content.split("\n"):
        line = raw.strip()
        if not line:
            if len(current) >= min_items:
                blocks.append(current)
            current = []
            continue
        m = _BULLET_RE.match(line)
        if m:
            current.append(line[m.end():].strip())
        else:
            if len(current) >= min_items:
                blocks.append(current)
            current = []
    if len(current) >= min_items:
        blocks.append(current)
    return blocks


# --- generic list-item splitter ---------------------------------------
# Conservative lead-strip — we only remove clearly *multi-character*
# connector phrases. Single-char particles like 「は」 / 「が」 / 「を」
# are NOT stripped because that would mangle real names that happen
# to start with the same kana (e.g. 「はじめ」 -> 「じめ」).
_PARTICLE_LEAD_RE = re.compile(
    r"^(対|での|から|まで|"
    r"その|この|あの|もっと|"
    r"また|そして|さらに|加えて|なお|"
    r"\d{1,4}年から|\d{1,4}年に|\d{1,4}年は|\d{1,4}年の)+"
)
_VERBAL_TAIL_RE = re.compile(
    r"(です|でした|である|ます|ました|"
    r"\bis\b|\bare\b|\bwas\b|\bwere\b)\s*$"
)
# Generic categorical / navigational suffixes — items ending in these
# are usually section labels rather than concrete names of things.
_CATEGORY_TAIL_RE = re.compile(
    r"(?:一覧|リスト|まとめ|全般|概要|紹介|解説|"
    r"記事|公式サイト|参考文献|外部リンク|脚注|"
    r"注釈|出典|目次|序章)\s*$"
)
# Hiragana particles that, when they appear multiple times in a short
# string, indicate the chunk is a sentence/phrase rather than a name.
_HIRAGANA_PARTICLES = set("のにをがでとはやも")


def split_list_items(sentence: str) -> list[str]:
    """Split a list-shaped sentence into candidate item names.

    Strategy:
      1. Drop the head clause up through the last topic-marker
         particle (は/が/を/には/では). This removes prefixes like
         "代表的なプログラミング言語には".
      2. Drop trailing copula / verbal closers ("などがある", "です").
      3. Split on commas (NOT ・ which is a compound-noun separator).
      4. Strip leading particles and reject sentence-shaped chunks.
    """
    s = sentence.strip().rstrip("。．.！!？?")
    # Strip head clause up through the LAST topic particle in the
    # first half of the sentence (avoid eating particles inside
    # actual list items).
    cutoff = -1
    for m in _HEAD_PARTICLE_RE.finditer(s[: max(40, len(s) // 2)]):
        cutoff = m.end()
    if cutoff > 0 and len(s) - cutoff >= 6:
        s = s[cutoff:]
    # Strip trailing copula / verbal phrases.
    s = _TAIL_VERB_RE.sub("", s).strip()

    parts = _LIST_SEP_RE.split(s)
    out: list[str] = []
    for p in parts:
        p = p.strip(" 　()（）「」『』[]【】.。")
        p = _PARTICLE_LEAD_RE.sub("", p).strip()
        if not _is_plausible_item(p):
            continue
        out.append(p)
    return out


def _is_plausible_item(p: str) -> bool:
    if not p:
        return False
    # Allow 2-char tokens (Go / C# / JS) but reject 1-char.
    if not (2 <= len(p) <= 30):
        return False
    if _VERBAL_TAIL_RE.search(p):
        return False
    if _CATEGORY_TAIL_RE.search(p):
        return False
    # Sentence-y tails / verbal connectors — they indicate a chunk
    # that is grammar, not an entity name.
    if re.search(
        r"(と言う|とする|として|だが|などが|という|"
        r"した|する|ため|なる|なり|ない|られる|させる)$",
        p,
    ):
        return False
    # Unbalanced brackets — chunks like 「それぞれ一塁（ファースト・ベース」
    # come from extraction noise; bail out.
    for op, cl in [("(", ")"), ("（", "）"), ("[", "]"), ("「", "」"), ("【", "】")]:
        if p.count(op) != p.count(cl):
            return False
    # A real list item is typically a proper noun — so it should
    # contain at least ONE "name-like" character class: katakana,
    # Latin letter / digit, OR multiple consecutive kanji.
    has_kata = any("ァ" <= c <= "ヿ" for c in p)
    has_latin = any(c.isascii() and c.isalnum() for c in p)
    kanji_run = max(
        (
            sum(1 for _ in g)
            for k, g in _kanji_runs(p)
            if k
        ),
        default=0,
    )
    if not (has_kata or has_latin or kanji_run >= 2):
        return False
    # Pure-kanji compounds shorter than 6 chars are usually generic
    # category / section labels (本拠地球場 / 球団情報 / 関連項目 …),
    # NOT proper-noun names. Allow ≤ 4 chars (covers most administrative
    # division names like 北海道 / 神奈川県) but reject the 5-char band
    # which is dominated by section labels.
    if not has_kata and not has_latin and 5 <= len(p) <= 5:
        return False
    # Kanji+hiragana mixes with no katakana / Latin look like sentence
    # fragments ("藤田が監督退任", "終了した場合"), not entity names.
    has_hira = any("ぁ" <= c <= "ゟ" for c in p)
    has_kanji = any("一" <= c <= "鿿" for c in p)
    if has_hira and has_kanji and not has_kata and not has_latin and len(p) >= 5:
        return False
    # Stat fragments — multiple "<digit>+<kanji>" segments interleaved
    # ("57勝71敗2分で") are scoreboard noise.
    if len(re.findall(r"\d+[一-鿿]", p)) >= 2:
        return False
    # Ordinal-marker scraps ("1つ", "2つ", "1位"). Pure digit+hiragana.
    if re.fullmatch(r"\d+[ぁ-ゟ]+", p):
        return False
    # Phrases with multiple Japanese particles are sentence-shaped,
    # not name-shaped (「世界各国の野球リーグの一覧」 has の/の/に etc.).
    particle_count = sum(1 for c in p if c in _HIRAGANA_PARTICLES)
    if particle_count >= 2 and len(p) >= 8:
        return False
    return True


def _kanji_runs(s: str):
    """Yield (is_kanji, group) tuples; used to find consecutive kanji."""
    import itertools
    return itertools.groupby(s, key=lambda c: "一" <= c <= "鿿")


def extract_list_items(content: str, *, max_items: int = 24) -> list[str]:
    """Combine bullet-block + list-sentence detection to surface a flat
    list of candidate item names from arbitrary content.

    Block-level coherence is the key signal: a real enumeration has
    *most* of its chunks pass the plausibility filter. Random prose
    that happens to have commas does not.
    """
    items: list[str] = []
    # Bullet-shaped blocks (lines starting with -, *, ・, 1., 2.).
    for block in find_bullet_blocks(content):
        cleaned = []
        for line in block:
            line = _PARTICLE_LEAD_RE.sub("", line).strip()
            if _is_plausible_item(line):
                cleaned.append(line)
        if len(cleaned) >= 3 and len(cleaned) >= int(len(block) * 0.7):
            items.extend(cleaned)
    # Comma-shaped enumerations within a single sentence.
    for sent in find_member_list_sentences(content):
        chunks_raw = _LIST_SEP_RE.split(_strip_clauses(sent))
        plausible = [
            x for x in (split_list_items(sent) or [])
        ]
        # Same coherence requirement: at least 3 plausible chunks AND
        # they make up at least 60% of the original split.
        if len(plausible) >= 3 and len(plausible) >= int(len(chunks_raw) * 0.6):
            items.extend(plausible)
    return _dedup_items(items)[:max_items]


def _strip_clauses(s: str) -> str:
    """Apply head-clause and tail-verb stripping (mirror of the logic
    inside split_list_items) to raw split count math."""
    s = s.strip().rstrip("。．.！!？?")
    cutoff = -1
    for m in _HEAD_PARTICLE_RE.finditer(s[: max(40, len(s) // 2)]):
        cutoff = m.end()
    if cutoff > 0 and len(s) - cutoff >= 6:
        s = s[cutoff:]
    return _TAIL_VERB_RE.sub("", s).strip()


def _dedup_items(items: list[str]) -> list[str]:
    """Drop strict duplicates, plus short forms that are a clean
    SUFFIX of a longer form already captured.

    Suffix-only (rather than any-substring) is important: it lets us
    collapse 「ヤクルトスワローズ」 into 「東京ヤクルトスワローズ」 while
    keeping 「Java」 separate from 「JavaScript」.
    """
    seen_exact: set[str] = set()
    deduped: list[str] = []
    for it in items:
        if it in seen_exact:
            continue
        seen_exact.add(it)
        deduped.append(it)
    out: list[str] = []
    for it in sorted(deduped, key=lambda x: -len(x)):
        if any(
            it != m and m.endswith(it) and len(m) - len(it) >= 1
            for m in out
        ):
            continue
        out.append(it)
    order = {n: i for i, n in enumerate(deduped)}
    out.sort(key=lambda n: order.get(n, 999))
    return out


# --- count phrase detection -------------------------------------------
def detect_count_phrase(
    content: str, *, item_word: str | None = None,
) -> str | None:
    """Find a declarative sentence stating "X<unit>" of items.

    `item_word` is the unit noun the user is asking about (extracted
    from the question — e.g. 球団 / 政党 / 個 / 種類). When None, we
    accept any reasonable count noun.
    """
    if not content:
        return None
    interrogative_re = re.compile(
        r"(なぜ.*(?:だろう|でしょう)|でしょうか|ですか|？|\?$)"
    )
    standings_re = re.compile(
        r"(首位|最下位|\dゲーム差|勝\d+敗|位に終わる|敗\d|ゲーム)"
    )
    if item_word:
        unit_re = re.escape(item_word)
    else:
        unit_re = (
            r"(?:件|個|種類|種|つ|社|国|か国|ヶ国|名|人|"
            r"組織|団体|機関|チーム|球団|政党|都道府県|市)"
        )
    pat = re.compile(
        rf"((?:全|計|総数|およそ|約)?\s*\d{{1,4}}\s*{unit_re})"
    )
    candidates: list[tuple[int, str]] = []
    for sent in re.split(r"(?<=[。．！？])|\n+", content):
        s = sent.strip()
        if not (12 <= len(s) <= 220):
            continue
        if interrogative_re.search(s):
            continue
        if not pat.search(s):
            continue
        score = 0
        if s.endswith(("です。", "である。", "ます。", "。")):
            score += 10
        score -= abs(70 - len(s)) // 5
        if standings_re.search(s):
            score -= 50
        candidates.append((score, s))
    if not candidates:
        return None
    candidates.sort(key=lambda x: -x[0])
    best = candidates[0]
    return best[1] if best[0] > -10 else None
