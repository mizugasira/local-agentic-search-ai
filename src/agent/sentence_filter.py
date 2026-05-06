"""Reject sentences that look like noise rather than informative content.

Used by both the verifier (so noise can't accumulate cross-source
'consensus') and the synthesizer (so noise can't appear in the answer).
"""
from __future__ import annotations

import re


_CODE_HINT = re.compile(
    r"(^|\b)(from\s+\w+\s+import|import\s+\w+|def\s+\w+\s*\(|@app\.|class\s+\w+\s*\(|"
    r"pip\s+install|npm\s+install|return\s+\{|console\.log|=>\s*\{|"
    r"localhost:\d+|\bhttp[s]?://|"
    r"python\s+-m\s+\w|uvicorn\s+\S+:|venv\\Scripts|"
    r"source\s+\S+/bin/activate|conda\s+(activate|create))"
)
_LOG_LINE = re.compile(r"^(INFO|DEBUG|WARN|WARNING|ERROR|TRACE|FATAL)\s*[:：]", re.IGNORECASE)
_HEADLINE_BRACKETS = re.compile(r"^[\[【［].{1,30}[\]】］]")
_HASHTAG_LINE = re.compile(r"^(#\S+\s*){2,}$")
_TOC_HINT = re.compile(
    r"^\s*("
    r"目次|もくじ|目 次|Table of Contents"
    r"|はじめに|まとめ|おわりに|終わりに"
    r"|関連記事|あわせて読みたい|シェアする"
    r"|もくじ|toggle"
    r")\s*[:：]?\s*$",
    re.IGNORECASE,
)
_NUMBERED_HEADING = re.compile(r"^\s*\d+(\.\d+)*\.?\s*[^\s]{0,40}\s*$")
_MENU_LINE = re.compile(
    r"^(ホーム|home|top|ログイン|login|sign\s*up|サインアップ|"
    r"プライバシーポリシー|利用規約|お問い合わせ|サイトマップ)\s*$",
    re.IGNORECASE,
)
_META_PREFIX = re.compile(
    r"^("
    r"以下|ここで(?:は|では)|本記事|この記事|今回(?:は|の)|また|なお|"
    r"そして|そこで|したがって|したがいまして|なぜなら|つまり|"
    r"よって|だから|ですから|要するに|"
    r"ちなみに|ぜひ|参考|あわせて|もくじ|当ページ"
    r")"
)


_DECLARATIVE_TAIL_FILT = re.compile(
    r"(です|ます|でした|である|の一つ|を提供|を構築|に基づ|に対応|"
    r"\bis\s+\w|\bare\s+\w)[\s。．\.]*$"
)


def is_low_quality(sentence: str) -> bool:
    """True if the sentence is unlikely to be a fact worth surfacing."""
    s = sentence.strip()
    if len(s) > 500 or len(s) < 16:
        return True
    # A complete sentence ends with sentence-ending punctuation or has
    # a polite/formal Japanese tail somewhere near its end.
    ends_with_punct = s.endswith(("。", "．", "."))
    has_declarative = bool(_DECLARATIVE_TAIL_FILT.search(s))
    if not (ends_with_punct or has_declarative):
        return True
    if s.endswith(("?", "？")):
        # Interrogatives are headlines/FAQ items, not statements of fact.
        return True
    # Truncation marker — sentence was cut off during extraction.
    if s.endswith(("...", "…", "‥", "..", "．．")):
        return True
    # Rhetorical-question form even when it ends in 句点
    # (「なぜ〜のだろう。」「〜でしょうか。」 type).
    if re.search(
        r"(なぜ.*(?:だろう|でしょう)|でしょうか|のだろう|"
        r"のではないだろうか|ことだろう|ものだろう)[\s。．\.]*$",
        s,
    ):
        return True
    if (s.count("?") + s.count("？")) >= 2:
        # Rhetorical-question intro paragraphs.
        return True
    # Sentences starting with an emoji are usually casual/decorative.
    if s and ord(s[0]) >= 0x1F300:
        return True
    # "・" bulleted lines glued into one sentence.
    if s.count("・") >= 3:
        return True
    if _HASHTAG_LINE.match(s):
        return True
    if _TOC_HINT.match(s):
        return True
    if _NUMBERED_HEADING.match(s):
        return True
    if _MENU_LINE.match(s):
        return True
    if _CODE_HINT.search(s):
        return True
    if _LOG_LINE.match(s):
        return True
    if _HEADLINE_BRACKETS.match(s) and len(s) < 80:
        return True
    if _META_PREFIX.match(s):
        return True
    # Wikipedia-style breadcrumb / "ポータル" navigation that survived
    # extraction — many ">", "ポータル", "出典: フリー百科事典".
    if s.count(">") >= 2 or s.count("&gt;") >= 2 or "ポータル" in s and len(s) < 80:
        return True
    if "出典:" in s and "ウィキペディア" in s:
        return True
    # Unbalanced parens / brackets — probably truncated. Single-paren
    # mismatch is enough to drop (e.g. "FastAPI（ファストエーピーアイと呼びます。").
    for op, cl in [("(", ")"), ("（", "）"), ("[", "]"), ("「", "」"), ("【", "】")]:
        if s.count(op) != s.count(cl):
            return True

    # Pure CJK/alphanumeric content ratio sanity check.
    informative = sum(
        1 for c in s
        if c.isalnum()
        or "぀" <= c <= "ヿ"     # hiragana + katakana
        or "一" <= c <= "鿿"     # CJK
    )
    if informative < max(12, len(s) // 3):
        return True

    # Drop sentences that are mostly newline-joined fragments
    # (a sign that sentence splitting captured a list / TOC block).
    if s.count("\n") >= 3:
        return True

    return False
