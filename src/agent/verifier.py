"""Cross-source verification of extracted information.

For each candidate fact (sentence) we count how many independent
sources support it via lexical overlap. This is intentionally simple
and transparent — we do not silently rewrite content; we only attach
a confidence score that the UI can display.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from urllib.parse import urlparse

from .sentence_filter import is_low_quality


# Split after sentence-ending punctuation. We accept trailing whitespace
# (English) or no whitespace at all (Japanese / CJK).
_SENT_SPLIT = re.compile(r"(?<=[。．！？])\s*|(?<=[\.!?])\s+|\n+")


@dataclass
class Finding:
    sentence: str
    source_ids: list[int] = field(default_factory=list)
    domains: list[str] = field(default_factory=list)
    score: float = 0.0
    confidence: str = "low"  # low / medium / high


def _shingles(text: str, n: int = 3) -> set[str]:
    """Mixed shingles: word-trigrams + char-quadrigrams.

    Word n-grams alone fail on languages without whitespace (Japanese,
    Chinese), so we always blend in char n-grams. The result is
    language-agnostic and still discriminative in English.
    """
    norm = text.lower()
    word_tokens = re.findall(r"\w+", norm)
    word_grams = (
        {" ".join(word_tokens[i : i + n]) for i in range(len(word_tokens) - n + 1)}
        if len(word_tokens) >= n
        else set(word_tokens)
    )
    compact = re.sub(r"\s+", "", norm)
    char_n = 4
    char_grams = (
        {compact[i : i + char_n] for i in range(len(compact) - char_n + 1)}
        if len(compact) >= char_n
        else {compact}
    )
    return word_grams | char_grams


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _containment(a: set[str], b: set[str]) -> float:
    """Asymmetric overlap: how much of the smaller set is inside the larger.

    Useful when one sentence elaborates on the other — the shorter side
    can be highly contained even if jaccard is dragged down by length.
    """
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def _domain(url: str) -> str:
    try:
        return urlparse(url).hostname or ""
    except Exception:
        return ""


def verify_findings(
    question: str,
    sources: list[tuple[int, str, str]],
    min_consensus: int = 2,
    top_k: int = 12,
) -> list[Finding]:
    """sources: list of (source_id, url, content)."""
    q_terms = {t.lower() for t in re.findall(r"\w+", question) if len(t) > 1}

    candidate_sents: list[tuple[int, str, str, set[str]]] = []
    for sid, url, content in sources:
        for sent in _SENT_SPLIT.split(content):
            sent = sent.strip()
            if is_low_quality(sent):
                continue
            candidate_sents.append((sid, url, sent, _shingles(sent)))

    findings: list[Finding] = []
    used: set[int] = set()
    for i, (sid, url, sent, sh) in enumerate(candidate_sents):
        if i in used:
            continue
        sids = {sid}
        domains = {_domain(url)}
        for j, (sid2, url2, sent2, sh2) in enumerate(candidate_sents):
            if j <= i or j in used:
                continue
            if _jaccard(sh, sh2) >= 0.4 or _containment(sh, sh2) >= 0.65:
                sids.add(sid2)
                domains.add(_domain(url2))
                used.add(j)

        terms = {t.lower() for t in re.findall(r"\w+", sent) if len(t) > 1}
        relevance = len(q_terms & terms) / max(1, len(q_terms))
        consensus = len(sids)
        domain_diversity = len([d for d in domains if d])
        score = relevance * 0.4 + min(consensus, 4) / 4 * 0.4 + min(domain_diversity, 3) / 3 * 0.2

        if consensus >= min_consensus and domain_diversity >= 2:
            confidence = "high"
        elif consensus >= min_consensus:
            confidence = "medium"
        else:
            confidence = "low"

        findings.append(
            Finding(
                sentence=sent,
                source_ids=sorted(sids),
                domains=sorted(d for d in domains if d),
                score=round(score, 4),
                confidence=confidence,
            )
        )

    findings.sort(key=lambda f: -f.score)
    return findings[:top_k]
