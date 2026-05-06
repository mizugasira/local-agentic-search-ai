"""Extractive answer synthesizer.

When the local LLM is not yet trained, we still want to produce a
useful, well-structured answer. The synthesizer:

1. Collects high-quality sentences from all fetched sources.
2. Scores them via char-trigram overlap with the question.
3. Selects a definition-like sentence + complementary feature/fact
   sentences, deduplicating near-duplicates.
4. Renders a Markdown answer with inline [#id] citations.

This module is deliberately deterministic and explainable — the goal is
faithful presentation of search results, not creative generation.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .candidate_extractor import Candidate, extract_from_sources
from .code_extractor import extract_all as extract_all_code, language_from_question
from .code_templates import find_template
from .member_extractor import (
    detect_count_phrase,
    extract_list_items,
    find_member_list_sentences,
)
from .planner import classify_intent as _planner_classify_intent
from .sentence_filter import is_low_quality


_SENT_SPLIT = re.compile(r"(?<=[。．！？])\s*|(?<=[\.!?])\s+|\n+")


@dataclass
class _Cand:
    sid: int
    sentence: str
    grams: set[str]
    score: float = 0.0


def _grams(text: str, n: int = 3) -> set[str]:
    s = re.sub(r"\s+", "", text.lower())
    return {s[i : i + n] for i in range(len(s) - n + 1)} if len(s) >= n else {s}


_DECLARATIVE_TAIL = re.compile(
    r"(です|でした|である|だ|ます|ました|ません|"
    r"を提供|を構築|に基づ|に対応|の一つ|"
    r"\bis\s+\w|\bare\s+\w|\bwas\s+\w)"
)


def _is_definition(topic: str, sentence: str) -> bool:
    """Sentences shaped like a *declarative* definition for the topic.

    The topic must appear near the start of the sentence so we don't
    pick up referential mentions inside quotes or list items.
    """
    s = sentence.strip()
    if not s or s.endswith(("?", "？")):
        return False
    if "\n" in s or s.count("。") > 3:
        return False
    # Topic must be at (or very near) the head of the sentence.
    head_match = re.match(
        rf"^\s*[「『\[（(]?{re.escape(topic)}[」』\])）]?\s*"
        rf"(は|とは|って|：|:|\s+is\s+|\s+are\s+)",
        s,
    )
    if not head_match:
        return False
    if not _DECLARATIVE_TAIL.search(s):
        return False
    return True


def _trim_to_topic(topic: str, sentence: str) -> str:
    """If a sentence has a heading-style prefix before the topic, drop it.

    Example: "圧倒的なパフォーマンス FastAPIはASGI..." ->
             "FastAPIはASGI..."
    """
    if not topic:
        return sentence
    pat = re.compile(rf"[「『]?{re.escape(topic)}[」』]?\s*(は|とは|って|：|:|\s+is\s+|\s+are\s+)")
    m = pat.search(sentence)
    if m and m.start() > 0:
        prefix = sentence[: m.start()].strip()
        # Only trim short, heading-like prefixes — never half-sentences.
        if len(prefix) <= 30 and not re.search(r"[。．]", prefix):
            return sentence[m.start():].strip()
    return sentence


_FACTUAL_TAILS = re.compile(
    r"(は何[\w]*$|は何メートル$|は何m$|は何キロ$|は何km$|は何階$|"
    r"は何年$|はいつ$|はどこ$|の高さ$|の長さ$|の深さ$|の重さ$|"
    r"の人口$|の面積$|の生年(月日)?$|の誕生日$)"
)


def _topic_from_question(q: str) -> str:
    s = q.strip()
    # We may need several passes — the user can write 「〜を考えてください」
    # which has both 「ください」 and 「を考えて」 stacked.
    for _ in range(6):
        before = s
        for tail in [
            "とは何ですか", "とは何か", "について教えて", "について",
            "を教えて", "教えて", "ください",
            "を解説", "を説明", "を比較", "を考えて", "考えて",
            "を提案して", "提案して", "提案", "を選んで", "選んで",
            "を決めて", "決めて", "案を", "案下さい", "案ください",
            "アイデア", "オススメ", "おすすめ",
            "?", "？", "。",
        ]:
            if s.endswith(tail):
                s = s[: -len(tail)].strip()
        if s == before:
            break
    # Factual tails ("...は何メートル", "...の高さ").
    while True:
        new = _FACTUAL_TAILS.sub("", s).strip()
        if new == s:
            break
        s = new
    # Final trailing particles.
    for tail in ["とは", "は何ですか", "は何か", "は", "を", "が"]:
        if s.endswith(tail):
            s = s[: -len(tail)].strip()
    return s or q.strip()


_NUMBER_UNIT = re.compile(
    r"(\d{1,4}(?:[,，.]\d{1,3})*)\s*"
    r"(メートル|m\b|キロ|km|階|年|歳|人|円|平方キロメートル|km²|°C|度)"
)


def _is_factual_question(q: str) -> tuple[str, str] | None:
    """If q is asking for a numeric/factual value, return (topic, unit_hint).

    Otherwise None.
    """
    m = re.search(r"の?(高さ|長さ|深さ|重さ|人口|面積|生年|誕生日|建設|完成)", q)
    attr = m.group(1) if m else None
    unit_match = re.search(r"何(メートル|m|キロ|km|階|年|歳|人|円|度|cm|mm)", q)
    unit = unit_match.group(1) if unit_match else None
    if attr or unit:
        topic = _topic_from_question(q)
        return topic, unit or attr or ""
    return None


# Words that strongly imply the user wants a list / count / structure,
# not a definition. Tuned for Japanese; English equivalents map roughly.
_ENUM_TRIGGERS = (
    "一覧", "リスト",
    "球団", "チーム", "プロチーム",
    "種類", "何種類", "何個", "何種", "何組",
    "何チーム", "何球団", "何社", "何カ国", "何ヶ国", "何か国",
    "いくつ", "どれくらい", "どんな", "何があ", "何が存在",
    "メンバー", "加盟",
)


def _classify_intent(q: str) -> str:
    """Delegate to the planner so plan and synth agree on intent."""
    return _planner_classify_intent(q)


def synthesize(
    question: str,
    sources: list[tuple[int, str, str]],
    snippets: list[tuple[int, str]] | None = None,
    findings: list[dict] | None = None,
    source_meta: list[dict] | None = None,
    max_facts: int = 6,
) -> str:
    """Return a markdown answer derived from sources.

    sources:      (source_id, url, full_extracted_content)
    snippets:     (source_id, ddg_snippet) — DDG-curated summaries.
    findings:     dicts from verifier.verify_findings — already
                  cross-checked across sources.
    source_meta:  full source dicts (id/url/title/snippet/content) used
                  by the ideation builder to pull candidate names from
                  titles. Optional; falls back to title-less sources.
    """
    topic = _topic_from_question(question)
    factual = _is_factual_question(question)
    intent = _classify_intent(question)
    q_grams = _grams(question)
    # Topic keyword set. Japanese has no spaces, so we explode every
    # multi-char token into 2-char bigrams as well. That way a topic
    # like 「プロ野球球団」 produces {プロ, ロ野, 野球, 球球, 球団,
    # プロ野球, 野球球団, ...}, letting us match sentences that say
    # 「球団」 alone or 「プロ野球」 alone.
    topic_kws: set[str] = set()
    for t in re.findall(r"[\w぀-ヿ一-鿿]+", topic):
        if len(t) >= 2:
            topic_kws.add(t)
        if len(t) >= 3:
            for i in range(len(t) - 1):
                topic_kws.add(t[i : i + 2])
            for i in range(len(t) - 2):
                topic_kws.add(t[i : i + 3])

    candidates: list[_Cand] = []
    for sid, _url, content in sources:
        for sent in _SENT_SPLIT.split(content or ""):
            sent = _trim_to_topic(topic, sent.strip())
            if is_low_quality(sent):
                continue
            candidates.append(_Cand(sid=sid, sentence=sent, grams=_grams(sent)))

    # Verified findings already passed cross-source agreement; promote them.
    finding_cands: list[_Cand] = []
    for f in findings or []:
        sent = _trim_to_topic(topic, (f.get("sentence") or "").strip())
        if not sent or is_low_quality(sent):
            continue
        sids = f.get("source_ids") or []
        primary_sid = int(sids[0]) if sids else 0
        c = _Cand(sid=primary_sid, sentence=sent, grams=_grams(sent))
        # Confidence-based prior — high consensus -> bigger boost.
        conf = (f.get("confidence") or "low").lower()
        c.score = {"high": 0.6, "medium": 0.4, "low": 0.2}.get(conf, 0.2)
        finding_cands.append(c)

    # Snippets are short and curated by DDG. Split them into sentences
    # too so we can score each one independently.
    snippet_cands: list[_Cand] = []
    for sid, snip in snippets or []:
        if not snip:
            continue
        for sent in _SENT_SPLIT.split(snip):
            sent = sent.strip()
            # Don't pre-strip trailing dots — is_low_quality uses the
            # truncation marker as a rejection signal.
            if is_low_quality(sent):
                continue
            snippet_cands.append(_Cand(sid=sid, sentence=sent, grams=_grams(sent)))

    declarative_re = re.compile(
        r"(です|でした|である|だ|ます|の一つ|を提供|を構築|に基づ|に対応|"
        r"\bis\s+\w|\bare\s+\w)"
    )
    factual_unit = factual[1] if factual else ""
    technical_re = re.compile(
        r"\b([A-Z][A-Za-z]+(?:[A-Z][A-Za-z]*){1,}|"  # CamelCase
        r"[A-Z]{3,}|"                                  # Acronyms (ASGI, REST)
        r"\d+\.\d+|"                                   # Versions
        r"async|await|REST|JSON|HTTP|HTTPS|OAuth|JWT|API|SDK|SQL"
        r")\b"
    )
    weak_re = re.compile(
        r"(非常に有力|有力な選択肢|巨人の肩|スゴイ|すごい|"
        r"思います|でしょうか|気がする|気がします)"
    )
    for c in candidates + snippet_cands + finding_cands:
        if not c.grams:
            continue
        overlap = len(q_grams & c.grams)
        base = overlap / (len(c.grams) ** 0.5)
        if declarative_re.search(c.sentence):
            base += 0.2
        if c.sentence.endswith(("。", ".", "．")):
            base += 0.1
        if "\n" in c.sentence:
            base -= 0.15
        # Density of technical tokens (acronyms, versions, CamelCase
        # like Pydantic / Starlette / OpenAPI). Caps so a wall of
        # acronyms doesn't dominate.
        tech_hits = len(technical_re.findall(c.sentence))
        base += min(tech_hits, 4) * 0.1
        # Penalty for opinion / fluff phrasing.
        if weak_re.search(c.sentence):
            base -= 0.4

        # Factual queries: big bonus if the sentence contains the
        # topic + a number with the requested unit.
        if factual and topic and topic in c.sentence:
            num_match = _NUMBER_UNIT.search(c.sentence)
            if num_match:
                base += 0.5
                if factual_unit and factual_unit in num_match.group(2):
                    base += 0.5
        # Layer the prior we already set for findings on top of the
        # content-based score so cross-verified facts dominate.
        c.score = c.score + base if c.score > 0 else base

    # Snippets are highly-curated: try them first for the definition slot.
    snippet_pool = sorted(snippet_cands, key=lambda x: -x.score)
    full_pool = sorted(candidates, key=lambda x: -x.score)

    definition: _Cand | None = None
    for c in snippet_pool:
        if _is_definition(topic, c.sentence):
            definition = c
            break
    if definition is None:
        for c in full_pool:
            if _is_definition(topic, c.sentence):
                definition = c
                break
    if definition is None:
        # Fall back to a "decent" candidate — short, declarative, single
        # paragraph — instead of just the absolute top score, which is
        # often a multi-fragment heading.
        for c in snippet_pool + full_pool:
            s = c.sentence
            if "\n" in s:
                continue
            if s.count("？") + s.count("?") >= 1:
                continue
            if not _DECLARATIVE_TAIL.search(s):
                continue
            if len(s) > 200:
                continue
            definition = c
            break
    if definition is None and snippet_pool:
        definition = snippet_pool[0]
    elif definition is None and full_pool:
        definition = full_pool[0]

    pool = sorted(candidates + snippet_cands + finding_cands, key=lambda x: -x.score)

    # Pick complementary facts that are *about the topic*, dedup via
    # gram-jaccard. We require the topic to be the grammatical subject
    # (followed by は / とは / is) so we avoid setup/how-to sentences
    # that merely mention the topic in passing.
    subject_re = re.compile(
        rf"^\s*[「『\[（(]?{re.escape(topic)}[」』\])）]?\s*"
        rf"(は|とは|って|：|:|\s+is\s+|\s+are\s+)"
    )
    instruction_re = re.compile(
        r"(インストール|installation|セットアップ|手順|"
        r"を起動|を実行|を入力|してください|参照してください)"
    )
    chosen: list[_Cand] = []
    if definition:
        chosen.append(definition)
    for c in pool:
        if c is definition:
            continue
        if c.score <= 0:
            break
        if not subject_re.search(c.sentence):
            continue
        if instruction_re.search(c.sentence):
            continue
        if any(_jaccard(c.grams, x.grams) >= 0.45 for x in chosen):
            continue
        chosen.append(c)
        if len(chosen) >= max_facts:
            break

    # Factual answer: pick the highest-scoring sentence containing both
    # the topic and a number-with-unit.
    if factual:
        attr_match = re.search(
            r"(高さ|長さ|深さ|重さ|人口|面積|生年|誕生日|価格|値段|気温|温度)",
            question,
        )
        attr = attr_match.group(1) if attr_match else ""

        def _factual_score(c: _Cand) -> float:
            s = c.sentence
            score = c.score
            # The IDEAL signal: "<topic>...<attr>X<unit>" — "東京タワー
            # の高さ333メートル" / "東京タワーは...高さは333メートル".
            if attr and re.search(
                rf"{re.escape(topic)}.{{0,30}}{re.escape(attr)}.{{0,8}}\d+",
                s,
            ):
                score += 2.0
            # Or: "<attr>X<unit>" with topic anywhere in the sentence —
            # still a strong signal because the sentence is from a
            # topic-specific page.
            elif attr and re.search(rf"{re.escape(attr)}\s*(?:約)?\d", s):
                score += 1.0
            # Subject head: "topic は ..."
            if re.search(rf"{re.escape(topic)}\s*(は|とは|の{attr}は)", s):
                score += 0.6

            # Position alignment: the number we'd report should appear
            # AFTER the topic. Find ALL number matches and check if any
            # of them are AFTER the topic.
            topic_pos = s.find(topic) if topic else -1
            after_topic_nums = []
            if topic_pos != -1:
                for m in _NUMBER_UNIT.finditer(s):
                    if m.start() > topic_pos:
                        after_topic_nums.append(m)
            if after_topic_nums:
                score += 0.4
            else:
                score -= 0.6

            # Generic rival-entity penalty: if the sentence contains
            # ANOTHER multi-character proper-noun that's NOT the topic
            # but shares the topic's last 3 chars (e.g. another "タワー"
            # next to 「東京タワー」), the number probably belongs to
            # that other entity rather than the topic.
            if topic and len(topic) >= 3:
                tail = topic[-3:]
                rivals = re.findall(
                    rf"([ぁ-んァ-ヶ一-鿿A-Za-z0-9・ー]{{2,12}}{re.escape(tail)})", s
                )
                if any(r != topic and tail in r for r in rivals):
                    score -= 0.5

            # Short sentences are usually more direct.
            if len(s) <= 60:
                score += 0.3
            elif len(s) >= 160:
                score -= 0.3
            return score

        # Two-tier candidate pool:
        #   (a) sentences that explicitly mention the topic + number,
        #   (b) sentences from a topic-specific source (e.g. the
        #       Wikipedia article about the topic) that mention the
        #       queried attribute + number, even without the topic name.
        topic_named = [
            c for c in pool
            if topic and topic in c.sentence and _NUMBER_UNIT.search(c.sentence)
        ]
        # Find source IDs whose URL or title looks like a Wikipedia /
        # tier-1 reference for the topic (URL contains the encoded
        # topic name).
        topic_source_ids: set[int] = set()
        if source_meta and topic:
            from urllib.parse import quote
            topic_url = quote(topic)
            topic_lower = topic.lower()
            for s in source_meta:
                u = (s.get("url") or "").lower()
                t = (s.get("title") or "").lower()
                if topic_lower in t or topic_url.lower() in u or topic in s.get("title", ""):
                    topic_source_ids.add(int(s.get("id") or 0))
        attr_pool = []
        if attr and topic_source_ids:
            attr_pool = [
                c for c in pool
                if c.sid in topic_source_ids
                and attr in c.sentence
                and _NUMBER_UNIT.search(c.sentence)
            ]
        # Merge with topic-named tier preferred.
        seen_ids = {id(c) for c in topic_named}
        answer_cands = topic_named + [c for c in attr_pool if id(c) not in seen_ids]
        answer_cands = [c for c in answer_cands if not is_low_quality(c.sentence)]
        answer_cands.sort(key=lambda c: -_factual_score(c))
        if answer_cands:
            top = answer_cands[0]
            out: list[str] = []
            # Lead with the answer sentence directly (Claude-style).
            out.append(top.sentence.strip())
            out.append("")
            # Optional 1-3 supporting sentences as flowing prose.
            extras: list[_Cand] = []
            seen_grams: list[set[str]] = [top.grams]
            for c in answer_cands[1:]:
                if any(_jaccard(c.grams, g) >= 0.5 for g in seen_grams):
                    continue
                extras.append(c)
                seen_grams.append(c.grams)
                if len(extras) >= 3:
                    break
            if extras:
                out.append(_prose_plain(extras))
                out.append("")
            out.append(_closing_line(intent="factual", topic=topic))
            return "\n".join(out).rstrip() + "\n"

    # Code generation: extract code blocks from sources or fall back
    # to built-in templates.
    if intent == "code_generation":
        code_answer = _build_code_answer(
            question, topic, sources, source_meta or [],
        )
        if code_answer:
            return code_answer

    # Document writing: same shape as definitional but with a longer
    # multi-paragraph form.
    if intent == "document":
        doc_answer = _build_document_answer(
            question, topic, definition, chosen, pool, topic_kws,
        )
        if doc_answer:
            return doc_answer

    # Ideation: candidate-driven recommendation answer.
    if intent == "ideation":
        ideation_answer = _build_ideation_answer(
            question, topic, source_meta or [], snippets or [], pool
        )
        if ideation_answer:
            return ideation_answer

    # Enumeration answer: count + structure + member list.
    if intent == "enumeration":
        # Bundle all extracted content as a single corpus for the
        # member extractor; that way a team list scattered across
        # several pages is still picked up.
        all_content = "\n".join(c for _id, _u, c in sources if c)
        enum_answer = _build_enumeration_answer(
            question, topic, topic_kws, pool, snippet_pool, full_pool,
            all_content=all_content,
        )
        if enum_answer:
            return enum_answer

    if not chosen:
        return _wrap_no_results(question, topic)

    return _build_definitional_answer(question, topic, definition, chosen, pool, topic_kws)


# ---------------------------------------------------------------------------
# Per-intent answer builders
# ---------------------------------------------------------------------------

_GENERIC_UNIT_RE = (
    r"(?:件|個|種類|種|つ|社|国|か国|ヶ国|団体|機関|組織|"
    r"企業|箇所|アイテム|プロジェクト|チーム|球団|政党)"
)
_COUNT_PATTERN_GENERIC = re.compile(
    rf"(?:\b|^|\s)(?:全|計|総数|およそ|約)?\s*\d{{1,4}}\s*{_GENERIC_UNIT_RE}"
)
# Group / category cues that suggest a sentence describes structure,
# not just a single instance. Kept generic — these are common
# organizational nouns that appear across many domains.
_GROUP_PATTERN = re.compile(
    r"(リーグ|連盟|協会|組合|連合|同盟|"
    r"地区|本部|支部|支店|支社|系列|グループ|"
    r"カテゴリ|ジャンル|分類|区分|系統)"
)


def _count_pattern_for(item_word: str | None) -> re.Pattern:
    """Build a count regex tied to the question's specific unit noun
    (e.g. 球団 / 政党 / 国). Falls back to the generic alternation
    when no unit was inferred."""
    if item_word:
        return re.compile(
            rf"(?:\b|^|\s)(?:全|計|総数|およそ|約)?\s*\d{{1,4}}\s*{re.escape(item_word)}"
        )
    return _COUNT_PATTERN_GENERIC
_LIST_SEP_RE = re.compile(r"[、，,・]")


def _topic_char_grams(topic: str, n: int = 2) -> set[str]:
    """2-char shingles of the topic, ignoring particles. Useful for
    Japanese where word-level tokenization is unreliable."""
    s = re.sub(r"[\sの・,、]", "", topic)
    return {s[i : i + n] for i in range(len(s) - n + 1)} if len(s) >= n else {s}


def _is_on_topic(sent: str, topic: str, topic_kws: set[str]) -> bool:
    if not topic:
        return True
    if topic in sent:
        return True
    # Count distinct topic keyword/bigram hits.
    hits = sum(1 for k in topic_kws if k in sent)
    if hits >= 2:
        return True
    # Char-gram coverage fallback for when only one keyword overlaps.
    grams = _topic_char_grams(topic)
    if grams:
        sent_grams = {sent[i : i + 2] for i in range(len(sent) - 1)}
        coverage = len(grams & sent_grams) / len(grams)
        if coverage >= 0.25:
            return True
    return False


def _build_enumeration_answer(
    question: str,
    topic: str,
    topic_kws: set[str],
    pool: list[_Cand],
    snippet_pool: list[_Cand],
    full_pool: list[_Cand],
    all_content: str = "",
) -> str | None:
    # Item-word inferred from the question, used to constrain which
    # number+unit phrases count as a structural signal (球団 question
    # shouldn't match "35,000人" as a count).
    item_word = _pick_item_word(question, topic)
    enum_count_re = _count_pattern_for(item_word)

    def _is_on_topic_enum(s: str) -> bool:
        if _is_on_topic(s, topic, topic_kws):
            return True
        if enum_count_re.search(s) and _GROUP_PATTERN.search(s):
            return True
        return False

    on_topic = [c for c in pool if _is_on_topic_enum(c.sentence)]
    if not on_topic:
        return None

    # 1) Definition / overview slot. Prefer sentences that themselves
    # describe the entity *and* say something about its structure
    # (e.g., contain 「統括」「機構」「全体」or a count + group).
    overview: _Cand | None = None
    overview_pref = re.compile(r"(統括|機構|全体|構成|分かれ|運営|総称)")
    for c in on_topic:
        if overview_pref.search(c.sentence) and (
            _is_definition(topic, c.sentence)
            or enum_count_re.search(c.sentence)
        ):
            overview = c
            break
    if overview is None:
        # Fall back to any sentence that looks like a definition.
        for c in snippet_pool + full_pool:
            if not _is_on_topic(c.sentence, topic, topic_kws):
                continue
            if _is_definition(topic, c.sentence):
                overview = c
                break
    if overview is None and on_topic:
        overview = on_topic[0]

    # 2) Count + structure: prefer sentences with both a count pattern
    # AND a group/league pattern. Reject rhetorical questions (なぜ〜
    # だろう / 〜のですか) — they technically contain the count word
    # but don't STATE the fact.
    interrogative_re = re.compile(
        r"(\?$|？$|なぜ.*(?:だろう|でしょう|の?でしょうか)|"
        r"でしょうか|なぜ.*(?:しか|だけ)|.*ですか$|.*ますか$)"
    )

    def _ok_count(c: _Cand) -> bool:
        s = c.sentence.strip()
        if interrogative_re.search(s):
            return False
        return True

    count_re = _count_pattern_for(item_word)
    structured: list[_Cand] = []
    counted: list[_Cand] = []
    for c in on_topic:
        if not _ok_count(c):
            continue
        has_count = bool(count_re.search(c.sentence))
        has_group = bool(_GROUP_PATTERN.search(c.sentence))
        if has_count and has_group:
            structured.append(c)
        elif has_count:
            counted.append(c)

    # 3) List-bearing sentences (member listings, comma-separated).
    # Avoid pulling in research / methodology paragraphs.
    methodology_re = re.compile(
        r"(調査|分析|捉え|考察|レポート|論文|研究|まとめました|横断的)"
    )
    list_cands: list[_Cand] = []
    for c in on_topic:
        if methodology_re.search(c.sentence):
            continue
        seps = len(_LIST_SEP_RE.findall(c.sentence))
        if seps >= 4 and len(c.sentence) >= 40:
            list_cands.append(c)
    list_cands.sort(key=lambda c: -len(_LIST_SEP_RE.findall(c.sentence)))

    # 4) Other useful facts about the topic.
    used_ids = {id(x) for x in [overview] + structured + counted + list_cands if x is not None}
    detail_cands = [c for c in on_topic if id(c) not in used_ids]

    # ---- assemble ----
    seen: list[set[str]] = []

    def _take(cands: list[_Cand], limit: int) -> list[_Cand]:
        out: list[_Cand] = []
        for c in cands:
            if any(_jaccard(c.grams, g) >= 0.5 for g in seen):
                continue
            seen.append(c.grams)
            out.append(c)
            if len(out) >= limit:
                break
        return out

    declarative_count = detect_count_phrase(all_content, item_word=item_word)

    # Generic list extraction — bullet blocks + comma-separated
    # enumerations from anywhere in the corpus.
    member_names = extract_list_items(all_content)

    # Sentences that look like enumerations of members.
    list_sentences = find_member_list_sentences(all_content)

    md: list[str] = []

    # Lead paragraph — single conversational sentence opening.
    if overview:
        seen.append(overview.grams)
        md.append(overview.sentence.strip())
        md.append("")
    elif declarative_count:
        md.append(declarative_count)
        md.append("")

    # Count / structure paragraph — surfaced as a plain sentence.
    if declarative_count or structured or counted:
        if structured and (not overview or structured[0].sentence != overview.sentence):
            md.append(structured[0].sentence.strip())
        elif declarative_count and (not overview or declarative_count != overview.sentence):
            md.append(declarative_count)
        elif counted and (not overview or counted[0].sentence != overview.sentence):
            md.append(counted[0].sentence.strip())
        md.append("")

    # We surface a list section ONLY when extraction yielded enough
    # plausible items. Fewer than 3 means our heuristics didn't find
    # a clean enumeration in the search content — and showing 1-2 raw
    # fragments tends to confuse readers more than help them.
    if len(member_names) >= 3:
        md.append("**主な項目**")
        for n in member_names[:14]:
            md.append(f"- {n}")
        md.append("")
    elif not (declarative_count or structured or counted or overview):
        # No structural signal at all — be honest about it.
        md.append(
            "Web検索結果からは網羅的な一覧を抽出できませんでした。"
            "より具体的なキーワード（例: 公式名称や英語表記）を含めて"
            "再度お試しください。"
        )
        md.append("")

    # If we have list-shaped sentences but not enough cleanly-extracted
    # items, surface one sentence verbatim so the user still sees the
    # full enumeration as it appeared in the source.
    if not member_names and list_sentences:
        for ls in list_sentences[:1]:
            md.append(ls)
            md.append("")

    md.append(_closing_line(intent="enumeration", topic=topic))
    return "\n".join(md).rstrip() + "\n"


def _pick_item_word(question: str, topic: str) -> str:
    """Pick the most plausible 'unit' noun for a count statement."""
    for w in ("球団", "チーム", "政党", "都道府県", "国", "ヶ国",
              "言語", "種類", "メンバー", "加盟", "社", "組織"):
        if w in question or w in topic:
            return w
    return "件"


def _build_definitional_answer(
    question: str,
    topic: str,
    definition: _Cand | None,
    chosen: list[_Cand],
    pool: list[_Cand],
    topic_kws: set[str],
) -> str:
    """Conversational, Claude-chat-style definitional answer.

    Layout:
      - Lead sentence: the definition.
      - Body paragraph: 2-4 facts stitched into prose with connectives.
      - Optional bullet list of distinct features.
      - Friendly closing line.
    """
    md: list[str] = []

    if definition:
        md.append(definition.sentence.strip())
        md.append("")

    rest = [c for c in chosen if c is not definition]
    if rest:
        # Compose a flowing paragraph (no bullets) for the first 3-4
        # complementary facts. Connectives glue them naturally.
        md.append(_prose_plain(rest[:4]))
        md.append("")

    # Related observations as a short bullet list — only if we have
    # genuinely new facts beyond what's in `chosen`.
    related: list[_Cand] = []
    seen_grams = [c.grams for c in chosen]
    for c in pool:
        if c in chosen:
            continue
        if c.score <= 0:
            break
        if not _is_on_topic(c.sentence, topic, topic_kws):
            continue
        if any(_jaccard(c.grams, g) >= 0.5 for g in seen_grams):
            continue
        related.append(c)
        seen_grams.append(c.grams)
        if len(related) >= 3:
            break
    if related:
        md.append("**補足**")
        for c in related:
            md.append(f"- {c.sentence.strip()}")
        md.append("")

    md.append(_closing_line(intent="definitional", topic=topic))
    return "\n".join(md).rstrip() + "\n"


def _prose_plain(cands: list[_Cand]) -> str:
    """Like `_prose` but without inline citation chips — closer to
    Claude's chat style, where the prose flows uninterrupted."""
    if not cands:
        return ""
    parts: list[str] = []
    for i, c in enumerate(cands):
        sent = c.sentence.strip()
        if not sent.endswith(("。", ".", "．", "！", "?", "？")):
            sent = sent + "。"
        connective = _CONNECTIVES[min(i, len(_CONNECTIVES) - 1)] if i > 0 else ""
        parts.append(f"{connective}{sent}")
    return "".join(parts)


# ---------------------------------------------------------------------------
# Conversational scaffolding helpers
# ---------------------------------------------------------------------------

def _intro_line(intent: str, topic: str) -> str:
    if intent == "ideation":
        return f"承知しました！「{topic}」のアイデアを、Web検索から候補を集めて整理しました。"
    if intent == "enumeration":
        return (f"「{topic}」について、Webから事実関係を整理します。"
                "件数や構成、内訳が分かるよう順を追って説明します。")
    if intent == "factual":
        return f"ご質問の「{topic}」について、Webで裏付けの取れる数値を抽出してお答えします。"
    if intent == "howto":
        return f"「{topic}」の手順について、Web検索の結果を整理してご説明します。"
    if intent == "comparison":
        return f"「{topic}」の比較について、両者の違いを整理してお答えします。"
    return (f"ご質問の「{topic}」について、複数のWebソースから抽出・検証した内容を"
            "対話形式でまとめてお伝えします。")


def _closing_line(intent: str, topic: str) -> str:
    if intent == "ideation":
        return ("お好みや今日の気分があれば、簡単 / がっつり / 健康 など"
                "方向性を教えていただければさらに絞り込めます。")
    if intent == "enumeration":
        return "気になる項目や深掘りしたい点があれば教えてください。"
    if intent == "factual":
        return "他にも周辺情報など気になる点があれば教えてください。"
    if intent == "code_generation":
        return "別の言語や追加機能の実装が必要であれば教えてください。"
    return "他に気になる点があれば気軽にお聞きください。"


# Connectives used to chain sentences into a flowing paragraph.
_CONNECTIVES = ["", "また、", "さらに、", "加えて、", "一方で、", "なお、"]


def _prose(cands: list[_Cand], lead: str = "") -> str:
    """Stitch candidate sentences into one paragraph with citations.

    We attach a different connective to each subsequent sentence to
    avoid the disjointed feel of bare bullet lists. Each fact keeps its
    own [#N] citation chip.
    """
    if not cands:
        return lead
    parts: list[str] = []
    if lead:
        parts.append(lead)
    for i, c in enumerate(cands):
        sent = c.sentence.strip()
        if not sent.endswith(("。", ".", "．", "！", "?", "？")):
            sent = sent + "。"
        connective = _CONNECTIVES[min(i, len(_CONNECTIVES) - 1)] if i > 0 else ""
        parts.append(f"{connective}{sent} [#{c.sid}]")
    return "".join(parts)


def _build_code_answer(
    question: str,
    topic: str,
    sources: list[tuple[int, str, str]],
    source_meta: list[dict],
) -> str | None:
    """Generate a sample-code answer.

    1. Detect target language from the question.
    2. Pull code blocks out of fetched sources.
    3. Fall back to a built-in template if extraction yields nothing
       useful (or if the user clearly asked for "Hello World" style).
    4. Render as a short conversational intro + a fenced code block +
       a one-line usage tip.
    """
    language = language_from_question(question)
    code_blocks = extract_all_code(sources)

    # Filter blocks: prefer same-language matches, drop very short
    # fragments, prefer ones that look "complete" (have function/class).
    if language:
        same_lang = [b for b in code_blocks if b.language == language]
        if same_lang:
            code_blocks = same_lang

    # Score: longer = better up to a point, has imports/main = better.
    def _score(b) -> float:
        s = b.code
        score = min(len(s.splitlines()), 30)
        if any(k in s for k in ("import ", "package ", "include", "require(")):
            score += 5
        if any(k in s for k in ("def main", "func main", "if __name__", "function main")):
            score += 5
        return score

    code_blocks.sort(key=lambda b: -_score(b))

    chosen = code_blocks[0] if code_blocks else None

    # Fall back to a built-in template if nothing worth emitting.
    if not chosen or len(chosen.code.splitlines()) < 3:
        tmpl = find_template(language or "python", topic)
        if tmpl:
            code, lang = tmpl
            chosen = type("CodeBlock", (), {"code": code, "language": lang, "source_id": 0})()

    if not chosen:
        return (
            f"申し訳ありません。「{topic}」に該当するサンプルコードを"
            "Web検索結果からも内蔵テンプレートからも見つけられませんでした。"
            "言語名（例: Python / JavaScript）や具体的なやりたいこと"
            "（例: 「FastAPIでHello World」）を含めて再度お試しください。\n"
        )

    lang = chosen.language or language or "python"
    md: list[str] = []
    md.append(
        f"「{topic}」のサンプルコードをご用意しました。"
        f"以下のコードはそのまま貼り付けて動作確認できます。"
    )
    md.append("")
    md.append(f"```{lang}")
    md.append(chosen.code.rstrip())
    md.append("```")
    md.append("")
    # Quick usage hint per language.
    hint = _code_usage_hint(lang, chosen.code)
    if hint:
        md.append(hint)
        md.append("")
    md.append(_closing_line(intent="code_generation", topic=topic))
    return "\n".join(md).rstrip() + "\n"


def _code_usage_hint(language: str, code: str) -> str:
    if language == "python":
        if "from fastapi" in code or "FastAPI(" in code:
            return ("実行例: `pip install fastapi uvicorn` のあと "
                    "`uvicorn main:app --reload` で http://127.0.0.1:8000 に起動します。")
        if "from flask" in code or "Flask(" in code:
            return "実行例: `pip install flask` のあと `python main.py` で起動します。"
        return "実行例: `python main.py` で実行できます。"
    if language == "javascript":
        if "express" in code:
            return "実行例: `npm install express` のあと `node main.js` で起動します。"
        return "実行例: `node main.js` で実行できます。"
    if language == "go":
        return "実行例: `go run main.go` で実行できます。"
    if language == "rust":
        return "実行例: `cargo run` で実行できます。"
    return ""


def _build_document_answer(
    question: str,
    topic: str,
    definition: _Cand | None,
    chosen: list[_Cand],
    pool: list[_Cand],
    topic_kws: set[str],
) -> str | None:
    """Multi-paragraph long-form answer suitable for "資料を作って" type
    requests. Same source data, longer prose, headed sections."""
    if not (definition or chosen):
        return None

    md: list[str] = []
    md.append(f"# {topic}")
    md.append("")

    # Intro paragraph.
    if definition:
        md.append(definition.sentence.strip())
        md.append("")

    # Section: 概要・特徴
    feats = [c for c in chosen if c is not definition]
    if feats:
        md.append("## 概要・特徴")
        md.append(_prose_plain(feats[:4]))
        md.append("")

    # Section: 関連情報
    related: list[_Cand] = []
    seen_grams = [c.grams for c in chosen]
    for c in pool:
        if c in chosen:
            continue
        if c.score <= 0:
            break
        if not _is_on_topic(c.sentence, topic, topic_kws):
            continue
        if any(_jaccard(c.grams, g) >= 0.5 for g in seen_grams):
            continue
        related.append(c)
        seen_grams.append(c.grams)
        if len(related) >= 5:
            break
    if related:
        md.append("## 補足・参考情報")
        for c in related:
            md.append(f"- {c.sentence.strip()}")
        md.append("")

    md.append("## まとめ")
    md.append(
        f"以上が「{topic}」に関するWeb検索結果から抽出した情報です。"
        f"具体的な事例や追加データが必要であれば、対象を絞ってお知らせください。"
    )
    md.append("")
    return "\n".join(md).rstrip() + "\n"


def _build_ideation_answer(
    question: str,
    topic: str,
    source_meta: list[dict],
    snippets: list[tuple[int, str]],
    pool: list[_Cand],
) -> str | None:
    """Conversational recommendation answer.

    Strategy:
      1. Pull candidate names from search-result titles + snippet
         enumerations (rule-based — see candidate_extractor).
      2. Pair each candidate with a one-line description from its
         source snippet.
      3. Render as a chat-like list of suggestions with friendly framing
         and a closing nudge that invites further filtering.
    """
    candidates = extract_from_sources(source_meta, snippets, top_k=6, topic=topic)
    if not candidates:
        return None

    md: list[str] = []
    md.append(f"「{topic}」のアイデアをいくつかご提案します。")
    md.append("")

    md.append("**おすすめ候補**")
    for c in candidates:
        # Avoid the verbose "検索結果上位で..." filler — only show a
        # description if it's actually useful.
        if c.description and len(c.description) > 8:
            desc = _short_description(c.description)
            md.append(f"- {c.name} — {desc}")
        else:
            md.append(f"- {c.name}")
    md.append("")

    md.append("**選び方のヒント**")
    md.append(_ideation_tips(topic, candidates))
    md.append("")

    md.append(_closing_line(intent="ideation", topic=topic))
    return "\n".join(md).rstrip() + "\n"


def _ideation_intro_paragraph(topic: str, cands: list[Candidate]) -> str:
    names = "、".join(c.name for c in cands[:3])
    if not names:
        return f"「{topic}」に関連する候補をいくつかピックアップしてみました。"
    return (
        f"Web検索の結果から、特に多くのサイトで紹介されていた「{names}」をはじめ、"
        f"合計 {len(cands)} 件の候補を整理しました。それぞれ簡単にご紹介します。"
    )


def _short_description(snippet: str) -> str:
    s = snippet.strip()
    # Take the first sentence-ish piece, max ~120 chars.
    s = re.split(r"[。．\n]", s, maxsplit=1)[0]
    if len(s) > 120:
        s = s[:120] + "…"
    return s.strip()


def _ideation_tips(topic: str, cands: list[Candidate]) -> str:
    """Generic, topic-agnostic decision-making hints."""
    return (
        "・**自分の優先軸**を決めると選びやすいです（例: 速度 / コスト / 手間 / 好み）。\n"
        "・**実例や評価**を見たい場合は、候補名 + 「口コミ」「事例」で再検索すると深掘りできます。\n"
        "・**比較表**が欲しい場合は『候補A vs 候補B』のように再質問してください。"
    )


def _wrap_no_results(question: str, topic: str) -> str:
    return (
        f"### {topic} について\n\n"
        f"**ご質問**: 「{question.strip()}」\n\n"
        "申し訳ありません。Webから十分な情報を抽出できませんでした。"
        "別のキーワード（例: より具体的な名称、英語表記、関連する用語）でお試しいただけますか？"
    )


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)
