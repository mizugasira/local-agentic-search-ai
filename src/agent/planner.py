"""Just-in-time sub-query planner.

The planner classifies the user's intent and emits a small set of
complementary search queries tailored to that intent. Examples:

  Intent          Question                              Sub-queries
  ----------      ----------                            ----------
  definitional    FastAPIとは何か                          FastAPI 概要 / 特徴 / 仕組み
  factual         東京タワーの高さは何メートル              東京タワー 高さ / wikipedia
  enumeration     日本のプロ野球球団は？                  プロ野球 12球団 一覧 / セ・リーグ パ・リーグ
  ideation        今晩の夕食を考えてください              夕食 おすすめ レシピ / メニュー 人気
  howto           XXX のやり方                            XXX 手順 / 使い方 / チュートリアル
  comparison      X と Y の違い                           X Y 違い 比較
"""
from __future__ import annotations

import re
from dataclasses import dataclass


_QUESTION_TAIL = re.compile(
    r"("
    r"とは何ですか|とは何か|について教えて|について|とは|"
    r"はなんですか|はなにですか|は何ですか|は何か|は何|"
    r"を教えて|教えて|ください|を解説|を説明|を比較|"
    r"を考えて|考えて|提案して|提案|案を|アイデア|"
    r"とは\?|\?$|？$|。$"
    r")\s*$"
)
_LEADING_HONORIFIC = re.compile(r"^(ねえ|あの|質問|お聞きしたい|教えて[、,]?\s*)")
_STOPWORDS = {
    "の", "を", "に", "は", "が", "で", "と", "も", "や", "から", "まで",
    "the", "a", "an", "of", "to", "in", "and", "or", "for", "is", "are",
    "what", "how", "why", "who", "when", "where", "which",
}


@dataclass
class SubQuery:
    text: str
    rationale: str


# --------------------------------------------------------------------------
# Intent detection (mirrors synthesizer._classify_intent so callers don't
# need to import both modules).
# --------------------------------------------------------------------------
_IDEATION_TRIGGERS = (
    "考えて", "考えてください", "提案", "提案して", "おすすめ",
    "アイデア", "案を", "案ください", "案下さい",
    "決めて", "選んで", "教えて欲しい",
    "悩んで", "迷っ",
    "何にしよう", "何作ろう", "何食べ",
    "オススメ",
)
_HOWTO_TRIGGERS = (
    "やり方", "方法", "手順", "使い方", "始め方",
    "How to", "how to", "ハウツー",
    "チュートリアル", "セットアップ", "始める",
)
_COMPARISON_TRIGGERS = (
    "違い", "vs", "比較", "どっち", "どちら", "比べ",
)
_CODE_TRIGGERS = (
    "サンプルコード", "サンプル コード", "コードサンプル",
    "コード生成", "コードを生成", "コード出して", "コードを書いて",
    "コードを作", "サンプル書", "プログラム書",
    "実装して", "実装サンプル", "スクリプト書", "スクリプトを書",
    "雛形", "ひな型", "テンプレート",
    "書いてください", "書いて下さい", "書いてみて",
    "generate code", "sample code", "write code", "implement",
)
_DOC_TRIGGERS = (
    "資料を作", "資料作", "資料化", "ドキュメント書", "ドキュメントを書",
    "記事を書", "記事化", "レポート書", "レポートを書",
    "まとめ資料", "報告書",
    "原稿", "draft", "outline",
)
_ENUM_TRIGGERS = (
    "一覧", "リスト",
    "球団", "チーム", "プロチーム",
    "種類", "何種類", "何個", "何種", "何組",
    "何チーム", "何球団", "何社", "何カ国", "何ヶ国", "何か国",
    "いくつ", "どれくらい", "どんな", "何があ", "何が存在",
    "メンバー", "加盟",
)


def _is_factual(question: str) -> bool:
    return bool(re.search(
        r"(高さ|深さ|長さ|人口|面積|誕生日|生年|何年|いつ|どこ|何メートル|何km|"
        r"何キロ|何階|何歳|何円|何度|何個)", question))


def classify_intent(question: str) -> str:
    """One of: code_generation / document / ideation / factual /
    enumeration / howto / comparison / definitional."""
    if any(t in question for t in _CODE_TRIGGERS):
        return "code_generation"
    if any(t in question for t in _DOC_TRIGGERS):
        return "document"
    if any(t in question for t in _IDEATION_TRIGGERS):
        return "ideation"
    if _is_factual(question):
        return "factual"
    if any(t in question for t in _COMPARISON_TRIGGERS):
        return "comparison"
    if any(t in question for t in _ENUM_TRIGGERS):
        return "enumeration"
    if any(t in question for t in _HOWTO_TRIGGERS):
        return "howto"
    return "definitional"


# --------------------------------------------------------------------------
# Topic extraction
# --------------------------------------------------------------------------
def _extract_topic(question: str) -> str:
    """Return the bare topic by stripping interrogative / imperative tails."""
    q = question.strip()
    q = _LEADING_HONORIFIC.sub("", q)
    for _ in range(6):
        new = _QUESTION_TAIL.sub("", q).strip()
        if new == q:
            break
        q = new
    # Strip an explicit verb tail like 「〜を考えて」 / 「〜について」.
    for tail in [
        "について", "を考えて", "を提案", "を比較", "を解説", "を説明",
        "を教えて", "を選んで", "を決めて", "について教えて",
    ]:
        if q.endswith(tail):
            q = q[: -len(tail)].strip()
    return q or question.strip()


def _keywords(text: str) -> list[str]:
    tokens = re.findall(r"[\w぀-ヿ一-鿿]+", text)
    return [t for t in tokens if t.lower() not in _STOPWORDS and len(t) > 1]


# --------------------------------------------------------------------------
# Per-intent sub-query templates
# --------------------------------------------------------------------------
def _ideation_subqueries(topic: str) -> list[tuple[str, str]]:
    """For 'consider X' style questions, fan out to recommendation /
    ranking / list angles so we collect candidate names from titles.

    The angles are intentionally domain-agnostic — no 「料理」/「夕食」
    style branching. Search engines themselves handle topical
    relevance from the topic word.
    """
    return [
        (f"{topic} おすすめ", "おすすめ・人気の候補"),
        (f"{topic} 人気 ランキング", "人気ランキング"),
        (f"{topic} 比較 選び方", "選び方ガイド"),
        (f"{topic} 一覧", "選択肢の一覧"),
    ]


def _factual_subqueries(topic: str) -> list[tuple[str, str]]:
    return [
        (topic, "ユーザー入力そのまま (オリジナルの意図)"),
        (f"{topic} wikipedia", "Wikipedia 由来の集約情報"),
        (f"{topic} 公式 値", "公式・一次情報の取得"),
    ]


def _enum_subqueries(topic: str) -> list[tuple[str, str]]:
    """Build enumeration sub-queries focused on lists / counts /
    Wikipedia. No domain-specific branching."""
    bare = topic.rstrip("はをがでに ").strip()
    return [
        (f"{bare} 一覧", "全件一覧"),
        (f"{bare} 種類 数", "種類・件数"),
        (f"{bare} 構成 仕組み", "構造・成り立ち"),
        (f"{bare} wikipedia", "Wikipedia の集約記事"),
    ]


def _howto_subqueries(topic: str) -> list[tuple[str, str]]:
    return [
        (f"{topic} 手順", "手順・チュートリアル"),
        (f"{topic} 使い方", "使い方"),
        (f"{topic} 入門", "入門ガイド"),
        (f"{topic} 注意点", "注意点・落とし穴"),
    ]


def _comparison_subqueries(topic: str) -> list[tuple[str, str]]:
    return [
        (f"{topic}", "ユーザー入力そのまま"),
        (f"{topic} 違い", "違い・相違点"),
        (f"{topic} メリット デメリット", "メリット/デメリット"),
        (f"{topic} 比較表", "対比表"),
    ]


def _code_subqueries(topic: str) -> list[tuple[str, str]]:
    """For "サンプルコード" / "実装" requests, fetch tutorial pages and
    minimal-example articles likely to contain runnable snippets."""
    bare = topic.rstrip(" 　").strip()
    return [
        (f"{bare} サンプルコード", "サンプルコード"),
        (f"{bare} 実装 例", "実装例"),
        (f"{bare} チュートリアル", "チュートリアル"),
        (f"{bare} hello world", "最小サンプル"),
    ]


def _doc_subqueries(topic: str) -> list[tuple[str, str]]:
    return [
        (f"{topic} 概要", "概要"),
        (f"{topic} 背景 課題", "背景・課題"),
        (f"{topic} 事例", "事例"),
        (f"{topic} 統計 データ", "統計データ"),
    ]


def _definitional_subqueries(topic: str, base: str) -> list[tuple[str, str]]:
    keywords = _keywords(topic)
    head_kw = " ".join(keywords[:4]) if keywords else topic
    return [
        (base, "ユーザー入力そのまま (オリジナルの意図)"),
        (topic, "トピック語のみ"),
        (f"{topic} 概要 特徴", "定義・概要・特徴"),
        (f"{topic} 仕組み 解説", "仕組み・原理"),
        (f"{head_kw} 比較 vs", "対立する観点"),
    ]


def plan_subqueries(question: str, max_subqueries: int = 4) -> list[SubQuery]:
    """Plan diverse sub-queries based on the detected intent."""
    base = question.strip()
    topic = _extract_topic(base)
    intent = classify_intent(base)

    if intent == "ideation":
        angles = _ideation_subqueries(topic)
    elif intent == "factual":
        angles = _factual_subqueries(topic)
    elif intent == "enumeration":
        angles = _enum_subqueries(topic)
    elif intent == "howto":
        angles = _howto_subqueries(topic)
    elif intent == "comparison":
        angles = _comparison_subqueries(topic)
    elif intent == "code_generation":
        angles = _code_subqueries(topic)
    elif intent == "document":
        angles = _doc_subqueries(topic)
    else:
        angles = _definitional_subqueries(topic, base)

    seen: set[str] = set()
    out: list[SubQuery] = []
    for q, why in angles:
        key = re.sub(r"\s+", " ", q.strip().lower())
        if not q or key in seen:
            continue
        seen.add(key)
        out.append(SubQuery(text=q, rationale=why))
        if len(out) >= max_subqueries:
            break
    return out
