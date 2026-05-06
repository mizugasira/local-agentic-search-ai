"""Extract source-code blocks from fetched search results.

Extraction sources, in order of trust:
  1. Fenced ```...``` blocks already preserved in the extracted text.
  2. <pre>/<code> blocks in the original HTML (the search.extractor
     drops most of these so we re-fetch lightly when needed).
  3. Heuristic: contiguous lines of indented / symbol-heavy code in
     plain text.

We also infer the language hint from the user question and from
keywords in the surrounding text (Python / JavaScript / Go / ...).
"""
from __future__ import annotations

import re
from dataclasses import dataclass


_FENCE_RE = re.compile(r"```(\w+)?\s*\n([\s\S]*?)```", re.MULTILINE)


# Language detection — checked in order so more-specific names match
# before more-generic ones (TypeScript before JavaScript before Java).
# We use `(?<![A-Za-z])` / `(?![A-Za-z])` instead of `\b` because Python
# regex `\b` treats Japanese chars as word characters under UNICODE,
# breaking Latin↔Japanese transitions like "Pythonで".
_LANGUAGE_PATTERNS = [
    ("typescript", re.compile(r"(?<![A-Za-z])TypeScript(?![A-Za-z])|typescript")),
    ("javascript", re.compile(r"(?<![A-Za-z])JavaScript(?![A-Za-z])|javascript|Node\.js|(?<![A-Za-z])Node(?![A-Za-z])")),
    ("python",     re.compile(r"(?<![A-Za-z])Python(?![A-Za-z])|python")),
    ("go",         re.compile(r"(?<![A-Za-z])Golang(?![A-Za-z])|Go言語|(?<![A-Za-z])Go(?:で|の|に|を|から|サンプル|コード|プログラム|スクリプト|[\s.])")),
    ("rust",       re.compile(r"(?<![A-Za-z])Rust(?![A-Za-z])|rust(?![A-Za-z])")),
    ("java",       re.compile(r"(?<![A-Za-z])Java(?!Script)(?![A-Za-z])")),
    ("csharp",     re.compile(r"(?<![A-Za-z])C#|(?<![A-Za-z])Csharp(?![A-Za-z])|(?<![A-Za-z])C\sシャープ")),
    ("ruby",       re.compile(r"(?<![A-Za-z])Ruby(?![A-Za-z])|ruby(?![A-Za-z])|Rails")),
    ("php",        re.compile(r"(?<![A-Za-z])PHP(?![A-Za-z])|<\?php")),
    ("shell",      re.compile(r"(?<![A-Za-z])Bash(?![A-Za-z])|bash|shell|シェル")),
    ("html",       re.compile(r"<html|<!DOCTYPE|<div")),
    ("sql",        re.compile(r"(?<![A-Za-z])SELECT\s|(?<![A-Za-z])SQL(?![A-Za-z])|INSERT\s+INTO")),
]


# Body-level keyword presence — used when we have to GUESS the language
# of an unlabeled extracted code block. Distinct from the question
# detector above.
_LANG_BODY_HINTS = {
    "python":     ("def ", "import ", "from ", "@app", "if __name__"),
    "javascript": ("function ", "const ", "let ", "var ", "=>", "console.log"),
    "go":         ("package main", "func ", "fmt.", ":="),
    "rust":       ("fn main", "let mut", "println!"),
    "java":       ("public class", "public static void"),
    "ruby":       ("puts ", "def ", "end"),
    "php":        ("<?php", "echo "),
    "shell":      ("#!/bin/", "echo ", "$("),
}


@dataclass
class CodeBlock:
    code: str
    language: str = ""
    source_id: int = 0


def language_from_question(question: str) -> str:
    """Detect a language tag from the user's question, checking
    specific patterns in order (longer / more discriminating first)."""
    for tag, pat in _LANGUAGE_PATTERNS:
        if pat.search(question or ""):
            return tag
    return ""


def _detect_language_from_body(code: str) -> str:
    """Guess the language of an extracted code block from its body
    (used when the fenced ``` block has no language tag)."""
    if not code:
        return ""
    score: dict[str, int] = {}
    for lang, hints in _LANG_BODY_HINTS.items():
        score[lang] = sum(1 for h in hints if h in code)
    best = max(score.items(), key=lambda kv: kv[1])
    return best[0] if best[1] > 0 else ""


def extract_fenced(content: str, source_id: int = 0) -> list[CodeBlock]:
    out: list[CodeBlock] = []
    for m in _FENCE_RE.finditer(content or ""):
        lang = (m.group(1) or "").lower()
        code = m.group(2).rstrip()
        if 2 <= len(code.splitlines()) <= 200:
            out.append(CodeBlock(code=code, language=lang, source_id=source_id))
    return out


# Heuristic fallback: lines that look like code based on punctuation.
_CODE_LINE_HINT = re.compile(
    r"(^[\t ]{2,}|"                  # indented
    r"(?:def |class |import |from |"
    r"function |const |let |var |"
    r"public |private |func |fn |"
    r"#include|using namespace|"
    r"@app|@router|@router\.|@bp|"
    r"if __name__|return |async )|"
    r"[{};=()\[\]]|"
    r"\s*//|^\s*#\s*\w)"
)


def extract_heuristic(content: str, source_id: int = 0) -> list[CodeBlock]:
    """Find chunks of consecutive code-shaped lines."""
    if not content:
        return []
    out: list[CodeBlock] = []
    lines = content.split("\n")
    buf: list[str] = []

    def flush(buf: list[str]) -> None:
        if len(buf) >= 4:
            code = "\n".join(buf)
            if any(
                k in code
                for k in (
                    "def ", "import ", "class ",
                    "function", "const ", "let ", "var ",
                    "func ", "fn ", "public ", "private ",
                    "@app", "package main",
                )
            ):
                lang = _detect_language_from_body(code)
                out.append(CodeBlock(code=code, language=lang, source_id=source_id))

    for line in lines:
        if _CODE_LINE_HINT.search(line):
            buf.append(line)
        else:
            if buf:
                flush(buf)
                buf = []
    if buf:
        flush(buf)
    return out


def extract_all(sources: list[tuple[int, str, str]]) -> list[CodeBlock]:
    """Pull code blocks from every source's content."""
    out: list[CodeBlock] = []
    for sid, _url, content in sources:
        out.extend(extract_fenced(content, source_id=sid))
        out.extend(extract_heuristic(content, source_id=sid))
    # Dedup via the first 100 chars of each block.
    seen: set[str] = set()
    unique: list[CodeBlock] = []
    for b in out:
        key = b.code[:100]
        if key in seen:
            continue
        seen.add(key)
        unique.append(b)
    return unique
