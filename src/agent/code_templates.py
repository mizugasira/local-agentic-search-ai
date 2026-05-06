"""Per-language Hello-World fallback snippets.

These are *language* defaults, not topic-specific knowledge — they're
used only when web search yields no usable code block AND the user
explicitly asked for code in a particular language. Anything more
specific (frameworks, libraries) should come from the search results.
"""
from __future__ import annotations


_HELLO: dict[str, str] = {
    "python":     'print("Hello, World!")\n',
    "javascript": 'console.log("Hello, World!");\n',
    "typescript": 'console.log("Hello, World!");\n',
    "go":         'package main\n\nimport "fmt"\n\nfunc main() {\n    fmt.Println("Hello, World!")\n}\n',
    "rust":       'fn main() {\n    println!("Hello, World!");\n}\n',
    "java":       'public class Main {\n    public static void main(String[] args) {\n        System.out.println("Hello, World!");\n    }\n}\n',
    "csharp":     'using System;\n\nclass Program {\n    static void Main() {\n        Console.WriteLine("Hello, World!");\n    }\n}\n',
    "ruby":       'puts "Hello, World!"\n',
    "php":        '<?php\necho "Hello, World!";\n',
    "shell":      '#!/usr/bin/env bash\necho "Hello, World!"\n',
}


def find_template(language: str, topic: str) -> tuple[str, str] | None:
    """Return a (code, language) Hello-World fallback for the given
    language, or None if no template is available.

    `topic` is accepted but unused — we deliberately don't ship
    framework- or topic-specific templates here. Web search is the
    authoritative source for anything beyond a basic stub.
    """
    if not language:
        return None
    code = _HELLO.get(language)
    if code is None:
        return None
    return code, language
