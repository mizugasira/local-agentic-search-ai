"""Corpus loading utilities for pre-training the local LLM.

Drop plain text files (.txt, .md) into the `data/` directory. They will
be concatenated and tokenized. For getting started without a corpus,
`bootstrap_sample()` will write a small public-domain text snippet so
training can be smoke-tested.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

from config import DATA_DIR


SAMPLE_TEXT = (
    "AIエージェントは、ユーザーの問いに対して必要な情報を能動的に集め、"
    "複数の情報源を比較しながら回答を構築するソフトウェアです。"
    "Just-in-time探索とは、推論の途中で必要になった情報を都度取りに行く"
    "戦略を指します。これに対して事前に索引化された知識ベースを参照する"
    "方式は静的検索と呼ばれます。\n\n"
    "An AI agent gathers information on demand. By cross-referencing "
    "multiple sources concurrently it can highlight where they agree "
    "and where they disagree, improving transparency and accuracy.\n"
)


def bootstrap_sample(path: Path | None = None) -> Path:
    path = path or (DATA_DIR / "sample.txt")
    if not path.exists():
        path.write_text(SAMPLE_TEXT, encoding="utf-8")
    return path


def iter_text_files(data_dir: Path = DATA_DIR) -> Iterable[Path]:
    for p in sorted(data_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in {".txt", ".md"}:
            yield p


def load_corpus(data_dir: Path = DATA_DIR) -> str:
    files = list(iter_text_files(data_dir))
    if not files:
        bootstrap_sample(data_dir / "sample.txt")
        files = list(iter_text_files(data_dir))
    chunks: list[str] = []
    for f in files:
        try:
            chunks.append(f.read_text(encoding="utf-8", errors="replace"))
        except Exception as e:
            print(f"[data] skip {f}: {e}")
    return "\n\n".join(chunks)


def encode_to_array(text: str, tokenizer) -> np.ndarray:
    ids = tokenizer.encode(text, add_special=False)
    return np.array(ids, dtype=np.int64)


def get_batch(data: np.ndarray, block_size: int, batch_size: int, device: str):
    import torch

    ix = np.random.randint(0, len(data) - block_size - 1, size=batch_size)
    x = np.stack([data[i : i + block_size] for i in ix])
    y = np.stack([data[i + 1 : i + 1 + block_size] for i in ix])
    x_t = torch.from_numpy(x).to(device, non_blocking=True)
    y_t = torch.from_numpy(y).to(device, non_blocking=True)
    return x_t, y_t
