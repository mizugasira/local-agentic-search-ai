"""Byte-level BPE tokenizer implemented from scratch.

Inspired by the GPT-2 tokenizer scheme: text is encoded to UTF-8 bytes,
each byte mapped to a printable unicode char, then pair-merges are
learned greedily from a corpus. No external tokenizers are imported.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterable

import regex as re  # supports \p{L}, \p{N} unicode property classes


SPECIAL_TOKENS = {
    "<pad>": 0,
    "<bos>": 1,
    "<eos>": 2,
    "<unk>": 3,
    "<user>": 4,
    "<assistant>": 5,
    "<system>": 6,
    "<sep>": 7,
}

# GPT-2 style pretokenizer regex
PAT = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
    re.UNICODE,
)


def _bytes_to_unicode() -> dict[int, str]:
    """Reversible mapping of UTF-8 bytes -> printable unicode chars."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


BYTE_ENCODER = _bytes_to_unicode()
BYTE_DECODER = {v: k for k, v in BYTE_ENCODER.items()}


def _get_pairs(word: tuple[str, ...]) -> set[tuple[str, str]]:
    return {(word[i], word[i + 1]) for i in range(len(word) - 1)}


class BPETokenizer:
    def __init__(self) -> None:
        self.encoder: dict[str, int] = {}
        self.decoder: dict[int, str] = {}
        self.bpe_ranks: dict[tuple[str, str], int] = {}
        self.special_tokens: dict[str, int] = dict(SPECIAL_TOKENS)
        self.cache: dict[str, list[str]] = {}

    # ------------------------------------------------------------------
    # Properties / shortcuts
    # ------------------------------------------------------------------
    @property
    def vocab_size(self) -> int:
        return len(self.encoder)

    @property
    def pad_id(self) -> int:
        return self.special_tokens["<pad>"]

    @property
    def bos_id(self) -> int:
        return self.special_tokens["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.special_tokens["<eos>"]

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def train(self, texts: Iterable[str], vocab_size: int = 8000, min_freq: int = 2) -> None:
        """Learn BPE merges from a text corpus."""
        # Initialize vocabulary with special tokens + 256 byte symbols.
        self.encoder = dict(self.special_tokens)
        next_id = max(self.special_tokens.values()) + 1
        for b in range(256):
            ch = BYTE_ENCODER[b]
            if ch not in self.encoder:
                self.encoder[ch] = next_id
                next_id += 1

        # Pre-tokenize corpus and convert to byte-level chars.
        word_freqs: Counter[tuple[str, ...]] = Counter()
        for text in texts:
            for match in PAT.findall(text):
                token = "".join(BYTE_ENCODER[b] for b in match.encode("utf-8"))
                word_freqs[tuple(token)] += 1

        merges: list[tuple[str, str]] = []
        while len(self.encoder) < vocab_size:
            pair_freqs: Counter[tuple[str, str]] = Counter()
            for word, freq in word_freqs.items():
                for pair in _get_pairs(word):
                    pair_freqs[pair] += freq
            if not pair_freqs:
                break
            best_pair, best_freq = pair_freqs.most_common(1)[0]
            if best_freq < min_freq:
                break
            merged = "".join(best_pair)
            if merged in self.encoder:
                # Already present; pick next pair.
                pair_freqs.pop(best_pair, None)
                if not pair_freqs:
                    break
                best_pair, _ = pair_freqs.most_common(1)[0]
                merged = "".join(best_pair)
                if merged in self.encoder:
                    break
            self.encoder[merged] = next_id
            next_id += 1
            merges.append(best_pair)

            # Apply merge to all words.
            new_word_freqs: Counter[tuple[str, ...]] = Counter()
            a, b = best_pair
            for word, freq in word_freqs.items():
                new_word: list[str] = []
                i = 0
                while i < len(word):
                    if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                        new_word.append(merged)
                        i += 2
                    else:
                        new_word.append(word[i])
                        i += 1
                new_word_freqs[tuple(new_word)] += freq
            word_freqs = new_word_freqs

        self.bpe_ranks = {pair: i for i, pair in enumerate(merges)}
        self.decoder = {i: tok for tok, i in self.encoder.items()}
        self.cache.clear()

    # ------------------------------------------------------------------
    # Encode / Decode
    # ------------------------------------------------------------------
    def _bpe(self, token: str) -> list[str]:
        if token in self.cache:
            return self.cache[token]
        word = tuple(token)
        if len(word) <= 1:
            self.cache[token] = list(word)
            return list(word)
        pairs = _get_pairs(word)
        while True:
            ranked = [(self.bpe_ranks.get(p, float("inf")), p) for p in pairs]
            min_rank, bigram = min(ranked, key=lambda x: x[0])
            if min_rank == float("inf"):
                break
            a, b = bigram
            new_word: list[str] = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    new_word.append(a + b)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = _get_pairs(word)
        self.cache[token] = list(word)
        return list(word)

    def encode(self, text: str, add_special: bool = False) -> list[int]:
        ids: list[int] = []
        if add_special:
            ids.append(self.bos_id)
        for match in PAT.findall(text):
            byte_str = "".join(BYTE_ENCODER[b] for b in match.encode("utf-8"))
            for sub in self._bpe(byte_str):
                ids.append(self.encoder.get(sub, self.special_tokens["<unk>"]))
        if add_special:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        special_ids = set(self.special_tokens.values())
        chars: list[str] = []
        for i in ids:
            if skip_special and i in special_ids:
                continue
            tok = self.decoder.get(i, "")
            chars.append(tok)
        text = "".join(chars)
        try:
            return bytes(BYTE_DECODER.get(c, 0) for c in text).decode("utf-8", errors="replace")
        except Exception:
            return text

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        merges = sorted(self.bpe_ranks.items(), key=lambda kv: kv[1])
        data = {
            "encoder": self.encoder,
            "merges": [list(pair) for pair, _ in merges],
            "special_tokens": self.special_tokens,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        tok = cls()
        tok.encoder = {k: int(v) for k, v in data["encoder"].items()}
        tok.bpe_ranks = {tuple(pair): i for i, pair in enumerate(data["merges"])}
        tok.special_tokens = {k: int(v) for k, v in data["special_tokens"].items()}
        tok.decoder = {i: t for t, i in tok.encoder.items()}
        return tok
