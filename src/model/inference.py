"""Inference engine wrapping the local GPT model.

If a trained checkpoint is unavailable, the engine falls back to an
extractive responder that synthesizes answers from search context. This
keeps the system useful while the model is still being trained.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Iterator

import torch

from config import CONFIG, device
from .tokenizer import BPETokenizer
from .transformer import GPT, GPTConfig


class InferenceEngine:
    def __init__(
        self,
        checkpoint_path: Path | None = None,
        tokenizer_path: Path | None = None,
    ) -> None:
        self.device = device()
        self.lock = threading.Lock()
        self.tokenizer: BPETokenizer | None = None
        self.model: GPT | None = None
        self._loaded = False
        self.checkpoint_path = checkpoint_path or CONFIG.checkpoint_path
        self.tokenizer_path = tokenizer_path or CONFIG.tokenizer_path
        self._try_load()

    # ------------------------------------------------------------------
    def _try_load(self) -> None:
        if not Path(self.tokenizer_path).exists() or not Path(self.checkpoint_path).exists():
            return
        try:
            self.tokenizer = BPETokenizer.load(self.tokenizer_path)
            ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
            cfg_dict = ckpt.get("model_config", {})
            cfg = GPTConfig(**cfg_dict) if cfg_dict else GPTConfig(
                vocab_size=self.tokenizer.vocab_size,
                block_size=CONFIG.model.block_size,
                n_layer=CONFIG.model.n_layer,
                n_head=CONFIG.model.n_head,
                n_embd=CONFIG.model.n_embd,
                dropout=0.0,
                bias=CONFIG.model.bias,
            )
            self.model = GPT(cfg).to(self.device)
            self.model.load_state_dict(ckpt["model_state"])
            self.model.eval()
            self._loaded = True
        except Exception as e:
            print(f"[inference] failed to load checkpoint: {e}")
            self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    # ------------------------------------------------------------------
    def stream_generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.85,
        top_k: int = 40,
        top_p: float = 0.95,
    ) -> Iterator[str]:
        """Yield decoded text fragments as the model produces tokens."""
        if not self._loaded or self.model is None or self.tokenizer is None:
            yield from self._fallback_stream(prompt)
            return

        with self.lock:
            ids = self.tokenizer.encode(prompt, add_special=True)
            x = torch.tensor([ids], dtype=torch.long, device=self.device)
            buffer: list[int] = []
            for tok in self.model.generate(
                x,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                eos_token_id=self.tokenizer.eos_id,
            ):
                buffer.append(tok)
                # Decode incrementally; avoid breaking multi-byte chars.
                text = self.tokenizer.decode(buffer, skip_special=True)
                if text and not text.endswith("�"):
                    yield text
                    buffer = []
            if buffer:
                yield self.tokenizer.decode(buffer, skip_special=True)

    # ------------------------------------------------------------------
    def _fallback_stream(self, prompt: str) -> Iterator[str]:
        """Extractive fallback used when no trained model is available.

        It expects a prompt produced by the agent that contains a
        'CONTEXT:' section followed by snippets, and a 'QUESTION:'
        section. We extract the most relevant sentences and stream them.
        """
        question, snippets = _split_prompt(prompt)
        if not snippets:
            yield (
                "[モデル未学習] 学習済みチェックポイントが見つかりません。"
                "`python run.py train` を実行して学習してください。\n"
                "現在は検索結果を提示するモードで動作しています。"
            )
            return
        scored = _score_sentences(question, snippets)
        if not scored:
            yield "検索結果から十分な情報を抽出できませんでした。"
            return
        intro = "検索結果から抽出した要約 (モデル未学習のためルールベース応答):\n\n"
        for ch in intro:
            yield ch
        for i, (score, sent, source) in enumerate(scored[:5], 1):
            line = f"{i}. {sent}  [出典 #{source}]\n"
            for ch in line:
                yield ch


# ---------------------------------------------------------------------------
# Helpers for the extractive fallback
# ---------------------------------------------------------------------------


def _split_prompt(prompt: str) -> tuple[str, list[tuple[int, str]]]:
    question = ""
    snippets: list[tuple[int, str]] = []
    if "QUESTION:" in prompt:
        before, _, after = prompt.partition("QUESTION:")
        question = after.strip()
        ctx = before
    else:
        ctx = prompt
    current_id: int | None = None
    current_buf: list[str] = []
    for line in ctx.splitlines():
        stripped = line.strip()
        if stripped.startswith("[SOURCE "):
            if current_id is not None and current_buf:
                snippets.append((current_id, " ".join(current_buf).strip()))
            try:
                current_id = int(stripped.split("[SOURCE ", 1)[1].split("]", 1)[0])
            except ValueError:
                current_id = len(snippets) + 1
            current_buf = []
        else:
            if current_id is not None:
                current_buf.append(stripped)
    if current_id is not None and current_buf:
        snippets.append((current_id, " ".join(current_buf).strip()))
    return question, snippets


def _score_sentences(
    question: str, snippets: list[tuple[int, str]]
) -> list[tuple[float, str, int]]:
    """Score using character n-gram overlap (works for Japanese)."""
    import re as _re

    q_norm = _re.sub(r"\s+", "", question.lower())
    q_grams = (
        {q_norm[i : i + 3] for i in range(len(q_norm) - 2)} if len(q_norm) >= 3 else {q_norm}
    )
    out: list[tuple[float, str, int]] = []
    for sid, text in snippets:
        sentences = _re.split(r"(?<=[。．！？])|(?<=[\.!?])\s+", text)
        for sent in sentences:
            sent = sent.strip()
            if len(sent) < 12:
                continue
            s_norm = _re.sub(r"\s+", "", sent.lower())
            s_grams = (
                {s_norm[i : i + 3] for i in range(len(s_norm) - 2)}
                if len(s_norm) >= 3
                else {s_norm}
            )
            overlap = len(q_grams & s_grams)
            if overlap == 0:
                continue
            score = overlap / (len(s_grams) ** 0.5)
            out.append((score, sent, sid))
    out.sort(key=lambda x: -x[0])
    return out
