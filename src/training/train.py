"""Pre-training loop for the from-scratch GPT model."""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch

from config import CONFIG, device
from src.model.tokenizer import BPETokenizer
from src.model.transformer import GPT, GPTConfig
from .data import encode_to_array, get_batch, load_corpus


def _lr(it: int, cfg) -> float:
    if it < cfg.warmup_iters:
        return cfg.learning_rate * (it + 1) / cfg.warmup_iters
    if it > cfg.lr_decay_iters:
        return cfg.min_lr
    decay_ratio = (it - cfg.warmup_iters) / max(1, cfg.lr_decay_iters - cfg.warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return cfg.min_lr + coeff * (cfg.learning_rate - cfg.min_lr)


@torch.no_grad()
def _estimate_loss(model: GPT, train_data: np.ndarray, val_data: np.ndarray, eval_iters: int, block_size: int, batch_size: int, dev: str) -> dict[str, float]:
    out: dict[str, float] = {}
    model.eval()
    for split, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(data, block_size, batch_size, dev)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def train_model(corpus_path: Path | None = None) -> None:
    cfg_m = CONFIG.model
    cfg_t = CONFIG.train
    dev = device()
    print(f"[train] device={dev}")

    torch.manual_seed(cfg_t.seed)
    np.random.seed(cfg_t.seed)

    # 1. Tokenizer (load if exists, else train fresh).
    raw = load_corpus(corpus_path) if corpus_path else load_corpus()
    if Path(CONFIG.tokenizer_path).exists():
        tokenizer = BPETokenizer.load(CONFIG.tokenizer_path)
        print(f"[train] tokenizer loaded vocab={tokenizer.vocab_size}")
    else:
        tokenizer = BPETokenizer()
        print(f"[train] training tokenizer on {len(raw):,} chars ...")
        tokenizer.train([raw], vocab_size=cfg_m.vocab_size)
        tokenizer.save(CONFIG.tokenizer_path)
        print(f"[train] tokenizer saved vocab={tokenizer.vocab_size}")

    # 2. Encode corpus.
    print("[train] encoding corpus ...")
    ids = encode_to_array(raw, tokenizer)
    if len(ids) < cfg_m.block_size * 8:
        print(
            "[train] WARNING: corpus is very small. Add more .txt/.md files to data/ "
            "for meaningful training results."
        )
        # Repeat corpus so we can at least exercise the training loop.
        ids = np.tile(ids, max(1, (cfg_m.block_size * 16) // max(1, len(ids))))

    n = int(0.9 * len(ids))
    train_data = ids[:n]
    val_data = ids[n:]
    print(f"[train] tokens train={len(train_data):,} val={len(val_data):,}")

    # 3. Model.
    gpt_cfg = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=cfg_m.block_size,
        n_layer=cfg_m.n_layer,
        n_head=cfg_m.n_head,
        n_embd=cfg_m.n_embd,
        dropout=cfg_m.dropout,
        bias=cfg_m.bias,
    )
    model = GPT(gpt_cfg).to(dev)
    print(f"[train] params={model.num_params():,}")

    optim = model.configure_optimizer(
        weight_decay=cfg_t.weight_decay,
        lr=cfg_t.learning_rate,
        betas=(cfg_t.beta1, cfg_t.beta2),
    )

    # 4. Loop.
    model.train()
    t0 = time.time()
    best_val = float("inf")
    for it in range(cfg_t.max_iters):
        lr = _lr(it, cfg_t)
        for g in optim.param_groups:
            g["lr"] = lr

        for _ in range(cfg_t.grad_accum_steps):
            X, Y = get_batch(train_data, cfg_m.block_size, cfg_t.batch_size, dev)
            _, loss = model(X, Y)
            (loss / cfg_t.grad_accum_steps).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg_t.grad_clip)
        optim.step()
        optim.zero_grad(set_to_none=True)

        if it % cfg_t.log_interval == 0:
            dt = time.time() - t0
            print(f"[train] iter {it:5d} | loss {loss.item():.4f} | lr {lr:.2e} | {dt:.1f}s")
        if it > 0 and it % cfg_t.eval_interval == 0:
            losses = _estimate_loss(
                model, train_data, val_data, cfg_t.eval_iters,
                cfg_m.block_size, cfg_t.batch_size, dev,
            )
            print(f"[train] eval iter {it} | train {losses['train']:.4f} | val {losses['val']:.4f}")
            if losses["val"] < best_val:
                best_val = losses["val"]
                _save(model, gpt_cfg)

    _save(model, gpt_cfg)
    print(f"[train] done. checkpoint -> {CONFIG.checkpoint_path}")


def _save(model: GPT, gpt_cfg: GPTConfig) -> None:
    CONFIG.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_config": gpt_cfg.__dict__,
        },
        CONFIG.checkpoint_path,
    )
