"""Global configuration for the local Agentic AI system."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
STATIC_DIR = ROOT_DIR / "static"

DATA_DIR.mkdir(exist_ok=True)
CHECKPOINT_DIR.mkdir(exist_ok=True)


@dataclass
class ModelConfig:
    """Hyperparameters for the from-scratch Transformer LM."""

    vocab_size: int = 8000
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    block_size: int = 512
    dropout: float = 0.1
    bias: bool = True


@dataclass
class TrainConfig:
    batch_size: int = 16
    grad_accum_steps: int = 4
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    max_iters: int = 5000
    warmup_iters: int = 200
    lr_decay_iters: int = 5000
    min_lr: float = 3e-5
    eval_interval: int = 250
    eval_iters: int = 50
    log_interval: int = 10
    seed: int = 1337


@dataclass
class SearchConfig:
    max_workers: int = 6
    max_results_per_query: int = 8
    max_pages_to_fetch: int = 5
    fetch_timeout: float = 8.0
    user_agent: str = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0 Safari/537.36"
    )
    max_content_chars: int = 4000


@dataclass
class AgentConfig:
    max_subqueries: int = 4
    max_iterations: int = 2
    min_consensus_sources: int = 2
    answer_max_tokens: int = 512


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "info"


@dataclass
class AppConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    checkpoint_path: Path = CHECKPOINT_DIR / "model.pt"
    tokenizer_path: Path = CHECKPOINT_DIR / "tokenizer.json"


CONFIG = AppConfig()


def device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
