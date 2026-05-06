"""CLI entry point.

Usage:
  python run.py serve          # start the local web server
  python run.py train          # train the LLM on data/*.txt
  python run.py search "query" # debug: run one search-only pipeline
"""
from __future__ import annotations

import argparse
import sys


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn
    from config import CONFIG
    from src.server.app import create_app

    app = create_app()
    uvicorn.run(
        app,
        host=args.host or CONFIG.server.host,
        port=args.port or CONFIG.server.port,
        log_level=CONFIG.server.log_level,
    )
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from src.training.train import train_model

    train_model()
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    from src.agent.orchestrator import AgentOrchestrator

    orch = AgentOrchestrator()
    for ev in orch.run(args.query):
        if ev.type == "token":
            sys.stdout.write(ev.data.get("text", ""))
            sys.stdout.flush()
        else:
            print(f"\n[{ev.type}] {ev.data}")
    print()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Local Agentic Search AI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_serve = sub.add_parser("serve", help="start the local web server")
    p_serve.add_argument("--host", default=None)
    p_serve.add_argument("--port", type=int, default=None)
    p_serve.set_defaults(func=cmd_serve)

    p_train = sub.add_parser("train", help="train the local LLM from scratch")
    p_train.set_defaults(func=cmd_train)

    p_search = sub.add_parser("search", help="run agentic pipeline once on the CLI")
    p_search.add_argument("query", type=str)
    p_search.set_defaults(func=cmd_search)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
