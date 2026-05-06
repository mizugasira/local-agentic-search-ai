"""FastAPI app exposing the Agentic Search system over WebSocket.

Routes:
  GET  /          -> Single-page chat UI (static/index.html)
  GET  /health    -> JSON status + model load info
  WS   /ws/chat   -> Streaming chat. Client sends {"question": "..."}.
                     Server sends a sequence of AgentEvent JSON messages
                     terminated by {"type": "done", ...}.
"""
from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from config import CONFIG, STATIC_DIR
from src.agent.orchestrator import AgentOrchestrator
from src.model.inference import InferenceEngine


def create_app() -> FastAPI:
    app = FastAPI(title="Local Agentic Search AI", version="0.1.0")

    # Each request gets its own orchestrator, but we share a single
    # InferenceEngine (loads the model once, locks during generation).
    engine = InferenceEngine()
    # Worker pool for the (synchronous, multithreaded) agent pipeline.
    pool = ThreadPoolExecutor(max_workers=4)

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index():
        return FileResponse(str(STATIC_DIR / "index.html"))

    @app.get("/health")
    def health():
        return JSONResponse(
            {
                "ok": True,
                "model_loaded": engine.is_loaded,
                "checkpoint": str(CONFIG.checkpoint_path),
                "tokenizer": str(CONFIG.tokenizer_path),
            }
        )

    @app.websocket("/ws/chat")
    async def ws_chat(ws: WebSocket):
        await ws.accept()
        try:
            while True:
                raw = await ws.receive_text()
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    await ws.send_json({"type": "error", "data": {"message": "invalid json"}})
                    continue

                question = (msg.get("question") or "").strip()
                if not question:
                    await ws.send_json({"type": "error", "data": {"message": "empty question"}})
                    continue

                orch = AgentOrchestrator(engine=engine)
                queue: asyncio.Queue = asyncio.Queue()
                loop = asyncio.get_running_loop()

                def producer():
                    try:
                        for ev in orch.run(question):
                            asyncio.run_coroutine_threadsafe(queue.put(ev.to_dict()), loop)
                    except Exception as e:  # noqa: BLE001
                        asyncio.run_coroutine_threadsafe(
                            queue.put({"type": "error", "data": {"message": str(e)}}),
                            loop,
                        )
                    finally:
                        asyncio.run_coroutine_threadsafe(queue.put(None), loop)

                pool.submit(producer)
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    await ws.send_json(item)
                    if item.get("type") == "done":
                        break
        except WebSocketDisconnect:
            return
        except Exception as e:  # noqa: BLE001
            try:
                await ws.send_json({"type": "error", "data": {"message": str(e)}})
            except Exception:
                pass

    return app
