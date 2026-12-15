"""Websocket policy server speaking the openpi wire protocol (GOAL.md 4.3), after openpi's WebsocketPolicyServer
(icl/openpi/src/openpi/serving/websocket_policy_server.py): on connect the server sends its metadata (msgpack), then
answers every request (msgpack dict) with a msgpack dict; an exception is sent as a string frame (the openpi client
raises it) and the connection is closed.

Differences to openpi's server:
  - every connection has its own session (backend.new_session()): episode state (subtask pointer, cached demos, last
    confidence) never leaks between clients;
  - the backend's inference runs outside the event loop (async backends are awaited; sync ones run in a thread), and
    ping_interval=None: a query generates ~700 tokens and can take longer than the 20 s keepalive timeout;
  - binds 127.0.0.1.
Backends implement metadata() -> dict, new_session() -> object, and infer(session, request) -> dict (sync) or
ainfer(session, request) -> dict (async).
"""

from __future__ import annotations

import asyncio
import logging
import time
import traceback

from iv import msgpack_numpy

logger = logging.getLogger("iv.wsserver")


class Server:
    def __init__(self, backend, host: str = "127.0.0.1", port: int = 8000, max_workers: int = 8):
        self.backend, self.host, self.port = backend, host, port
        self.n_conn = 0
        self.max_workers = max_workers

    def serve_forever(self) -> None:
        asyncio.run(self.run())

    async def run(self) -> None:
        import concurrent.futures

        import websockets.asyncio.server as ws_server

        asyncio.get_running_loop().set_default_executor(
            concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers))
        async with ws_server.serve(self._handler, self.host, self.port, compression=None, max_size=None,
                                   ping_interval=None) as server:
            logger.info("serving on %s:%d", self.host, self.port)
            print(f"[iv.wsserver] serving on {self.host}:{self.port}", flush=True)
            await server.serve_forever()

    async def _handler(self, websocket) -> None:
        import websockets
        import websockets.frames

        self.n_conn += 1
        conn_id = self.n_conn
        packer = msgpack_numpy.Packer()
        session = self.backend.new_session()
        meta = dict(self.backend.metadata())
        meta["connection"] = conn_id
        await websocket.send(packer.pack(meta))
        print(f"[iv.wsserver] connection {conn_id} from {websocket.remote_address} opened", flush=True)
        while True:
            try:
                req = msgpack_numpy.unpackb(await websocket.recv())
                t0 = time.monotonic()
                if hasattr(self.backend, "ainfer"):
                    out = await self.backend.ainfer(session, req)
                else:
                    out = await asyncio.to_thread(self.backend.infer, session, req)
                out.setdefault("server_timing", {})["infer_ms"] = (time.monotonic() - t0) * 1000
                await websocket.send(packer.pack(out))
            except websockets.ConnectionClosed:
                print(f"[iv.wsserver] connection {conn_id} closed", flush=True)
                close = getattr(self.backend, "close_session", None)
                if close is not None:
                    close(session)
                break
            except Exception:  # noqa: BLE001
                tb = traceback.format_exc()
                print(f"[iv.wsserver] connection {conn_id} error:\n{tb}", flush=True)
                await websocket.send(tb)
                await websocket.close(code=websockets.frames.CloseCode.INTERNAL_ERROR,
                                      reason="Internal server error. Traceback included in previous frame.")
                break
