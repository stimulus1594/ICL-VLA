"""Retriever service (GOAL.md 7): the frozen RD-Encoder behind a websocket on 127.0.0.1. RD environment (env_rd.sh).

  CUDA_VISIBLE_DEVICES=g python -m psr.rd_server --port 8100 --log $PSR/logs/rd/server_g.json

Wire format: openpi's msgpack_numpy (psr.msgpack_numpy, copied from ici_vla iv/msgpack_numpy.py = openpi_client's).
On connect the server sends its metadata (encoder, ENC_STATS, library vectors / entry ids / adapter version / code
hashes). Request: {"top", "wrist": uint8 [224, 224, 3], "state": float [8], "task", "subtask": str,
"cand": int64 [n] (allowed same-stage entries, chosen by the client with psr.rank.candidates), "k": int}.
Answer: {"ids": [k] segment ids (-1 = empty), "sims": [k], "ncand": n, "encode_ms", "rank_ms"}. The server encodes the
current observation (never a cached reading) and ranks with psr.rank.top_k over the library vectors precomputed in M2
(data/rd/library_vecs.npy, the same vectors as the training precompute). Every connection is independent (no state
across requests); an exception is sent back as a string frame and the connection is closed (openpi convention).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import socket
import subprocess
import time
import traceback

import numpy as np

from psr import consts as C
from psr import msgpack_numpy
from psr import rank


def _sha_file(p) -> str:
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


class Backend:
    def __init__(self, device="cuda"):
        import torch

        from psr import rd

        self.torch = torch
        self.rd = rd
        # explicit memory cap (GOAL.md 7): the server shares its GPU with up to 3 JAX clients at 0.18 each
        self.mem_fraction = float(os.environ.get("PSR_RD_MEM_FRACTION", "0.12"))
        torch.cuda.set_per_process_memory_fraction(self.mem_fraction)
        self.stats = rd.load_stats(C.ENC_STATS)
        self.enc = rd.Encoder(str(C.ENC), device=device)
        self.lib = np.load(C.PSR_DATA / "rd" / "library_vecs.npy")
        self.lib_t = torch.from_numpy(self.lib).to(device)
        lmeta = json.load(open(C.PSR_DATA / "rd" / "library_vecs.json"))
        emeta = json.load(open(C.PSR_DATA / "library" / "entries.json"))["meta"]
        code = subprocess.run(["git", "-C", str(C.PSR / "code"), "describe", "--tags", "--always", "--dirty"],
                              capture_output=True, text=True).stdout.strip()
        self.meta = {"psr_rd_server": True, "host": socket.gethostname(), "pid": os.getpid(),
                     "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                     "encoder": str(C.ENC), "encoder_weights_sha256_head": _sha_head(C.ENC / "model.safetensors"),
                     "enc_stats": str(C.ENC_STATS), "enc_stats_sha256": _sha_file(C.ENC_STATS),
                     "library_vecs_sha256": lmeta["vecs_sha256"], "library_items_sha256": lmeta["items_sha256"],
                     "num_entries": int(len(self.lib)), "entries_sha256": emeta["entries_sha256"],
                     "adapter_version": emeta["adapter_version"], "code_version": code,
                     "rank_rule": "cosine descending, ties by segment_id (psr.rank.top_k)",
                     "torch_memory_fraction": self.mem_fraction, "torch_version": torch.__version__,
                     "started_utc": time.strftime("%F %T", time.gmtime())}
        self.n = 0

    def metadata(self) -> dict:
        return dict(self.meta)

    def infer(self, req: dict) -> dict:
        torch = self.torch
        t0 = time.perf_counter()
        item = {"task": str(req["task"]), "t_sub": str(req["subtask"]),
                "state_text": self.rd.state_to_text(np.asarray(req["state"], np.float64), self.stats),
                "top": np.asarray(req["top"], np.uint8), "wrist": np.asarray(req["wrist"], np.uint8)}
        with torch.no_grad():
            q = self.enc.forward(self.enc.batch([item]))[0]
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            cand = np.asarray(req["cand"], np.int64)
            sims = (self.lib_t[torch.from_numpy(cand).to(self.lib_t.device)] @ q).float().cpu().numpy() if len(cand) else np.zeros(0, np.float32)
        ids, vals = rank.top_k(sims, cand, int(req.get("k", 3)))
        t2 = time.perf_counter()
        self.n += 1
        out = {"ids": ids, "sims": vals, "ncand": int(len(cand)), "encode_ms": 1000 * (t1 - t0),
               "rank_ms": 1000 * (t2 - t1), "n_request": self.n, "state_text": item["state_text"]}
        if req.get("return_vec"):
            out["vec"] = q.float().cpu().numpy()
        return out


def _sha_head(p, n=1 << 24) -> str:
    """sha256 of the first 16 MiB (the full 8.5 GB file is hashed once in M0, outputs/m0/hashes.json)."""
    with open(p, "rb") as f:
        return hashlib.sha256(f.read(n)).hexdigest()


async def serve(backend: Backend, host: str, port: int) -> None:
    import websockets
    import websockets.asyncio.server as ws_server
    import websockets.frames

    lock = asyncio.Lock()

    async def handler(websocket):
        packer = msgpack_numpy.Packer()
        await websocket.send(packer.pack(backend.metadata()))
        while True:
            try:
                req = msgpack_numpy.unpackb(await websocket.recv())
                async with lock:  # one GPU forward at a time
                    out = await asyncio.to_thread(backend.infer, req)
                await websocket.send(packer.pack(out))
            except websockets.ConnectionClosed:
                break
            except Exception:  # noqa: BLE001
                await websocket.send(traceback.format_exc())
                await websocket.close(code=websockets.frames.CloseCode.INTERNAL_ERROR, reason="server error")
                break

    async with ws_server.serve(handler, host, port, compression=None, max_size=None, ping_interval=None) as server:
        print(f"[psr.rd_server] serving on {host}:{port}", flush=True)
        await server.serve_forever()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--log", default=None, help="JSON file with the startup metadata")
    a = p.parse_args()
    backend = Backend()
    meta = backend.metadata()
    meta["port"] = a.port
    if a.log:
        os.makedirs(os.path.dirname(a.log), exist_ok=True)
        json.dump(meta, open(a.log, "w"), indent=1)
    print(json.dumps(meta), flush=True)
    asyncio.run(serve(backend, "127.0.0.1", a.port))


if __name__ == "__main__":
    main()
