"""Closed-loop policy of the four models (GOAL.md 5.3, 5.4, 7, 10). JAX environment; the K model asks the retriever
service (psr.rd_server, RD environment) for its top-3 at every query.

PSRPolicy(config, checkpoint, library=..., stage_filter=..., demo=..., rd_port=...):
  library       train (training library; training tasks) | L0 (training library, no support of the held-out task) |
                L1 (training library + the current held-out task's position-0 episode) | L10 (+ positions 0-9) |
                support_only (only the current task's L1 support entries; R / K diagnostic)
  stage_filter  True: candidates have the current stage_type (main); False: every allowed entry (K diagnostic)
  demo          "on" | "none" (K diagnostic "no demonstration": every slot empty, demo_mask False)
Per query (every replan_steps = 5 executed actions):
  1. the known stage from psr.adapter.StageAdapter (simulator-assisted, oracle_stage) -> stage_type, subtask_text;
  2. prompt "Task: <instruction>\nSubtask: <subtask_text>" (all four models);
  3. context: B none (masked); G the fixed global demonstration of the condition (smallest-numbered allowed episode of
     the task; L0 has none -> masked), its KV cached per task; R 3 entries drawn from the candidates with
     default_rng([R_EVAL_SEED, trial key, query count]); K the service's top-3 of the CURRENT observation;
  4. R / K: the micro-demonstration inputs are read from the entries' episodes by id and the demonstration KV is
     recomputed for this query (no reading of a former query is reused); the 10 flow steps share it;
  5. one record with everything section 10 asks for (stage, candidates, ids, sims, timings, refresh flag).
reset() starts a trial: adapter state, query count and per-trial records are cleared; the policy's random key is
not reset (it carries over across trials and tasks, as in ContextFlowPolicy).
"""

from __future__ import annotations

import json
import logging
import time

import jax
import jax.numpy as jnp
import numpy as np

from contextflow import config as _config
from contextflow import data as _data
from contextflow.model import CFObservation
from openpi.models import model as _model
from openpi.shared import nnx_utils
from psr import consts as C
from psr import rank
from psr import stage as S
from psr import train_data as TD

logger = logging.getLogger(__name__)
LIBRARIES = ("train", "L0", "L1", "L10", "support_only")


class RetrieverClient:
    """Thin websocket client of psr.rd_server (openpi wire format) with a timeout and one reconnect."""

    def __init__(self, port: int, host: str = "127.0.0.1", timeout: float = 120.0):
        self.uri, self.timeout = f"ws://{host}:{port}", timeout
        self.reconnects = 0
        self._connect()

    def _connect(self) -> None:
        import websockets.sync.client

        from openpi_client import msgpack_numpy

        self._mp = msgpack_numpy
        t0 = time.time()
        while True:
            try:
                self.ws = websockets.sync.client.connect(self.uri, compression=None, max_size=None, open_timeout=30)
                self.meta = msgpack_numpy.unpackb(self.ws.recv(timeout=self.timeout))
                self.packer = msgpack_numpy.Packer()
                return
            except (ConnectionRefusedError, OSError, TimeoutError):
                if time.time() - t0 > 900:
                    raise
                time.sleep(5)

    def query(self, req: dict) -> dict:
        for attempt in (0, 1):
            try:
                self.ws.send(self.packer.pack(req))
                r = self.ws.recv(timeout=self.timeout)
                if isinstance(r, str):
                    raise RuntimeError(f"retriever error:\n{r}")
                return self._mp.unpackb(r)
            except (TimeoutError, OSError) as e:  # noqa: PERF203
                if attempt:
                    raise
                logger.warning(f"retriever request failed ({e!r}), reconnecting")
                self.reconnects += 1
                self._connect()
        raise AssertionError


class PSRPolicy:
    def __init__(self, config_name: str, checkpoint_dir: str | None, *, library: str = "train", stage_filter: bool = True,
                 demo: str = "on", rd_port: int | None = None, num_steps: int = 10, seed: int = 0, model=None,
                 retriever=None):
        cfg = config_name if isinstance(config_name, _config.TrainConfig) else _config.get_config(config_name)
        assert cfg.psr_model in TD.MODELS, cfg.name
        assert library in LIBRARIES, library
        self.cfg, self.mc, self.kind = cfg, cfg.model, cfg.psr_model
        self.library, self.stage_filter, self.demo, self.num_steps = library, bool(stage_filter), demo, num_steps
        if model is None:
            logger.info(f"loading {checkpoint_dir}")
            model = self.mc.load(_model.restore_params(f"{checkpoint_dir}/params", dtype=jnp.bfloat16))
        self.checkpoint = checkpoint_dir
        self._sample = nnx_utils.module_jit(model.sample_actions)
        self._demo_cache = nnx_utils.module_jit(model.demo_cache)
        self._rng = jax.random.key(seed)
        self.norm_stats = _data.load_norm_stats(f"{cfg.norm_stats_dir}/norm_stats.json")
        self.transform = _data.CFTransform(self.norm_stats, self.mc.max_token_len, self.mc.action_dim,
                                           self.mc.continuous_state)
        self.store = TD.EpisodeStore()
        self.ent = TD.entry_table()
        self.plans = {int(k): v for k, v in json.load(open(C.PSR_DATA / "plans.json"))["plans"].items()}
        self.sig_tasks = json.load(open(C.PSR_DATA / "signals" / "tasks.json"))
        from psr import episodes as E

        self.eps = E.load()
        self.suite_map = {(o["suite"], o["suite_task_id"]): o for o in json.load(open(C.SUITE_MAP))}
        self.retriever = retriever
        if self.kind == "K" and self.demo == "on" and retriever is None:
            assert rd_port is not None, "the K model needs --rd_port"
            self.retriever = RetrieverClient(rd_port)
        self.adapter = None
        self.static_cache = None
        self.demo_info = None
        self.trial = -1
        self.records: list = []

    # -- task
    def set_task(self, suite: str, suite_task_id: int) -> None:
        from psr.adapter import StageAdapter

        o = self.suite_map[(suite, suite_task_id)]
        ti = o["task_index"]
        self.task_index, self.instruction = ti, o["instruction"]
        rows = sorted([r for r in self.eps if r["task_index"] == ti], key=lambda r: r["position"])
        held = rows[0]["role"] == "held_out"
        if held:
            assert self.library != "train", "held-out tasks are evaluated with L0 / L1 / L10 / support_only"
        else:
            assert self.library == "train", "training tasks are evaluated with the training library"
        e = self.ent
        lib = ~e["is_support"]
        sup1 = e["is_support"] & (e["task_index"] == ti) & (e["position"] == 0)
        sup10 = e["is_support"] & (e["task_index"] == ti) & (e["position"] < 10)
        self.allowed = {"train": lib, "L0": lib, "L1": lib | sup1, "L10": lib | sup10, "support_only": sup1}[self.library]
        # the episodes the condition allows for this task, smallest number first (G's demonstration)
        if self.library == "train":
            allowed_eps = [r["lerobot_episode"] for r in rows if r["split"] == "library"]
        elif self.library == "L0":
            allowed_eps = []
        elif self.library in ("L1", "support_only"):
            allowed_eps = [rows[0]["lerobot_episode"]]
        else:
            allowed_eps = [r["lerobot_episode"] for r in rows[:10]]
        self.allowed_eps = sorted(allowed_eps)
        plan = S.ops_from_json(self.plans[ti]["ops"])
        self.adapter = StageAdapter(plan, self.sig_tasks[str(ti)]["moved"])
        from libero.libero import benchmark

        self._init_states = benchmark.get_benchmark_dict()[suite]().get_task_init_states(suite_task_id)
        self._attached = False
        self.static_cache = None
        g_ep = None
        if self.kind == "B" or self.demo == "none":
            d = TD.micro_demo(self.store, [-1] * C.NUM_SEGS, self.norm_stats)
            self.static_cache = self._cache_of(d)
        elif self.kind == "G":
            g_ep = self.allowed_eps[0] if self.allowed_eps else None
            self.static_cache = self._cache_of(TD.global_demo(self.store, g_ep, self.norm_stats))
        allowed_ids = np.flatnonzero(self.allowed)
        self.demo_info = {
            "mode": "psr", "model": self.kind, "config": self.cfg.name, "checkpoint": self.checkpoint,
            "library": self.library, "stage_filter": self.stage_filter, "demo": self.demo, "task_index": ti,
            "held_out": held, "instruction": self.instruction, "plan": [op.to_json() for op in plan],
            "plan_source": self.plans[ti]["source"], "stage_source": "oracle_stage (simulator_assisted_stage, psr.adapter)",
            "adapter_version": S.ADAPTER_VERSION, "allowed_entries": int(len(allowed_ids)),
            "allowed_entries_sha256": TD_sha(allowed_ids), "allowed_episodes_of_task": self.allowed_eps,
            "g_episode": g_ep, "retriever": None if self.retriever is None else self.retriever.meta,
            "norm_stats_sha256": TD_sha_file(f"{self.cfg.norm_stats_dir}/norm_stats.json"),
            "actions": "model output quantile-unnormalised (data/norm/norm_stats.json), first 7 dims = LIBERO delta action",
            "num_flow_steps": self.num_steps, "trials": []}
        logger.info(f"task {suite}/{suite_task_id} (LeRobot {ti}): {self.kind} library {self.library}, "
                    f"{len(allowed_ids)} allowed entries, G episode {g_ep}")

    def attach_env(self, env) -> None:
        """Called by eval_libero.run_task right after make_env (before set_task). The adapter (made by set_task) is
        attached at the first reset(); env.close finishes the last trial's record."""
        self._env = env
        self._attached = False
        orig_close = env.close

        def close(*a, **k):
            self.end_task()
            return orig_close(*a, **k)

        env.close = close

    def _ensure_attached(self) -> None:
        if not self._attached:
            self.adapter.attach(self._env, self._init_states)
            self._attached = True

    def reset(self) -> None:
        self._ensure_attached()
        if self.trial >= 0 and self.records is not None:
            self._finish_trial()
        self.trial += 1
        self.n_query = 0
        self.records = []

    def _finish_trial(self) -> None:
        if self.adapter is not None and self.demo_info is not None and self.adapter.ready:
            self.demo_info["trials"].append({"trial": self.trial, "queries": len(self.records), **self.adapter.summary()})

    def end_task(self) -> None:
        if self.records is not None:
            self._finish_trial()
        self.records = None

    # -- context
    def _cache_of(self, d: dict):
        obs = CFObservation.from_dict({"image": None, "image_mask": None, "tokens": None, "token_mask": None,
                                       **jax.tree.map(lambda x: jnp.asarray(x)[None], d)})
        return self._demo_cache(obs)

    def candidates(self, stage_type: str) -> np.ndarray:
        return rank.candidates(self.ent["stage_type"], self.allowed, C.STAGE_ID[stage_type], self.stage_filter)

    def infer(self, image, wrist_image, state, prompt):
        t0 = time.perf_counter()
        assert prompt == self.instruction, (prompt, self.instruction)
        st = self.adapter.state()
        text = st["subtask_text"]
        full_prompt = TD.prompt_of(self.instruction, text)
        rec = {"q": self.n_query, "frame": st["frame"], "stage_type": st["stage_type"], "subtask": text,
               "slot": st["subtask_slot"], "held": st["held"], "stage_source": "oracle_stage"}
        timing = {}
        if self.static_cache is not None:
            cache = self.static_cache
            rec["refreshed"] = False
        else:
            cand = self.candidates(st["stage_type"])
            cand_unfiltered = int(self.allowed.sum())
            rec.update(ncand_before_filter=cand_unfiltered, ncand=int(len(cand)))
            if self.kind == "K":
                r = self.retriever.query({"top": np.asarray(image, np.uint8), "wrist": np.asarray(wrist_image, np.uint8),
                                          "state": np.asarray(state, np.float64), "task": self.instruction,
                                          "subtask": text, "cand": cand.astype(np.int64), "k": C.NUM_SEGS})
                ids, sims = np.asarray(r["ids"], np.int64), np.asarray(r["sims"], np.float32)
                timing.update(encode_ms=round(float(r["encode_ms"]), 2), rank_ms=round(float(r["rank_ms"]), 2))
                rec["rd_reconnects"] = self.retriever.reconnects
            else:
                init = self.adapter.init_state
                ids = rank.random_k(cand, np.random.default_rng([rank.R_EVAL_SEED, self.task_index,
                                                                 -1 if init is None else init, self.n_query]))
                sims = np.full(C.NUM_SEGS, np.nan, np.float32)
            if len(cand) == 0:
                rec["empty_reason"] = f"no allowed entry with stage_type {st['stage_type']}"
            tb = time.perf_counter()
            d = TD.micro_demo(self.store, ids, self.norm_stats)
            timing["build_ms"] = round(1000 * (time.perf_counter() - tb), 2)
            tc = time.perf_counter()
            cache = jax.block_until_ready(self._cache_of(d))
            timing["kv_ms"] = round(1000 * (time.perf_counter() - tc), 2)
            e = self.ent
            rec.update(refreshed=True, ids=[int(x) for x in ids],
                       sims=[None if not np.isfinite(x) else round(float(x), 5) for x in sims],
                       mask=[bool(x >= 0) for x in ids],
                       src=[None if x < 0 else {"task": int(e["task_index"][x]), "ep": int(e["lerobot_episode"][x]),
                                                "start": int(e["start_frame"][x]), "len": int(e["real_action_length"][x]),
                                                "cross": bool(e["crosses_stage_boundary"][x]),
                                                "stage": C.STAGE_TYPES[int(e["stage_type"][x])],
                                                "support": bool(e["is_support"][x])} for x in ids])
        cur = self.transform.current(image, wrist_image, state, full_prompt)
        obs = CFObservation.from_dict(jax.tree.map(lambda x: jnp.asarray(x)[None], cur))
        self._rng, rng = jax.random.split(self._rng)
        ts = time.perf_counter()
        actions_n = np.asarray(self._sample(rng, obs, num_steps=self.num_steps, cache=cache))[0]
        timing["sample_ms"] = round(1000 * (time.perf_counter() - ts), 2)
        actions = _data.quantile_unnormalize(actions_n[:, :7], self.norm_stats["actions"])
        timing["total_ms"] = round(1000 * (time.perf_counter() - t0), 2)
        rec["timing"] = timing
        self.n_query += 1
        self.records.append(rec)
        return actions, rec


def TD_sha_file(p) -> str:
    import hashlib

    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def TD_sha(a: np.ndarray) -> str:
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, np.int64)).tobytes()).hexdigest()[:16]
