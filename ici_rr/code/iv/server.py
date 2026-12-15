"""ici_vla policy server (GOAL.md 4.3): the policies (vLLM), the RD-Encoder (transformers) and the VLM planner
(vLLM, Qwen3-VL-8B-Instruct) of one GPU, for several evaluation clients at once (one session per connection).

  python -m iv.server --port 8300 --policy r3=<ckpt> [--policy r2=<ckpt> --policy r1=<ckpt>]
      --encoder <RD-Encoder dir> --planner_model models/Qwen3-VL-8B-Instruct --threshold 0.65

Per query (request fields: iv/client.py):
  1. a new episode number resets the session: subtask pointer 0, no cached demos, no last confidence, no plan;
  2. R1: the prompt is the query alone. R2 / R3:
     - plan (first query of the episode): the task's episode-0 T_sub list when the library holds the task's demos
       (library "train" for a training task, "L1" / "L_all" for a held-out task), else (L0) the planner's
       decomposition of the instruction (iv.planner);
     - pointer: planner "gt": the client's ground-truth subtask (gt_subtask); "vlm": before every query but the
       first, the planner judges whether the current subtask is complete and moves one forward on "yes";
     - retrieval: on the episode's first query, when T_sub changed, or when the last confidence is below the
       model's threshold (--threshold, or --model_threshold name=value): the RD-Encoder embeds <T, T_sub, images, state> and the 3 most similar micro-demos of the cell's
       library (iv.library) are kept until the next retrieval;
  3. generation: greedy, at most max_new_tokens = 1.3 x the mean target length (data/text_lengths.json), only digits,
     space and <|im_end|> allowed (VLA-0's NumberSpaceOnlyProcessor), log-probabilities of the chosen tokens;
  4. readout (iv.text.parse_actions): the first 175 integers clipped to 0..1000, missing steps = the last complete
     step; confidence = the mean probability of the generated digit tokens (raw model log-probabilities).
The response: actions [25, 7] and an info record (T_sub, pointer, plan, the 3 demos with task / episode / chunk,
whether it retrieved now and why, confidence, repairs, timings) that the client writes into trials[i].retrieval.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import pathlib
import subprocess
import threading
import time
import uuid

import numpy as np

from iv import planner as pl
from iv import prompts, text
from iv.consts import DATA, HELD_OUT_TASKS, IMG, MODELS, NUM_DEMOS

IV = pathlib.Path(__file__).resolve().parents[1]


def git_describe(path) -> str:
    r = subprocess.run(["git", "-C", str(path), "describe", "--tags", "--always", "--dirty"], capture_output=True,
                       text=True)
    return r.stdout.strip() or "unknown"


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def vllm_prompt(processor, msgs: list[dict], add_generation_prompt: bool = True) -> dict:
    from PIL import Image

    chat = processor.apply_chat_template(prompts.strip_images(msgs), tokenize=False,
                                         add_generation_prompt=add_generation_prompt)
    imgs = [im if isinstance(im, Image.Image) else Image.fromarray(np.ascontiguousarray(im))
            for im in prompts.images_of(msgs)]
    p = {"prompt": chat}
    if imgs:
        p["multi_modal_data"] = {"image": imgs}
    return p


def make_engine(model: str, gpu_util: float, max_model_len: int, max_images: int, max_num_seqs: int,
                max_num_batched_tokens: int | None = None):
    from vllm import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    from iv.vlm import MM_KWARGS

    kw = dict(model=model, dtype="bfloat16", gpu_memory_utilization=gpu_util, max_model_len=max_model_len,
              limit_mm_per_prompt={"image": max_images, "video": 0}, mm_processor_kwargs=dict(MM_KWARGS),
              enable_prefix_caching=True, max_num_seqs=max_num_seqs, seed=0)
    if max_num_batched_tokens:
        kw["max_num_batched_tokens"] = max_num_batched_tokens
    return AsyncLLM.from_engine_args(AsyncEngineArgs(**kw))


async def generate(engine, prompt: dict, sp) -> object:
    final = None
    async for out in engine.generate(prompt, sp, request_id=uuid.uuid4().hex):
        final = out
    return final


class Session:
    def __init__(self):
        self.reset(None)

    def reset(self, episode) -> None:
        self.episode = episode
        self.pointer = 0
        self.plan = None
        self.plan_source = None
        self.demos = None
        self.t_sub = None
        self.last_conf = None
        self.n_queries = 0
        self.sub_start_top = None  # top image of the query at which the pointer moved to the current subtask


class IciBackend:
    def __init__(self, a):
        from transformers import AutoProcessor

        from iv.policy_data import Corpus, set_pixels

        self.a = a
        self.corpus = Corpus()
        self.stats = self.corpus.stats
        self.lengths = json.load(open(DATA / "text_lengths.json"))
        self.max_new_tokens = int(self.lengths["max_new_tokens"])
        self.policies, self.processors, self.ckpts = {}, {}, {}
        for spec in a.policy:
            name, path = spec.split("=", 1)
            self.ckpts[name] = path
            self.processors[name] = AutoProcessor.from_pretrained(path)
            set_pixels(self.processors[name], IMG * IMG)
        tok = next(iter(self.processors.values())).tokenizer
        self.digit_ids = {tok.convert_tokens_to_ids(str(d)) for d in range(10)}
        self.allowed = sorted(self.digit_ids | {tok.convert_tokens_to_ids("Ġ"), tok.convert_tokens_to_ids("<|im_end|>")})
        self.icl = any(n in ("r2", "r3") for n in self.ckpts)
        self.encoder = None
        self.lock = threading.Lock()
        if self.icl:
            from iv.retriever import Encoder

            self.encoder = Encoder(a.encoder, device="cuda")
            self.lib_ids = sorted(set(d["id"] for d in self.corpus.demos
                                      if d["split"] == "library" or d["split"] == "held_out"))
            t0 = time.time()
            emb = self.encoder.embed([self.corpus.demo(i) for i in self.lib_ids], batch_size=64)
            self.lib_emb = {i: emb[j] for j, i in enumerate(self.lib_ids)}
            print(f"[iv.server] embedded {len(self.lib_ids)} library micro-demos in {time.time() - t0:.0f}s",
                  flush=True)
            self.plan_processor = AutoProcessor.from_pretrained(a.planner_model)
            set_pixels(self.plan_processor, IMG * IMG)
        # re-retrieval threshold per ICL model: --threshold, or --model_threshold name=value (M3 applies the
        # threshold rule of GOAL.md 4.3 to each ICL model's own closed-loop val)
        self.thresholds = {n: float(a.threshold) for n in self.ckpts}
        for spec in a.model_threshold:
            n, v = spec.split("=", 1)
            if n not in self.ckpts:
                raise SystemExit(f"--model_threshold {spec}: {n} is not served")
            self.thresholds[n] = float(v)
        self.splits = self.corpus.splits
        self.lib_cache = {}
        self.decomp_cache = {}
        self.engines_ready = False
        self.info = {
            "models": sorted(self.ckpts), "checkpoints": self.ckpts, "encoder": a.encoder if self.icl else None,
            "planner_model": a.planner_model if self.icl else None, "threshold": a.threshold,
            "thresholds": self.thresholds,
            "max_new_tokens": self.max_new_tokens, "planner_version": pl.PLANNER_VERSION,
            "prompt_system_sha256": hashlib.sha256((prompts.SYSTEM_VLA0 + prompts.SYSTEM_ICL).encode()).hexdigest(),
            "iv_version": git_describe(IV), "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "gpu_util": {"policy": a.policy_util, "planner": a.planner_util}, "min_new_tokens": a.min_new_tokens,
            "names_sha256": file_sha256(DATA / "subtask_names.json"),
            "stats_sha256": file_sha256(DATA / "stats.json"),
        }

    async def start(self) -> None:
        a = self.a
        for name, path in sorted(self.ckpts.items()):
            max_images = 2 if name == "r1" else 2 * (NUM_DEMOS + 1)
            max_len = 2048 if name == "r1" else 6144
            self.policies[name] = make_engine(path, a.policy_util, max_len, max_images, a.max_num_seqs,
                                              a.max_num_batched_tokens)
        self.planner = None
        if self.icl:
            self.planner = make_engine(a.planner_model, a.planner_util, 2048, 3, a.max_num_seqs)
        self.engines_ready = True
        print(f"[iv.server] engines ready {sorted(self.policies)} planner {self.planner is not None}", flush=True)

    def metadata(self) -> dict:
        return {"ici_vla": self.info}

    def new_session(self) -> Session:
        return Session()

    # -- helpers
    def library_ids(self, library: str, task_index: int) -> np.ndarray:
        from iv.library import library_demo_ids

        key = (library, task_index if library in ("L1", "L_all") else None)
        if key not in self.lib_cache:
            ids = library_demo_ids(library, key[1], self.corpus.demos, self.splits)
            self.lib_cache[key] = (np.asarray(ids), np.stack([self.lib_emb[i] for i in ids]))
        return self.lib_cache[key]

    def has_task_demos(self, library: str, task_index: int) -> bool:
        if task_index in HELD_OUT_TASKS:
            return library in ("L1", "L_all")
        return library == "train"

    async def make_plan(self, task: str, task_index: int, library: str) -> tuple[list[str], str]:
        from iv.gt_planner import plan_episode

        if self.has_task_demos(library, task_index):
            ep = plan_episode(task_index)
            return list(self.corpus.names[str(ep)]), f"episode {ep}"
        if task not in self.decomp_cache:
            from vllm import SamplingParams

            sp = SamplingParams(temperature=0.0, max_tokens=128, seed=0)
            out = await generate(self.planner, vllm_prompt(self.plan_processor, pl.decompose_messages(task)), sp)
            steps = pl.parse_plan(out.outputs[0].text) or [task]
            self.decomp_cache[task] = (steps, out.outputs[0].text)
        return list(self.decomp_cache[task][0]), "decomposition"

    async def is_done(self, task: str, t_sub: str, start_top, top, wrist) -> tuple[bool | None, str]:
        from vllm import SamplingParams

        sp = SamplingParams(temperature=0.0, max_tokens=4, seed=0)
        out = await generate(self.planner,
                             vllm_prompt(self.plan_processor, pl.done_messages(task, t_sub, start_top, top, wrist)), sp)
        return pl.parse_yes(out.outputs[0].text), out.outputs[0].text

    def retrieve(self, library: str, task_index: int, q: dict) -> list[int]:
        ids, emb = self.library_ids(library, task_index)
        with self.lock:
            e = self.encoder.embed([q], batch_size=1)[0]
        sims = emb @ e
        top = np.argsort(-sims)[:NUM_DEMOS]
        return [int(ids[j]) for j in top], [float(sims[j]) for j in top]

    async def ainfer(self, s: Session, req: dict) -> dict:
        from vllm import SamplingParams

        t0 = time.time()
        cell = req["cell"]
        name, library, planner = cell["model"], cell.get("library", "none"), cell.get("planner", "none")
        if name not in self.policies:
            raise RuntimeError(f"model {name} is not served here ({sorted(self.policies)})")
        if req["episode"] != s.episode:
            s.reset(req["episode"])
        task, ti = str(req["prompt"]), int(req["task_index"])
        top, wrist = np.asarray(req["observation/image"]), np.asarray(req["observation/wrist_image"])
        state_text = text.state_to_text(np.asarray(req["observation/state"]), self.stats)
        info = {"model": name, "library": library, "planner": planner, "query": req["query"], "step": req["step"]}
        t_plan = t_ret = 0.0
        if name == "r1":
            q = {"task": task, "t_sub": None, "state_text": state_text, "top": top, "wrist": wrist}
            msgs = prompts.messages("r1", q)
        else:
            tp = time.time()
            if s.plan is None:
                s.plan, s.plan_source = await self.make_plan(task, ti, library)
                info["plan"], info["plan_source"] = s.plan, s.plan_source
                if s.plan_source == "decomposition":
                    info["decomposition_raw"] = self.decomp_cache[task][1]
            if s.sub_start_top is None:
                s.sub_start_top = top
            if planner == "gt":
                g = int(req["gt_subtask"])
                if g < 0:
                    raise RuntimeError("planner gt but the client sent no gt_subtask")
                new = min(max(s.pointer, g), len(s.plan) - 1)
                if new != s.pointer:
                    s.pointer, s.sub_start_top = new, top
            elif planner == "vlm":
                if req["query"] > 0 and s.pointer < len(s.plan) - 1:
                    done, raw = await self.is_done(task, s.plan[s.pointer], s.sub_start_top, top, wrist)
                    info["planner_answer"] = raw
                    if done:
                        s.pointer += 1
                        s.sub_start_top = top
            else:
                raise RuntimeError(f"planner {planner!r} for an ICL model")
            t_plan = time.time() - tp
            t_sub = s.plan[s.pointer]
            why = []
            if s.demos is None:
                why.append("first")
            if s.t_sub is not None and t_sub != s.t_sub:
                why.append("t_sub")
            thr = self.thresholds[name]
            if s.last_conf is not None and s.last_conf < thr:
                why.append("confidence")
            q = {"task": task, "t_sub": t_sub, "state_text": state_text, "top": top, "wrist": wrist}
            if why:
                tr = time.time()
                s.demos, sims = await asyncio.to_thread(self.retrieve, library, ti, q)
                t_ret = time.time() - tr
                info["similarities"] = sims
            s.t_sub = t_sub
            msgs = prompts.messages("icl", q, [self.corpus.demo(i) for i in s.demos])
            dm = [self.corpus.demos[i] for i in s.demos]
            info.update(t_sub=t_sub, pointer=s.pointer, n_subtasks=len(s.plan), retrieved_now=bool(why),
                        retrieve_reason=why, threshold=thr,
                        retrieved=[{"id": d["id"], "task_index": d["task_index"], "episode": d["episode_index"],
                                    "chunk": d["chunk"], "subtask": d["subtask"], "split": d["split"]} for d in dm])
        sp = SamplingParams(temperature=0.0, max_tokens=self.max_new_tokens, logprobs=0,
                            allowed_token_ids=self.allowed, seed=0, min_tokens=self.a.min_new_tokens)
        tg = time.time()
        out = await generate(self.policies[name], vllm_prompt(self.processors[name], msgs), sp)
        t_gen = time.time() - tg
        o = out.outputs[0]
        probs = [float(np.exp(lp[tid].logprob)) for tid, lp in zip(o.token_ids, o.logprobs or []) if
                 tid in self.digit_ids and tid in lp]
        conf = float(np.mean(probs)) if probs else 0.0
        acts, rinfo = text.parse_actions(o.text, self.stats)
        s.last_conf = conf
        s.n_queries += 1
        info.update(confidence=conf, repaired=rinfo["repaired"], readout=rinfo, n_tokens=len(o.token_ids),
                    finish_reason=o.finish_reason, prompt_tokens=len(out.prompt_token_ids or []),
                    gen_seconds=round(t_gen, 3), plan_seconds=round(t_plan, 3), retrieve_seconds=round(t_ret, 3),
                    total_seconds=round(time.time() - t0, 3))
        return {"actions": acts, "info": info, "episode": req["episode"]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--policy", action="append", required=True, help="name=checkpoint (r1, r2, r3)")
    p.add_argument("--encoder", default=None)
    p.add_argument("--planner_model", default=str(MODELS / "Qwen3-VL-8B-Instruct"))
    p.add_argument("--threshold", type=float, default=0.65, help="re-retrieval confidence threshold")
    p.add_argument("--model_threshold", action="append", default=[],
                   help="name=value: the threshold of one ICL model (overrides --threshold)")
    p.add_argument("--policy_util", type=float, default=0.14)
    p.add_argument("--planner_util", type=float, default=0.24)
    p.add_argument("--max_num_seqs", type=int, default=4)
    p.add_argument("--max_num_batched_tokens", type=int, default=8192)
    p.add_argument("--min_new_tokens", type=int, default=0,
                   help="throughput test with an untrained policy only: generate at least this many tokens")
    a = p.parse_args()
    from iv.wsserver import Server

    backend = IciBackend(a)

    class Srv(Server):
        async def run(self):
            await backend.start()
            print(f"[iv.server] start {json.dumps(backend.info)}", flush=True)
            await super().run()

    Srv(backend, port=a.port).serve_forever()


if __name__ == "__main__":
    main()
