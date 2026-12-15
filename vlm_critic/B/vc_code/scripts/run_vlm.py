"""Zero-shot VLM scoring of query files with vLLM, data-parallel over GPUs (one engine per GPU), vlm_critic/GOAL.md 4.4.

  python scripts/run_vlm.py --method zs_qwen3vl8b --queries demo_gx_val_done demo_gx_val_sub --gpus 0,1,2,3,4,5,6,7
  python scripts/run_vlm.py --method zs_qwen3vl8b --queries demo_gx_val_done --gpus 7 --limit 2000 --tag speed

Writes outputs/predictions/<method>/<query file>.jsonl (qid, score, status, and the generated text where there is one;
--tag writes outputs/predictions/_runs/<method>_<tag>/ instead, for throughput tests) and a .meta.json with the model,
its sha256 manifest, the sampling settings, the vc code version, timing and the status counts. Shards resume: queries
already in a shard file are skipped.

Methods
  zs_qwen3vl8b       Qwen3-VL-8B-Instruct, answer mode (done, sub)
  zs_qwen3vl8b_cot   Qwen3-VL-8B-Instruct, reasoning mode (done, sub)
  zs_gvl             Qwen3-VL-8B-Instruct, GVL prompt (gvl)
  zs_roboreward      RoboReward-8B, its prompt, the done query's top frames as a 1 fps video (done)
  zs_sole            SOLE-R1-8B, its system prompt and static-view first/current template (done)
  zs_qwen35_9b       Qwen3.5-9B, answer mode (done, sub)
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import threading
import time

VA = "/high_perf_store3/users/fuhu/zero-wam/vlm_critic/A"
METHODS = {
    "zs_qwen3vl8b": {"model": "Qwen3-VL-8B-Instruct", "kind": "yesno", "mode": "answer", "types": ("done", "sub")},
    "zs_qwen3vl8b_cot": {"model": "Qwen3-VL-8B-Instruct", "kind": "yesno", "mode": "reason", "types": ("done", "sub")},
    "zs_gvl": {"model": "Qwen3-VL-8B-Instruct", "kind": "gvl", "types": ("gvl",)},
    "zs_roboreward": {"model": "RoboReward-8B", "kind": "roboreward", "types": ("done",)},
    "zs_sole": {"model": "SOLE-R1-8B", "kind": "sole", "types": ("done",)},
    # Qwen3.5's chat template opens a <think> block by default; the answer mode closes it empty (enable_thinking=False,
    # the template's own switch) so that the first generated token is the answer, as for Qwen3-VL-8B-Instruct.
    # Its gated-delta-net layers use vLLM's Triton/FLA prefill kernel: the FlashInfer one is compiled at run time with
    # the system nvcc (CUDA 11.8 here), which has no -std=c++20, and the engine dies (logs/m3, 19:07)
    "zs_qwen35_9b": {"model": "Qwen3.5-9B", "kind": "yesno", "mode": "answer", "types": ("done", "sub"),
                     "chat_kwargs": {"enable_thinking": False}, "llm_kwargs": {"gdn_prefill_backend": "triton"}},
}
BATCH = 192


def out_dir(method: str, tag: str | None) -> str:
    from vc import paths as P

    return f"{P.PREDICTIONS}/{method}" if not tag else f"{P.PREDICTIONS}/_runs/{method}_{tag}"


def load_queries(names: list[str], limit: int | None, types, fraction: float = 1.0) -> dict[str, list[dict]]:
    from vc import paths as P
    from vc import queries as Q

    out = {}
    for n in names:
        path = n if n.endswith(".jsonl") else f"{P.QUERIES}/{n}.jsonl"  # a path: ad-hoc val files (smoke tests)
        n = os.path.basename(path)[:-len(".jsonl")]
        with open(path) as f:
            qs = [json.loads(line) for line in f]
        if qs and qs[0]["type"] not in types:
            raise SystemExit(f"{n}: query type {qs[0]['type']} is not scored by this method ({types})")
        qs = Q.subset(qs, fraction)  # GOAL.md 3.4 subset rule (val / test_seen only)
        if limit:
            # evenly spaced queries (deterministic), so a short run covers many episodes
            step = max(1, len(qs) // limit)
            qs = qs[::step][:limit]
        out[n] = qs
    return out


def git_describe(path: str) -> str:
    try:
        return subprocess.run(["git", "-C", path, "describe", "--tags", "--always", "--dirty"], capture_output=True,
                              text=True, timeout=60).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


# ---------------------------------------------------------------------------------------------------------------------
# worker

class Worker:
    def __init__(self, method: str, gpu_mem: float):
        from transformers import AutoProcessor
        from vllm import LLM

        self.cfg = METHODS[method]
        self.method = method
        self.model_dir = f"{VA}/models/{self.cfg['model']}"
        self.processor = AutoProcessor.from_pretrained(self.model_dir)
        self.tok = self.processor.tokenizer
        kind = self.cfg["kind"]
        limit = {"image": 17} if kind in ("yesno", "gvl") else ({"image": 1} if kind == "sole" else {"video": 1})
        # every image of these prompts is 256 x 256 (vc.frames); the size limit only keeps vLLM's memory profiling (it
        # builds dummy inputs at the processor's largest image size) to the size actually used
        mm_kwargs = {"size": {"shortest_edge": 65536, "longest_edge": 65536}} if kind in ("yesno", "gvl") else None
        self.llm = LLM(model=self.model_dir, dtype="bfloat16", max_model_len=6144, gpu_memory_utilization=gpu_mem,
                       limit_mm_per_prompt=limit, enable_prefix_caching=True, max_num_seqs=256, seed=0,
                       max_num_batched_tokens=16384, mm_processor_kwargs=mm_kwargs, **self.cfg.get("llm_kwargs", {}))
        self.pool = cf.ThreadPoolExecutor(16)

    # -- inputs
    def _images(self, parts):
        from PIL import Image

        from vc import sources as S

        refs = [p[1] for p in parts if p[0] == "image"]
        by_ep = collections.defaultdict(list)
        for eid, cam, f in refs:
            by_ep[(eid, cam)].append(f)
        got = {}
        for (eid, cam), fs in by_ep.items():
            for f, img in zip(fs, S.read_frames(eid, cam, fs)):
                got[(eid, cam, f)] = Image.fromarray(img)
        return [got[r] for r in refs]

    def _chat(self, parts, system: str | None = None) -> str:
        content = [{"type": "image"} if p[0] == "image" else {"type": "text", "text": p[1]} for p in parts]
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": content}]
        return self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                  **self.cfg.get("chat_kwargs", {}))

    def build(self, q: dict):
        from vc import prompts as PR
        from vc import sources as S

        kind = self.cfg["kind"]
        if kind == "yesno":
            parts = PR.prompt(q, self.cfg["mode"])
            return {"prompt": self._chat(parts), "multi_modal_data": {"image": self._images(parts)}}
        if kind == "gvl":
            parts = PR.gvl_prompt(q)
            return {"prompt": self._chat(parts), "multi_modal_data": {"image": self._images(parts)}}
        if kind == "roboreward":
            import numpy as np

            frames = np.stack(S.read_frames(q["episode"], "top", q["top"]))
            if len(frames) == 1:  # a video needs two frames (rewardgen repeats a single frame)
                frames = np.concatenate([frames, frames])
            n = len(frames)
            meta = {"fps": 1.0, "duration": float(n), "total_num_frames": n, "frames_indices": list(range(n)),
                    "video_backend": "opencv", "do_sample_frames": False}
            msgs = [{"role": "user", "content": [{"type": "video"},
                                                 {"type": "text", "text": PR.ROBOREWARD_PROMPT.format(
                                                     instruction=q["instruction"])}]}]
            text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            return {"prompt": text, "multi_modal_data": {"video": [(frames, meta)]}}
        if kind == "sole":
            from PIL import Image

            first, cur = S.read_frames(q["episode"], "top", [q["top"][0], q["top"][-1]])
            comp = sole_composite(first, cur)
            text = self._chat([("image", None), ("text", PR.SOLE_USER.format(task_description=q["instruction"]))],
                              system=PR.SOLE_SYSTEM)
            return {"prompt": text, "multi_modal_data": {"image": [Image.fromarray(comp)]}}
        raise ValueError(kind)

    def sampling(self):
        from vllm import SamplingParams

        from vc import prompts as PR

        kind = self.cfg["kind"]
        if kind == "yesno" and self.cfg["mode"] == "answer":
            return SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
        if kind == "yesno":
            return SamplingParams(temperature=0.0, max_tokens=PR.REASON_MAX_TOKENS, logprobs=20)
        if kind == "gvl":
            return SamplingParams(temperature=0.0, max_tokens=PR.GVL_MAX_TOKENS)
        if kind == "roboreward":
            return SamplingParams(temperature=0.0, max_tokens=PR.ROBOREWARD_MAX_TOKENS, logprobs=20)
        if kind == "sole":  # rewardgen: temperature 0 (greedy), max_tokens 1000
            return SamplingParams(temperature=0.0, max_tokens=PR.SOLE_MAX_TOKENS)
        raise ValueError(kind)

    # -- readouts
    def _top(self, lp: dict) -> dict[str, float]:
        out: dict[str, float] = {}
        for tid, x in lp.items():
            s = x.decoded_token if x.decoded_token is not None else self.tok.decode([tid])
            out[s] = max(out.get(s, -1e9), x.logprob)
        return out

    def readout(self, q: dict, o) -> dict:
        from vc import prompts as PR

        kind = self.cfg["kind"]
        c = o.outputs[0]
        text = c.text
        cut = c.finish_reason == "length"
        if kind == "yesno" and self.cfg["mode"] == "answer":
            p = PR.yes_prob(self._top(c.logprobs[0])) if c.logprobs else None
            return {"score": 0.5 if p is None else p, "status": "ok" if p is not None else "no_yes_no",
                    "first_token": text}
        if kind == "yesno":
            toks = [self.tok.decode([t]) for t in c.token_ids]
            pos, p = answer_prob(toks, [self._top(lp) for lp in c.logprobs])
            if p is None:
                status = "truncated" if cut else "no_answer"
                return {"score": 0.5, "status": status, "text": text}
            return {"score": p, "status": "ok", "text": text}
        if kind == "gvl":
            vals = PR.gvl_parse(text, len(q["frames"]))
            by_frame = dict(zip(q["frames"], vals))
            prog = [by_frame[f] for f in q["frames_time_order"]]
            last = prog[-1]
            ok = all(v is not None for v in vals)
            return {"score": last if last is not None else float("nan"), "progress": prog,
                    "status": "ok" if ok else ("truncated" if cut else "missing_frames"), "text": text}
        if kind == "roboreward":
            score, status = None, "no_answer"
            toks = [self.tok.decode([t]) for t in c.token_ids]
            acc = ""
            for i, t in enumerate(toks):
                if "ANSWER" in acc.upper() and ":" in acc.split("ANSWER")[-1] and t.strip():
                    score = PR.roboreward_expectation(self._top(c.logprobs[i]))
                    status = "ok" if score is not None else "no_digit"
                    break
                acc += t
            return {"score": float("nan") if score is None else score, "status": status, "text": text}
        if kind == "sole":
            v = PR.sole_parse(text)
            return {"score": float("nan") if v is None else v, "status": "ok" if v is not None else
                    ("truncated" if cut else "no_answer"), "text": text}
        raise ValueError(kind)

    def run(self, qs: list[dict], path: str) -> None:
        done = set()
        if os.path.exists(path):
            with open(path) as f:
                for line in f:
                    try:
                        done.add(json.loads(line)["qid"])
                    except Exception:  # noqa: BLE001 (a cut last line from a killed run)
                        pass
        todo = [q for q in qs if q["qid"] not in done]
        sp = self.sampling()
        batches = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]
        print(f"[{self.method}] {len(qs)} queries, {len(todo)} to do, {len(batches)} batches -> {path}", flush=True)
        nxt = self.pool.submit(lambda b: list(self.pool.map(self.build, b)), batches[0]) if batches else None
        t0, n = time.time(), 0
        with open(path, "a") as f:
            for bi, b in enumerate(batches):
                inputs = nxt.result()
                if bi + 1 < len(batches):
                    nxt = self.pool.submit(lambda bb: list(self.pool.map(self.build, bb)), batches[bi + 1])
                outs = self.llm.generate(inputs, sp, use_tqdm=False)
                for q, o in zip(b, outs):
                    r = self.readout(q, o)
                    f.write(json.dumps({"qid": q["qid"], **r}) + "\n")
                f.flush()
                n += len(b)
                if bi % 10 == 0 or bi + 1 == len(batches):
                    dt = time.time() - t0
                    print(f"[{self.method}] {n}/{len(todo)} in {dt:.0f}s ({n / max(dt, 1e-6):.2f} q/s)", flush=True)


def answer_prob(toks: list[str], tops: list[dict[str, float]]):
    """Normalised P(yes) on the answer position after '<answer>' (vc.prompts.answer_position); where the token that
    completes '<answer>' already carries the answer, the alternatives at that position are read with the same prefix."""
    from vc import prompts as PR

    text = ""
    for i, tok in enumerate(toks):
        before = text
        text += tok
        if "<answer>" in text:
            tail = text.split("<answer>", 1)[1]
            if tail.strip():
                alt = {}
                for s, lp in tops[i].items():
                    cand = before + s
                    if "<answer>" in cand:
                        k = cand.split("<answer>", 1)[1].lstrip()
                        alt[k] = max(alt.get(k, -1e9), lp)
                return i, PR.yes_prob(alt)
            j = i + 1
            while j < len(toks) and not toks[j].strip():
                j += 1
            if j >= len(toks):
                return None, None
            return j, PR.yes_prob(tops[j])
    return None, None


def sole_composite(first, cur):
    """rewardgen sole.py create_composite_frame(view_type='static', from_zero=True): each view resized with padding to
    384 x 384 (cv2 INTER_AREA), 5 px black column between them."""
    import cv2
    import numpy as np

    def rp(img, size=384):
        h, w = img.shape[:2]
        s = size / max(h, w)
        nw, nh = int(w * s), int(h * s)
        r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        out = np.zeros((size, size, 3), np.uint8)
        y, x = (size - nh) // 2, (size - nw) // 2
        out[y:y + nh, x:x + nw] = r
        return out

    return np.hstack([rp(first), np.zeros((384, 5, 3), np.uint8), rp(cur)])


def worker_main(args) -> None:
    w = Worker(args.method, args.gpu_mem)
    qs_all = load_queries(args.queries, args.limit, METHODS[args.method]["types"], args.fraction)
    d = out_dir(args.method, args.tag)
    for name, qs in qs_all.items():
        mine = [q for i, q in enumerate(qs) if shard_of(q, args.nshard) == args.shard]
        w.run(mine, f"{d}/{name}.shard{args.shard:02d}.jsonl")


def shard_of(q: dict, n: int) -> int:
    import zlib

    return zlib.crc32(q["episode"].encode()) % n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=list(METHODS))
    ap.add_argument("--queries", nargs="+", required=True, help="query file names without .jsonl")
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--per_gpu", type=int, default=1)
    ap.add_argument("--gpu_mem", type=float, default=0.85)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--fraction", type=float, default=1.0, help="subset rule fraction (vc.queries.subset)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    args = ap.parse_args()
    if args.worker:
        worker_main(args)
        return
    from vc import paths as P

    d = out_dir(args.method, args.tag)
    os.makedirs(d, exist_ok=True)
    gpus = args.gpus.split(",")
    slots = [(g, k) for g in gpus for k in range(args.per_gpu)]
    n = len(slots)
    t0 = time.time()
    procs = []
    for i, (g, k) in enumerate(slots):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=g)
        log = open(f"{d}/worker{i:02d}.log", "a")
        cmd = [sys.executable, __file__, "--worker", "--method", args.method, "--queries", *args.queries,
               "--shard", str(i), "--nshard", str(n), "--gpu_mem", str(args.gpu_mem / args.per_gpu)]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        if args.tag:
            cmd += ["--tag", args.tag]
        cmd += ["--fraction", str(args.fraction)]
        procs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
    rcs = [p.wait() for p in procs]
    dt = time.time() - t0
    qs_all = load_queries(args.queries, args.limit, METHODS[args.method]["types"], args.fraction)
    meta_all = {}
    for name, qs in qs_all.items():
        rows = {}
        for i in range(n):
            p = f"{d}/{name}.shard{i:02d}.jsonl"
            if os.path.exists(p):
                for line in open(p):
                    try:
                        r = json.loads(line)
                    except Exception:  # noqa: BLE001
                        continue
                    rows[r["qid"]] = r
        missing = [q["qid"] for q in qs if q["qid"] not in rows]
        with open(f"{d}/{name}.jsonl", "w") as f:
            for q in qs:
                if q["qid"] in rows:
                    f.write(json.dumps(rows[q["qid"]]) + "\n")
        st = collections.Counter(rows[q["qid"]]["status"] for q in qs if q["qid"] in rows)
        meta_all[name] = {"queries": len(qs), "scored": len(qs) - len(missing), "missing": len(missing),
                          "status": dict(st)}
    cfg = METHODS[args.method]
    meta = {"method": args.method, **cfg, "model_dir": f"{VA}/models/{cfg['model']}",
            "model_sha256_manifest": f"{VA}/models/{cfg['model']}.sha256", "gpus": gpus, "per_gpu": args.per_gpu,
            "worker_rcs": rcs, "seconds": round(dt, 1), "fraction": args.fraction, "vc_code_version": git_describe(f"{VA}/code"),
            "host": os.uname().nodename, "time_utc": time.strftime("%F %T", time.gmtime()), "files": meta_all,
            "queries_per_second": round(sum(m["scored"] for m in meta_all.values()) / max(dt, 1e-6), 3)}
    with open(f"{d}/run_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}.meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1))
    sys.exit(0 if all(rc == 0 for rc in rcs) else 1)


if __name__ == "__main__":
    main()
