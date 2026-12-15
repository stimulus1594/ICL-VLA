"""Score query files with one of B's models (vLLM, one engine per GPU, data-parallel), vlm_critic/GOAL.md 5.5.

  python scripts/infer.py --method sft_demo --model_dir models/sft_demo --mode answer \
      --queries demo_gx_val_done demo_gx_val_sub branch_val_done --gpus 0,1,2,3,4,5,6,7

Same engine settings, prompts and readouts as A's runner (vc_code/scripts/run_vlm.py, methods zs_qwen3vl8b and
zs_qwen3vl8b_cot): vc.prompts.prompt(q, mode); answer mode: greedy, 1 token, top-20 logprobs, score = vc.prompts.yes_prob
of the first token (0.5 and status no_yes_no when neither class is among them); reason mode: greedy, up to
vc.prompts.REASON_MAX_TOKENS tokens, score = normalised P(yes) on the first token after <answer> (A's answer_prob,
imported from the clone), 0.5 with status no_answer / truncated otherwise.

Writes outputs/predictions/<method>/<query file>.jsonl (qid, score, status, text in reason mode) and a run meta json.
--fraction f applies vc.queries.subset (val / test_seen files of a slow method, GOAL.md 3.4). --subset last_done keeps only the last-frame done queries (GRPO checkpoint selection by val AUC_end). --out_root writes
elsewhere (checkpoint sweeps). Shards resume. The guard is 'val' unless a test query file is given (then 'test').
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import time
import zlib

VB = "/high_perf_store3/users/fuhu/zero-wam/vlm_critic/B"
BATCH = 192


def git_describe(path: str) -> str:
    try:
        return subprocess.run(["git", "-C", path, "describe", "--tags", "--always", "--dirty"], capture_output=True,
                              text=True, timeout=60).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def guard_mode(names: list[str]) -> str:
    return "test" if any("_test_" in n for n in names) else "val"


def load_queries(names: list[str], subset: str | None, fraction: float = 1.0,
                 limit: int | None = None) -> dict[str, list[dict]]:
    from vc import queries as Q
    from vcb import paths as P

    out = {}
    for n in names:
        path = n if n.endswith(".jsonl") else f"{P.VA_QUERIES}/{n}.jsonl"
        name = os.path.basename(path)[:-len(".jsonl")]
        with open(path) as f:
            qs = [json.loads(line) for line in f]
        if qs and qs[0]["type"] not in ("done", "sub"):
            raise SystemExit(f"{name}: type {qs[0]['type']} is not a yes/no query")
        qs = Q.subset(qs, fraction)  # GOAL.md 3.4 subset rule (val / test_seen only), A's vc.queries.subset
        if subset == "last_done":
            qs = [q for q in qs if q["type"] == "done" and q["is_last"]]
        elif subset:
            raise SystemExit(f"unknown subset {subset}")
        if limit:  # evenly spaced queries (throughput tests, as A's runner)
            qs = qs[::max(1, len(qs) // limit)][:limit]
        out[name] = qs
    return out


def shard_of(q: dict, n: int) -> int:
    return zlib.crc32(q["episode"].encode()) % n


class Worker:
    def __init__(self, model_dir: str, mode: str, gpu_mem: float, max_model_len: int):
        from transformers import AutoProcessor
        from vllm import LLM

        self.mode = mode
        self.processor = AutoProcessor.from_pretrained(model_dir)
        self.tok = self.processor.tokenizer
        # as A's runner at vc_a_m1 (yes/no methods): every image is 256 x 256, the size cap only keeps vLLM's memory
        # profiling to that size
        self.llm = LLM(model=model_dir, dtype="bfloat16", max_model_len=max_model_len, gpu_memory_utilization=gpu_mem,
                       limit_mm_per_prompt={"image": 17}, enable_prefix_caching=True, max_num_seqs=256, seed=0,
                       max_num_batched_tokens=16384,
                       mm_processor_kwargs={"size": {"shortest_edge": 65536, "longest_edge": 65536}})
        self.pool = cf.ThreadPoolExecutor(16)
        sys.path.insert(0, f"{VB}/vc_code/scripts")
        import run_vlm as AR  # A's readout (answer_prob), unchanged

        self.AR = AR

    def build(self, q: dict) -> dict:
        from vc import prompts as PR
        from vcb import chat

        parts = PR.prompt(q, self.mode)
        return {"prompt": chat.prompt_text(self.processor, parts),
                "multi_modal_data": {"image": chat.load_images(parts)}}

    def sampling(self):
        from vllm import SamplingParams

        from vc import prompts as PR

        if self.mode == "answer":
            return SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
        return SamplingParams(temperature=0.0, max_tokens=PR.REASON_MAX_TOKENS, logprobs=20)

    def _top(self, lp: dict) -> dict[str, float]:
        out: dict[str, float] = {}
        for tid, x in lp.items():
            s = x.decoded_token if x.decoded_token is not None else self.tok.decode([tid])
            out[s] = max(out.get(s, -1e9), x.logprob)
        return out

    def readout(self, o) -> dict:
        from vc import prompts as PR

        c = o.outputs[0]
        if self.mode == "answer":
            p = PR.yes_prob(self._top(c.logprobs[0])) if c.logprobs else None
            return {"score": 0.5 if p is None else p, "status": "ok" if p is not None else "no_yes_no",
                    "first_token": c.text}
        toks = [self.tok.decode([t]) for t in c.token_ids]
        pos, p = self.AR.answer_prob(toks, [self._top(lp) for lp in c.logprobs])
        if p is None:
            return {"score": 0.5, "status": "truncated" if c.finish_reason == "length" else "no_answer",
                    "text": c.text, "n_tokens": len(c.token_ids)}
        return {"score": p, "status": "ok", "text": c.text, "n_tokens": len(c.token_ids)}

    def run(self, qs: list[dict], path: str) -> None:
        done = set()
        if os.path.exists(path):
            with open(path) as f:
                for line in f:
                    try:
                        done.add(json.loads(line)["qid"])
                    except Exception:  # noqa: BLE001
                        pass
        todo = [q for q in qs if q["qid"] not in done]
        sp = self.sampling()
        batches = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]
        print(f"{len(qs)} queries, {len(todo)} to do, {len(batches)} batches -> {path}", flush=True)
        nxt = self.pool.submit(lambda b: list(self.pool.map(self.build, b)), batches[0]) if batches else None
        t0, n = time.time(), 0
        with open(path, "a") as f:
            for bi, b in enumerate(batches):
                inputs = nxt.result()
                if bi + 1 < len(batches):
                    nxt = self.pool.submit(lambda bb: list(self.pool.map(self.build, bb)), batches[bi + 1])
                outs = self.llm.generate(inputs, sp, use_tqdm=False)
                for q, o in zip(b, outs):
                    f.write(json.dumps({"qid": q["qid"], **self.readout(o)}) + "\n")
                f.flush()
                n += len(b)
                if bi % 10 == 0 or bi + 1 == len(batches):
                    dt = time.time() - t0
                    print(f"{n}/{len(todo)} in {dt:.0f}s ({n / max(dt, 1e-6):.2f} q/s)", flush=True)


def worker_main(args) -> None:
    from vcb import guard

    guard.install(guard_mode(args.queries))
    w = Worker(args.model_dir, args.mode, args.gpu_mem, args.max_model_len)
    for name, qs in load_queries(args.queries, args.subset, args.fraction, args.limit).items():
        mine = [q for q in qs if shard_of(q, args.nshard) == args.shard]
        w.run(mine, f"{args.out_dir}/{name}.shard{args.shard:02d}.jsonl")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--mode", required=True, choices=("answer", "reason"))
    ap.add_argument("--queries", nargs="+", required=True)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--gpu_mem", type=float, default=0.85)
    ap.add_argument("--max_model_len", type=int, default=6144)
    ap.add_argument("--subset", default=None)
    ap.add_argument("--fraction", type=float, default=1.0, help="subset rule fraction (vc.queries.subset)")
    ap.add_argument("--limit", type=int, default=None, help="evenly spaced queries per file (throughput tests)")
    ap.add_argument("--out_root", default=None)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args()
    if args.worker:
        worker_main(args)
        return
    from vcb import guard
    from vcb import paths as P

    guard.install(guard_mode(args.queries))
    d = f"{args.out_root or P.PREDICTIONS}/{args.method}"
    os.makedirs(d, exist_ok=True)
    gpus = args.gpus.split(",")
    t0 = time.time()
    procs = []
    for i, g in enumerate(gpus):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=g)
        log = open(f"{d}/worker{i:02d}.log", "a")
        cmd = [sys.executable, os.path.abspath(__file__), "--worker", "--method", args.method, "--model_dir",
               args.model_dir, "--mode", args.mode, "--queries", *args.queries, "--shard", str(i), "--nshard",
               str(len(gpus)), "--gpu_mem", str(args.gpu_mem), "--max_model_len", str(args.max_model_len),
               "--out_dir", d]
        if args.subset:
            cmd += ["--subset", args.subset]
        cmd += ["--fraction", str(args.fraction)]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        procs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
    rcs = [p.wait() for p in procs]
    dt = time.time() - t0
    meta_files = {}
    for name, qs in load_queries(args.queries, args.subset, args.fraction, args.limit).items():
        rows = {}
        for i in range(len(gpus)):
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
        meta_files[name] = {"queries": len(qs), "scored": len(qs) - len(missing), "missing": len(missing),
                            "status": dict(st)}
    meta = {"method": args.method, "model_dir": os.path.abspath(args.model_dir), "mode": args.mode,
            "subset": args.subset, "fraction": args.fraction, "limit": args.limit, "gpus": gpus, "worker_rcs": rcs, "seconds": round(dt, 1),
            "queries_per_second": round(sum(m["scored"] for m in meta_files.values()) / max(dt, 1e-6), 3),
            "vc_code_version": git_describe(P.VC_CODE), "vcb_version": git_describe(f"{VB}/code"),
            "host": os.uname().nodename, "time_utc": time.strftime("%F %T", time.gmtime()), "files": meta_files}
    with open(f"{d}/run_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}.meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1))
    sys.exit(0 if all(rc == 0 for rc in rcs) else 1)


if __name__ == "__main__":
    main()
