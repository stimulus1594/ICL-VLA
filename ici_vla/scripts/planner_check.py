"""Offline check of the VLM planner prompts on training tasks only (GOAL.md 4.3: the prompts are tuned only on
training tasks). VLM environment, one GPU:

  python scripts/planner_check.py --out outputs/m1/planner_check.json

(a) DECOMPOSE on the 36 training tasks' instructions, next to the T_sub list of each task's episode 0 (the plan the
    VLM planner uses when the library holds the task's demos);
(b) DONE on the training tasks' val episodes (positions 15-16): for every segment but the last, the question "is
    T_sub(j) complete?" at the segment's middle frame (expected no) and 5 frames after its end (expected yes), with
    the episode's own T_sub names; accuracy and the yes / no confusion.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

from iv.consts import DATA, MODELS


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(MODELS / "Qwen3-VL-8B-Instruct"))
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from vllm import SamplingParams

    from iv import planner as pl
    from iv.gt_planner import plan_episode
    from iv.policy_data import Corpus
    from iv.vlm import image_part, make_llm

    c = Corpus()
    llm = make_llm(a.model, 0.85, max_model_len=4096, max_images=2, max_num_seqs=128)
    train = [int(t) for t, d in c.splits["tasks"].items() if d["role"] == "train"]
    # (a)
    msgs = [pl.decompose_messages(c.tasks[str(t)]) for t in train]
    outs = llm.chat(msgs, SamplingParams(temperature=0.0, max_tokens=128, seed=0), use_tqdm=False)
    dec = []
    for t, o in zip(train, outs):
        ep = plan_episode(t)
        dec.append({"task_index": t, "task": c.tasks[str(t)], "decomposition": pl.parse_plan(o.outputs[0].text),
                    "raw": o.outputs[0].text, "episode0_plan": c.names[str(ep)]})
    # (b)
    reqs, keys = [], []
    for t in train:
        for ep in c.splits["tasks"][str(t)]["val"]:
            segs = c.segments[str(ep)]["segments"]
            e = c.eps[ep]
            for j, s in enumerate(segs[:-1]):
                for label, f in (("no", (s["start"] + s["end"]) // 2), ("yes", min(s["end"] - 1 + 5, e["length"] - 1))):
                    g = e["offset"] + f
                    m = pl.done_messages(c.tasks[str(t)], c.names[str(ep)][j], None, None)
                    m[0]["content"][0] = image_part(c.top[g])
                    m[0]["content"][1] = image_part(c.wrist[g])
                    reqs.append(m)
                    keys.append({"task_index": t, "episode": ep, "segment": j, "frame": f, "expected": label,
                                 "t_sub": c.names[str(ep)][j]})
    t0 = time.time()
    outs = llm.chat(reqs, SamplingParams(temperature=0.0, max_tokens=4, seed=0), use_tqdm=False)
    conf = {"yes": {"yes": 0, "no": 0, "unparsed": 0}, "no": {"yes": 0, "no": 0, "unparsed": 0}}
    for k, o in zip(keys, outs):
        ans = pl.parse_yes(o.outputs[0].text)
        k["answer"] = o.outputs[0].text
        conf[k["expected"]]["unparsed" if ans is None else ("yes" if ans else "no")] += 1
    n = len(keys)
    acc = (conf["yes"]["yes"] + conf["no"]["no"]) / n
    res = {"planner_version": pl.PLANNER_VERSION, "decompose": pl.DECOMPOSE, "done": pl.DONE, "decomposition": dec,
           "done_check": {"n": n, "accuracy": acc, "confusion_expected_vs_answer": conf,
                          "seconds": round(time.time() - t0, 1), "queries": keys}}
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"DONE check on {n} training-task val queries: accuracy {acc:.3f}; {conf}")
    for d in dec[:8]:
        print(d["task"], "->", d["decomposition"], "| ep0", d["episode0_plan"])


if __name__ == "__main__":
    main()
