"""Instruction T_sub of every gripper segment (GOAL.md 3.2): Qwen3-VL-8B-Instruct, zero-shot, greedy.

  python -m iv.segment_names --sample 40 --out data/subtask_names_try.json   # prompt tuning (training tasks only)
  python -m iv.segment_names --out data/subtask_names.json                    # every episode, frozen prompt

The model sees the global instruction, the segment's first and last frames (top camera, 224x224; the frame at
`end - 1` is the segment's last frame) and where the segment sits (its number, how many there are, whether the
gripper is open or closed during it), and answers with one short instruction. The prompt is fixed in this file
(PROMPT_VERSION); it was tuned only on training tasks (--sample draws training-task episodes only). The same
frozen prompt names the held-out tasks' segments (their demos are only test-time libraries, GOAL.md 2).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time

from iv.consts import DATA, HELD_OUT_TASKS, MODELS

PROMPT_VERSION = 3
PROMPT = (
    "A robot arm is performing the task: \"{task}\".\n"
    "The demonstration is cut into {n} segments at the moments the gripper closes and opens. {previous}"
    "This is segment {j} of {n}. {phase}\n"
    "The first image shows the scene at the start of this segment, the second image at its end.\n"
    "Write one short imperative instruction (3 to 10 words) for what the robot does during this segment only, for "
    "example \"pick up the milk\", \"place the milk in the basket\" or \"release the milk and move away\". Name the "
    "objects as the task does. Answer with the instruction only."
)
PHASES = {
    "open_then_closed": "During this segment the gripper is open: the robot reaches an object (or a handle) and grasps "
                        "it at the end of the segment.",
    "open_last": "During this segment the gripper is open: the robot has just released an object and moves away; the "
                 "demonstration ends here.",
    "open_only": "The gripper never closes: the robot pushes or moves something with the open gripper.",
    "closed": "During this segment the gripper is closed: the robot holds an object (or a handle) and moves it; the "
              "gripper opens at the end of the segment.",
    "closed_last": "During this segment the gripper is closed: the robot holds an object (or a handle) and moves it "
                   "until the demonstration ends.",
}


def phase_key(segs: list[dict], j: int) -> str:
    s = segs[j]
    last = j == len(segs) - 1
    if s["phase"] == "closed":
        return "closed_last" if last else "closed"
    if len(segs) == 1:
        return "open_only"
    return "open_last" if last else "open_then_closed"


def previous_text(names: list[str]) -> str:
    if not names:
        return ""
    return "The previous segments were: " + "; ".join(f"{i + 1}. \"{n}\"" for i, n in enumerate(names)) + ". "


def prompt_sha256() -> str:
    return hashlib.sha256(json.dumps({"v": PROMPT_VERSION, "p": PROMPT, "ph": PHASES}).encode()).hexdigest()


def clean(text: str) -> str:
    t = text.strip().splitlines()[0] if text.strip() else ""
    t = t.strip().strip("\"'`").strip()
    t = re.sub(r"[.!]+$", "", t).strip()
    return t[:1].lower() + t[1:] if t else t


def messages(task: str, j: int, n: int, phase: str, first, last, previous: list[str]) -> list[dict]:
    from iv.vlm import image_part

    text = PROMPT.format(task=task, n=n, j=j + 1, phase=PHASES[phase], previous=previous_text(previous))
    return [{"role": "user", "content": [image_part(first), image_part(last), {"type": "text", "text": text}]}]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(MODELS / "Qwen3-VL-8B-Instruct"))
    p.add_argument("--sample", type=int, default=0, help="only this many random training-task episodes")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    a = p.parse_args()
    from vllm import SamplingParams

    from iv.build_index import load_index, open_frames
    from iv.vlm import make_llm

    ix, _ = load_index()
    segs = json.load(open(DATA / "segments.json"))
    tasks = ix["tasks"]
    eps = {e["episode_index"]: e for e in ix["episodes"]}
    todo = sorted(int(k) for k in segs)
    if a.sample:
        train_eps = [ep for ep in todo if segs[str(ep)]["task_index"] not in HELD_OUT_TASKS]
        todo = sorted(random.Random(a.seed).sample(train_eps, a.sample))
    top, _ = open_frames()
    llm = make_llm(a.model, a.gpu_memory_utilization, max_model_len=4096, max_images=2, max_num_seqs=128)
    sp = SamplingParams(temperature=0.0, max_tokens=32, seed=0)
    t0 = time.time()
    names: dict[str, list[str]] = {str(ep): [] for ep in todo}
    raw: dict[str, list[str]] = {str(ep): [] for ep in todo}
    n_seg = 0
    for j in range(max(len(segs[str(ep)]["segments"]) for ep in todo)):
        # pass j names segment j of every episode that has one, with the names of its segments 0..j-1
        reqs, keys = [], []
        for ep in todo:
            e, ss = eps[ep], segs[str(ep)]["segments"]
            if j >= len(ss):
                continue
            s = ss[j]
            first, last = top[e["offset"] + s["start"]], top[e["offset"] + s["end"] - 1]
            reqs.append(messages(tasks[str(e["task_index"])], j, len(ss), phase_key(ss, j), first, last,
                                 names[str(ep)]))
            keys.append(ep)
        outs = llm.chat(reqs, sp, use_tqdm=False)
        for ep, o in zip(keys, outs):
            names[str(ep)].append(clean(o.outputs[0].text))
            raw[str(ep)].append(o.outputs[0].text)
        n_seg += len(keys)
        print(f"pass {j}: {len(keys)} segments", flush=True)
    keys = [None] * n_seg
    json.dump({"model": a.model, "prompt_version": PROMPT_VERSION, "prompt_sha256": prompt_sha256(),
               "prompt": PROMPT, "phases": PHASES, "sample": a.sample, "seed": a.seed,
               "num_segments": len(keys), "seconds": round(time.time() - t0, 1), "names": names, "raw": raw},
              open(a.out, "w"), indent=1)
    print(f"{len(keys)} segments of {len(todo)} episodes named in {time.time() - t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
