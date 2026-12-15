"""Tuning of the VLM planner's completion question on training tasks only (GOAL.md 4.3). VLM environment, 1 GPU.

  python scripts/planner_tune.py --out outputs/m1/planner_tune.json

Queries: the training tasks' val episodes (positions 15-16); for every segment j but the last, the middle frame of
segment j (expected: not complete) and the middle frame of segment j + 1 (expected: complete; the gripper command
changes at the segment boundary and the grasp / release itself takes a few more steps, so a frame just after the
boundary is often not yet complete). Variants (the prompt texts are in VARIANTS):
  yesno_v1 : iv.planner DONE version 1 (yes / no on the current subtask);
  yesno_v2 : the same question with the subtask's next step named, asking whether the robot has finished the
             current subtask and is ready for (or already doing) the next;
  ab       : which of the two subtasks (current, next) the robot is doing now (A / B); B = complete.
"""

from __future__ import annotations

import argparse
import json
import pathlib

from iv.consts import MODELS

VARIANTS = {
    "yesno_v1": (
        "A robot arm is performing the task: \"{task}\".\n"
        "Its current subtask is: \"{t_sub}\".\n"
        "The first image is the top camera view and the second image the wrist camera view, both taken now.\n"
        "Has the robot completed the current subtask? Answer with yes or no only."),
    "yesno_v2": (
        "A robot arm is performing the task: \"{task}\".\n"
        "Its current subtask is: \"{t_sub}\". The next subtask is: \"{t_next}\".\n"
        "The first image is the top camera view and the second image the wrist camera view, both taken now.\n"
        "Is the current subtask finished, so that the robot should now do the next subtask? Answer with yes or no "
        "only."),
    "yesno_ctx": (
        "A robot arm is performing the task: \"{task}\".\n"
        "Its current subtask is: \"{t_sub}\".\n"
        "The first image is the top camera view when the current subtask began. The second and third images are "
        "the top and wrist camera views now.\n"
        "Has the robot completed the current subtask? Answer with yes or no only."),
    "yesno_hint": (
        "A robot arm is performing the task: \"{task}\".\n"
        "Its current subtask is: \"{t_sub}\".\n"
        "The first image is the top camera view and the second image the wrist camera view, both taken now.\n"
        "A grasping subtask is complete once the object is held between the gripper fingers; a placing subtask is "
        "complete once the object rests at its target and the gripper has opened.\n"
        "Has the robot completed the current subtask? Answer with yes or no only."),
    "ab": (
        "A robot arm is performing the task: \"{task}\".\n"
        "The first image is the top camera view and the second image the wrist camera view, both taken now.\n"
        "Which subtask is the robot doing now?\n"
        "A: \"{t_sub}\"\nB: \"{t_next}\"\n"
        "Answer with A or B only."),
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(MODELS / "Qwen3-VL-8B-Instruct"))
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from vllm import SamplingParams

    from iv.policy_data import Corpus
    from iv.vlm import image_part, make_llm

    c = Corpus()
    llm = make_llm(a.model, 0.85, max_model_len=4096, max_images=3, max_num_seqs=128)
    train = [int(t) for t, d in c.splits["tasks"].items() if d["role"] == "train"]
    keys = []
    for t in train:
        for ep in c.splits["tasks"][str(t)]["val"]:
            segs = c.segments[str(ep)]["segments"]
            names = c.names[str(ep)]
            for j in range(len(segs) - 1):
                for label, s in (("no", segs[j]), ("yes", segs[j + 1])):
                    keys.append({"task_index": t, "episode": ep, "segment": j, "expected": label,
                                 "frame": (s["start"] + s["end"]) // 2, "t_sub": names[j], "t_next": names[j + 1],
                                 "start_frame": segs[j]["start"]})
    res = {"n": len(keys), "variants": {}}
    for name, tmpl in VARIANTS.items():
        reqs = []
        for k in keys:
            g = c.eps[k["episode"]]["offset"] + k["frame"]
            txt = tmpl.format(task=c.tasks[str(k["task_index"])], t_sub=k["t_sub"], t_next=k["t_next"])
            ims = [image_part(c.top[g]), image_part(c.wrist[g])]
            if name == "yesno_ctx":
                ims = [image_part(c.top[c.eps[k["episode"]]["offset"] + k["start_frame"]])] + ims
            reqs.append([{"role": "user", "content": ims + [{"type": "text", "text": txt}]}])
        outs = llm.chat(reqs, SamplingParams(temperature=0.0, max_tokens=1, seed=0, logprobs=20), use_tqdm=False)
        conf = {"yes": {"yes": 0, "no": 0, "other": 0}, "no": {"yes": 0, "no": 0, "other": 0}}
        answers, scores = [], []
        pos_words = ("b",) if name == "ab" else ("yes",)
        neg_words = ("a",) if name == "ab" else ("no",)
        for k, o in zip(keys, outs):
            lp = o.outputs[0].logprobs[0]
            import math
            pp = sum(math.exp(v.logprob) for v in lp.values() if (v.decoded_token or "").strip().lower() in pos_words)
            pn = sum(math.exp(v.logprob) for v in lp.values() if (v.decoded_token or "").strip().lower() in neg_words)
            scores.append(pp / (pp + pn) if pp + pn > 0 else 0.5)
            t = o.outputs[0].text.strip().lower()
            if name == "ab":
                ans = "yes" if t.startswith("b") else ("no" if t.startswith("a") else "other")
            else:
                ans = "yes" if t.startswith("yes") else ("no" if t.startswith("no") else "other")
            conf[k["expected"]][ans] += 1
            answers.append(o.outputs[0].text)
        acc = (conf["yes"]["yes"] + conf["no"]["no"]) / len(keys)
        import numpy as np
        y = np.array([k["expected"] == "yes" for k in keys])
        sc = np.array(scores)
        order = np.argsort(-sc)
        # AUC (rank statistic) and the best threshold on these training-task queries
        ranks = np.empty(len(sc))
        ranks[np.argsort(sc, kind="mergesort")] = np.arange(1, len(sc) + 1)
        auc = (ranks[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())
        best = max(((float(((sc >= t) == y).mean()), float(t)) for t in np.unique(sc)), key=lambda x: x[0])
        res["variants"][name] = {"prompt": tmpl, "accuracy_greedy": acc, "confusion_expected_vs_answer": conf,
                                 "answers": answers, "scores": scores, "auc": float(auc),
                                 "best_threshold_accuracy": best[0], "best_threshold": best[1]}
        print(f"{name}: greedy accuracy {acc:.3f} {conf}; AUC {auc:.3f}; best threshold {best[1]:.4f} -> "
              f"accuracy {best[0]:.3f}", flush=True)
    res["queries"] = keys
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
