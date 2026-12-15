"""Training samples of the policies (GOAL.md 4.2). VLM environment.

A query is one frame f of a policy-split episode (training tasks only); its target is actions[f : f + 25] (the last
action repeated past the end of the episode), its subtask the gripper segment that contains f.
  r1 (VLA-0 style baseline): query only (task, top / wrist image, state); masking on.
  r2 (naive ICL): the 3 retrieved micro-demos (data/retrieval/policy_top3.npy from M2) + query with T_sub; masking off.
  r3 (ICI-VLA): as r2, masking on (Target Action Masking).
Masking (r1, r3; GOAL.md 4.2): per sample a ratio u ~ U[0, 0.5]; round(u * n) of the n target action tokens (digits
and spaces: Qwen's tokenizer makes one token of every character of the action text) are replaced by the [MASK] token
in the input, and the loss skips them. Loss: the assistant's action tokens and its closing <|im_end|>.
"""

from __future__ import annotations

import json
import random

import numpy as np

from iv import prompts, text
from iv.consts import DATA, HELD_OUT_TASKS, K

MASK_TOKEN = "[MASK]"
MASK_MAX = 0.5
IM_START, IM_END = "<|im_start|>", "<|im_end|>"


def add_mask_token(tokenizer) -> int:
    if MASK_TOKEN not in tokenizer.get_vocab():
        tokenizer.add_tokens([MASK_TOKEN], special_tokens=True)
    return tokenizer.convert_tokens_to_ids(MASK_TOKEN)


def set_pixels(processor, pixels: int) -> None:
    """min_pixels = max_pixels = pixels (GOAL.md 3.2: a 224 image stays 224, 49 visual tokens)."""
    ip = processor.image_processor
    ip.size = {"shortest_edge": pixels, "longest_edge": pixels}
    for k in ("min_pixels", "max_pixels"):
        if hasattr(ip, k):
            setattr(ip, k, pixels)


class Corpus:
    """Everything a sample needs: index arrays, frames (memmap), names, stats, micro-demos."""

    def __init__(self, names_file: str = "subtask_names.json"):
        from iv.build_index import load_index, open_frames

        ix, fr = load_index()
        self.ix = ix
        self.eps = {e["episode_index"]: e for e in ix["episodes"]}
        self.tasks = ix["tasks"]
        self.actions = fr["actions"].astype(np.float64)
        self.state = fr["state"].astype(np.float64)
        self.top, self.wrist = open_frames()
        self.stats = json.load(open(DATA / "stats.json"))
        self.segments = json.load(open(DATA / "segments.json"))
        self.names = json.load(open(DATA / names_file))["names"]
        self.demos = json.load(open(DATA / "microdemos.json"))
        self.splits = json.load(open(DATA / "splits.json"))

    def t_sub(self, ep: int, f: int) -> str:
        segs = self.segments[str(ep)]["segments"]
        j = next(j for j, s in enumerate(segs) if s["start"] <= f < s["end"])
        return self.names[str(ep)][j]

    def targets(self, ep: int, f: int) -> np.ndarray:
        e = self.eps[ep]
        idx = np.minimum(np.arange(f, f + K), e["length"] - 1)
        return self.actions[e["offset"] + idx]

    def frame(self, ep: int, f: int, with_actions: bool) -> dict:
        e = self.eps[ep]
        g = e["offset"] + f
        d = {"task": self.tasks[str(e["task_index"])], "t_sub": self.t_sub(ep, f),
             "state_text": text.state_to_text(self.state[g], self.stats),
             "top": np.asarray(self.top[g]), "wrist": np.asarray(self.wrist[g])}
        if with_actions:
            d["action_text"] = text.actions_to_text(self.targets(ep, f), self.stats)
        return d

    def demo(self, demo_id: int) -> dict:
        m = self.demos[demo_id]
        assert m["id"] == demo_id
        return self.frame(m["episode_index"], m["start"], with_actions=True)

    def policy_queries(self, splits: tuple[str, ...] = ("policy",)) -> np.ndarray:
        """[N, 2] (episode_index, frame) of every frame of the training tasks' episodes of `splits`, task by task, in
        episode order. R2 / R3: the policy split (146,036 frames); R1, which has no library (GOAL.md 3.1): the
        library and the policy splits (207,681 frames, the frames of data/stats.json)."""
        rows = []
        for t, d in sorted(self.splits["tasks"].items(), key=lambda kv: int(kv[0])):
            if d["role"] != "train":
                continue
            assert int(t) not in HELD_OUT_TASKS
            eps = d["policy"] if tuple(splits) == ("policy",) else sorted(ep for s in splits for ep in d[s])
            for ep in eps:
                rows += [(ep, f) for f in range(self.eps[ep]["length"])]
        return np.asarray(rows, np.int64)


def build_messages(corpus: Corpus, kind: str, ep: int, f: int, demo_ids=None) -> tuple[list[dict], str]:
    q = corpus.frame(ep, f, with_actions=False)
    target = text.actions_to_text(corpus.targets(ep, f), corpus.stats)
    if kind == "r1":
        msgs = prompts.messages("r1", q, target_text=target)
    else:
        msgs = prompts.messages("icl", q, [corpus.demo(int(i)) for i in demo_ids], target_text=target)
    return msgs, target


def tokenize(processor, msgs: list[dict], mask_id: int | None, rng: random.Random | None, mask_max: float = MASK_MAX,
             im_start_id: int | None = None) -> dict:
    """-> input_ids [L], attention_mask, labels, pixel_values, image_grid_thw, n_target, n_masked (torch tensors)."""
    import torch

    tok = processor.tokenizer
    chat = processor.apply_chat_template(prompts.strip_images(msgs), tokenize=False)
    from PIL import Image

    imgs = [Image.fromarray(np.ascontiguousarray(im)) for im in prompts.images_of(msgs)]
    enc = processor(text=[chat], images=imgs, return_tensors="pt")
    ids = enc["input_ids"][0]
    im_start = im_start_id if im_start_id is not None else tok.convert_tokens_to_ids(IM_START)
    im_end = tok.convert_tokens_to_ids(IM_END)
    starts = (ids == im_start).nonzero().flatten().tolist()
    a0 = starts[-1] + 3  # "<|im_start|>", "assistant", "\n"
    assert tok.decode(ids[starts[-1]:a0]) == "<|im_start|>assistant\n", tok.decode(ids[starts[-1]:a0])
    ends = (ids == im_end).nonzero().flatten().tolist()
    a1 = [e for e in ends if e > a0][0]  # the assistant's <|im_end|>
    labels = torch.full_like(ids, -100)
    labels[a0:a1 + 1] = ids[a0:a1 + 1]
    n_target = a1 - a0
    n_masked = 0
    if mask_id is not None:
        u = rng.uniform(0.0, mask_max)
        n_masked = int(round(u * n_target))
        if n_masked:
            pos = torch.tensor(sorted(rng.sample(range(a0, a1), n_masked)))
            ids = ids.clone()
            ids[pos] = mask_id
            labels[pos] = -100
    out = {"input_ids": ids, "attention_mask": enc["attention_mask"][0], "labels": labels,
           "pixel_values": enc["pixel_values"], "image_grid_thw": enc["image_grid_thw"],
           "n_target": n_target, "n_masked": n_masked}
    if "mm_token_type_ids" in enc:
        out["mm_token_type_ids"] = enc["mm_token_type_ids"][0]
    return out


def collate(samples: list[dict], pad_id: int) -> dict:
    import torch

    L = max(len(s["input_ids"]) for s in samples)
    B = len(samples)
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    att = torch.zeros((B, L), dtype=torch.long)
    lab = torch.full((B, L), -100, dtype=torch.long)
    mm = torch.zeros((B, L), dtype=torch.long) if "mm_token_type_ids" in samples[0] else None
    for i, s in enumerate(samples):
        n = len(s["input_ids"])
        ids[i, :n], att[i, :n], lab[i, :n] = s["input_ids"], s["attention_mask"], s["labels"]
        if mm is not None:
            mm[i, :n] = s["mm_token_type_ids"]
    out = {"input_ids": ids, "attention_mask": att, "labels": lab,
           "pixel_values": torch.cat([s["pixel_values"] for s in samples]),
           "image_grid_thw": torch.cat([s["image_grid_thw"] for s in samples]),
           "n_target": sum(s["n_target"] for s in samples), "n_masked": sum(s["n_masked"] for s in samples)}
    if mm is not None:
        out["mm_token_type_ids"] = mm
    return out
