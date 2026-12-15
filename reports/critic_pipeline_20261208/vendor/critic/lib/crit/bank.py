"""Feature bank (outputs/features/bank, written by scripts/m1_manifest.py) on the GPU, with the episode table and
the roles used everywhere else:

  role 'train'        gradient steps: split == 'train' and not crit.data.is_val (hdf5 / minhao demos 0-39 of training
                      tasks, gxllll failures of training tasks with rank % 5 in {2, 3, 4})
  role 'val'          calibration and model selection: demos 40-44, gxllll rank % 5 == 1 (still training tasks)
  role 'test_seen'    demos 45-49 of training tasks, gxllll rank % 5 == 0
  role 'test_unseen'  everything of S1, S2, O1, O2
"""

from __future__ import annotations

import collections
import json
import os

import numpy as np
import torch

from crit import data as D

BANK = os.environ.get("CR_BANK", f"{D.FEAT_ROOT}/bank")
SRC_ID = {"hdf5": 0, "gxllll": 1, "minhao": 2}
MAX_SUB = 4


def role_of(e: dict, pu: bool = False) -> str:
    if e["split"] != "train":
        return e["split"]
    if pu and (e["suite"], e["task"]) in D.pu_tasks():
        return "pu"
    if e["source"] == "gxllll":
        return "val" if D.is_val("gxllll", gx_rank=e["rank"]) else "train"
    return "val" if D.is_val(e["source"], demo=e["demo"]) else "train"


class Bank:
    def __init__(self, device="cuda", load_feat=True, pu=False):
        self.device = device
        self.pu = pu
        with open(f"{BANK}/episodes.json") as f:
            self.eps = json.load(f)
        for i, e in enumerate(self.eps):
            e["id"] = i
            e["role"] = role_of(e, pu)
        self.tasks = sorted({(e["suite"], e["task"]) for e in self.eps})
        self.task_id = {t: i for i, t in enumerate(self.tasks)}
        if load_feat:
            self.feat = torch.from_numpy(np.load(f"{BANK}/feat.npy", mmap_mode="r")[:]).to(device)  # fp16 [N, 2, 1152]
        self.act = torch.from_numpy(np.load(f"{BANK}/act.npy")).to(device)
        self.act_valid = torch.from_numpy(np.load(f"{BANK}/act_valid.npy")).to(device)
        self.state = torch.from_numpy(np.load(f"{BANK}/state.npy")).to(device)
        self.has_state = torch.from_numpy(np.load(f"{BANK}/has_state.npy")).to(device)
        E = len(self.eps)
        self.ep_start = torch.tensor([e["start"] for e in self.eps], device=device)
        self.ep_len = torch.tensor([e["length"] for e in self.eps], device=device)
        # last frame index (local) whose next action is known; chunks beyond it repeat that action
        lv = np.zeros(E, np.int64)
        av = np.load(f"{BANK}/act_valid.npy")
        for i, e in enumerate(self.eps):
            v = np.where(av[e["start"]:e["start"] + e["length"]])[0]
            lv[i] = v[-1] if len(v) else 0
        self.ep_last_act = torch.from_numpy(lv).to(device)
        self.ep_task = torch.tensor([self.task_id[(e["suite"], e["task"])] for e in self.eps], device=device)
        self.ep_src = torch.tensor([SRC_ID[e["source"]] for e in self.eps], device=device)
        # reward sign for the value head: hdf5 +1, gxllll -1, minhao continuation +1 / -1 by success_any
        r = np.zeros(E, np.float32)
        for i, e in enumerate(self.eps):
            if e["source"] == "hdf5":
                r[i] = 1.0
            elif e["source"] == "gxllll":
                r[i] = -1.0
            elif e.get("kind") == "continuation":
                r[i] = 1.0 if e["success"] else -1.0
        self.ep_r = torch.from_numpy(r).to(device)
        sub = -np.ones((E, MAX_SUB), np.int64)
        M = np.zeros(E, np.int64)
        for i, e in enumerate(self.eps):
            if e["source"] == "hdf5":
                M[i] = len(e["sub_end"])
                sub[i, :M[i]] = e["sub_end"]
        self.ep_sub = torch.from_numpy(sub).to(device)
        self.ep_M = torch.from_numpy(M).to(device)
        # hdf5 demos per (task, role) and minhao groups
        self.hdf5_by_task = collections.defaultdict(list)
        for e in self.eps:
            if e["source"] == "hdf5":
                self.hdf5_by_task[(e["suite"], e["task"], e["role"])].append(e["id"])
        groups = collections.defaultdict(list)
        for e in self.eps:
            if e["source"] == "minhao" and e.get("kind") == "continuation":
                groups[(e["task"], e["demo"], e["branch_index"])].append(e["id"])
        self.groups = {k: sorted(v, key=lambda i: D.MH_RUNGS.index(self.eps[i]["rung"])) for k, v in groups.items()}

    # ------------------------------------------------------------------------------------------------------------------
    def ids(self, role: str, source: str | None = None, kind: str | None = None) -> list[int]:
        return [e["id"] for e in self.eps if e["role"] == role and (source is None or e["source"] == source)
                and (kind is None or e.get("kind", "episode") == kind)]

    def reference_demo(self, suite: str, task: str) -> int:
        """Episode id of the task's lowest-numbered hdf5 demo (the single demo available at test time)."""
        cands = [e for e in self.eps if e["source"] == "hdf5" and e["suite"] == suite and e["task"] == task]
        return min(cands, key=lambda e: e["demo"])["id"]

    def frames(self, ep: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.ep_start[ep] + t

    def chunk(self, ep: torch.Tensor, t: torch.Tensor, H: int) -> torch.Tensor:
        """Action chunks [b, H, 7] following frame t (indices clamped to the last known action)."""
        tt = t[:, None] + torch.arange(H, device=t.device)[None]
        tt = torch.minimum(tt, self.ep_last_act[ep][:, None])
        return self.act[self.ep_start[ep][:, None] + tt]

    def obs(self, ep: torch.Tensor, t: torch.Tensor, H: int):
        idx = self.frames(ep, t)
        return self.feat[idx].float(), self.state[idx], self.has_state[idx], self.chunk(ep, t, H)
