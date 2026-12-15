"""Model-free replay of the task's demonstration (PLAN.md R3): what pure trajectory replay achieves under the layout
perturbations.

  open   open loop: step t of the trial executes action t of the demonstration (zero motion with the last gripper
         command after its end).
  state  closed loop, observation-blind: at every inference, the demonstration step whose state (EE position and
         gripper opening) is nearest to the current state, searched monotonically in [j_prev, j_prev + WINDOW], and its
         following actions. This is the replay predictor of the theory: it uses the demonstration and the
         proprioceptive state, never the camera images.
  phase  ctx_index (GOAL.md section 3.4): the demonstration step j of the gripper-phase alignment (section 3.2,
         contextflow.ctx_index, the rule the L / GL models are trained with) and its following actions; the history
         is the first replan_steps actions of every returned chunk (what the eval loop executes).

The demonstration is the one the ContextFlow models get (contextflow.policy.TaskInfo, mode task: the A8 episode).
"""

from __future__ import annotations

import numpy as np

WINDOW = 20
GRIP_WEIGHT = 1.0  # m per m of finger opening in the state distance


class ReplayPolicy:
    def __init__(self, mode: str, horizon: int = 10, replan_steps: int = 5):
        from contextflow.policy import TaskInfo

        assert mode in ("open", "state", "phase"), mode
        self.mode, self.horizon, self.replan_steps = mode, horizon, replan_steps
        self.tracker = None
        if mode == "phase":
            from contextflow import ctx_index as _ci

            self.tracker = _ci.PhaseTracker(replan_steps)
        self.tasks = TaskInfo()
        self.demo_info = None
        self.reset()

    def set_task(self, suite: str, suite_task_id: int) -> None:
        from contextflow import data as _data

        ep_idx = self.tasks.demo_episode(suite, suite_task_id, "task")
        ep = _data.find_episode(self.tasks.data_dir, ep_idx)
        self.actions = np.asarray(ep.load("actions"), dtype=np.float64)[:, :7]
        self.states = np.asarray(ep.load("state"), dtype=np.float64)
        self.demo_info = {"mode": "task", "lerobot_episode": ep_idx, "replay": self.mode, "length": len(self.actions)}
        if self.mode == "phase":
            from contextflow import ctx_index as _ci

            self.seg = _ci.segment_demo(np.asarray(ep.load("actions")), np.asarray(ep.load("state")))
            self.demo_info.update(segments=self.seg.to_json(), replan_steps=self.replan_steps)

    def reset(self) -> None:
        self.t = 0
        self.j = 0
        if self.tracker is not None:
            self.tracker.reset()

    def _chunk(self, start: int) -> np.ndarray:
        out = np.zeros((self.horizon, 7))
        n = max(0, min(self.horizon, len(self.actions) - start))
        out[:n] = self.actions[start:start + n]
        out[n:, 6] = self.actions[-1, 6]
        return out

    def infer(self, image, wrist_image, state, prompt):
        if self.mode == "open":
            chunk = self._chunk(self.t)
            info = {"demo_step": self.t}
            self.t += self.replan_steps  # the eval loop executes the first replan_steps actions of every chunk
        elif self.mode == "phase":
            from contextflow import ctx_index as _ci

            t = self.tracker.observe(state)
            ph = self.tracker.phase()
            self.j = _ci.phase_position(self.seg, ph.q, ph.tau, t)
            chunk = self._chunk(self.j)
            self.tracker.returned(chunk)
            s = np.asarray(state, dtype=np.float64)
            info = {"t_pol": t, "demo_step": self.j, "j": self.j, "q": ph.q, "tau": ph.tau,
                    "g": self.tracker.signs[-self.replan_steps:] if t > 0 else [],
                    "eef": [round(float(x), 5) for x in s[:3]], "grip": round(float(s[6] - s[7]), 5)}
        else:
            s = np.asarray(state, dtype=np.float64)
            lo, hi = self.j, min(len(self.states), self.j + WINDOW + 1)
            cand = self.states[lo:hi]
            d = np.linalg.norm(cand[:, :3] - s[:3], axis=1) + GRIP_WEIGHT * np.abs(
                (cand[:, 6] - cand[:, 7]) - (s[6] - s[7]))
            self.j = lo + int(np.argmin(d))
            chunk = self._chunk(self.j)
            info = {"demo_step": self.j, "state_dist": round(float(d.min()), 5)}
        return chunk, info
