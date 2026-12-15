"""Closed-loop known-stage adapter (GOAL.md 4.2): the offline state machine (psr.stage.StageMachine) fed after every
env.step of the live simulation with the same StepLabeler signals (eicl.libero_subtasks, vendored copy).

attach(env) wraps the env's set_init_state and step (instance attributes, around layout_eval's own wrappers):
  - set_init_state: new trial; the step counter restarts;
  - the first NUM_STEPS_WAIT steps are the settle steps; after the last one the state is policy frame 0:
    StepLabeler.reset() (initial heights) and the first update with the settle steps' open command (-1);
  - every later step: update with that step's gripper command (action[-1]) and the signals of the state it produced.
So when the policy is queried at frame t the machine has seen frames 0 .. t, exactly as the offline labelling
(psr.stage.run_episode). Only current and past simulator readings are used; nothing about the future.
The adapter only reads the simulation (MuJoCo object poses and contacts stay inside it): the policy and the retriever
receive only stage_type and the subtask text.
"""

from __future__ import annotations

import hashlib

import numpy as np

from psr import stage as S

NUM_STEPS_WAIT = 10


class StageAdapter:
    def __init__(self, plan: list[S.Op], moved: list[str]):
        self.plan, self.moved = plan, moved
        self.lab = None
        self.machine = S.StageMachine(plan, moved)
        self.n_steps = 0
        self.frame = -1
        self.timeline: list[dict] = []
        self.scene_hash = None
        self.ready = False

    def attach(self, env, init_states=None) -> None:
        from eicl.libero_subtasks import StepLabeler

        inner = env.env
        self.lab = StepLabeler(inner)
        self._env = env
        self._init_states = None if init_states is None else np.asarray(init_states)
        orig_set, orig_step = env.set_init_state, env.step

        def set_init_state(state):
            obs = orig_set(state)
            self.new_trial(state)
            return obs

        def step(action):
            ret = orig_step(action)
            self.after_step(action)
            return ret

        env.set_init_state, env.step = set_init_state, step

    def new_trial(self, state=None) -> None:
        self.machine.reset()
        self.n_steps = 0
        self.frame = -1
        self.timeline = []
        self.ready = False
        self.init_state = None
        if state is not None and self._init_states is not None:
            idx = [i for i, s in enumerate(self._init_states) if np.array_equal(s, np.asarray(state))]
            self.init_state = idx[0] if len(idx) == 1 else None
        sim = self._env.env.sim
        self.scene_hash = hashlib.sha256(np.asarray(sim.get_state().flatten(), np.float64).tobytes()).hexdigest()[:16]

    def _signals(self):
        return self.lab()

    def after_step(self, action) -> None:
        self.n_steps += 1
        if self.n_steps < NUM_STEPS_WAIT:
            return
        if self.n_steps == NUM_STEPS_WAIT:  # policy frame 0
            self.lab.reset()
            cmd = -1.0
        else:
            cmd = float(np.asarray(action, dtype=float)[-1])
        p, g, a = self._signals()
        prev = self.machine.cur.slot
        op = self.machine.update(cmd, p, g, a)
        self.frame += 1
        self.ready = True
        if op.slot != prev or self.frame == 0:
            self.timeline.append({"frame": self.frame, "slot": op.slot, "stage_type": op.stage_type, "text": op.text})

    def state(self) -> dict:
        assert self.ready, "stage queried before the first policy frame"
        st = self.machine.state()
        st["frame"] = self.frame
        return st

    def summary(self) -> dict:
        return {"init_state": self.init_state, "timeline": list(self.timeline), "events": list(self.machine.events),
                "frames": self.frame + 1, "final_stage": self.machine.cur.stage_type, "final_slot": self.machine.cur.slot,
                "scene_hash": self.scene_hash}
