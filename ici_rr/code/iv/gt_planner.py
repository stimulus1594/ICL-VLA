"""Ground-truth planner (GOAL.md 4.3, question 5): the current subtask from the simulator, client side.

The subtask list is the gripper segmentation of the task's episode 0 in the library (training tasks: library
position 0; held-out tasks: the L1 episode), i.e. alternating phases open (approach, or after a release) and closed
(transport). eicl.libero_subtasks.StepLabeler (embodied_icl, imported read only) reads, after every env.step, whether
each object the task moves (the objects of its On / In goal predicates) is grasped and which goal predicates hold;
it is reset() right after set_init_state. The pointer only moves forward:
  - open -> closed: an object the task moves, not yet placed, is grasped for MIN_RUN consecutive steps while the
    gripper command is "close" (action[-1] > 0; StepLabeler also flags an object that both open fingers touch, which
    in the M1 smoke on libero_object 9 happened 11 steps before the close command);
  - closed -> open: the held object is released (not grasped for MIN_RUN consecutive steps), or its goal predicate
    becomes true;
  - several objects repeat this in the order of episode 0's segments; the last open segment is never left.
MIN_RUN = 3 is StepLabeler's MIN_GRASP_STEPS (its offline labels drop grasp runs shorter than that).
"""

from __future__ import annotations

import json

from iv.consts import DATA

MIN_RUN = 3


def plan_episode(task_index: int) -> int:
    sp = json.load(open(DATA / "splits.json"))["tasks"][str(task_index)]
    return (sp["L1"] if sp["role"] == "held_out" else sp["library"])[0]


def plan_phases(task_index: int) -> list[str]:
    segs = json.load(open(DATA / "segments.json"))[str(plan_episode(task_index))]["segments"]
    return [s["phase"] for s in segs]


class GtPlanner:
    def __init__(self, inner_env, phases: list[str]):
        from eicl.libero_subtasks import StepLabeler

        self.lab = StepLabeler(inner_env)
        self.phases = list(phases)
        self.goal_of = {}
        for i, s in enumerate(self.lab.goal):
            if s[0].lower() in ("on", "in") and s[1] in self.lab.moved:
                self.goal_of.setdefault(s[1], i)
        self.reset_state()

    def reset_state(self) -> None:
        self.idx = 0
        self.held = None
        self.placed: set[str] = set()
        self.run = {}
        self.events: list[dict] = []

    def reset(self) -> None:
        self.lab.reset()
        self.reset_state()

    def _advance(self, step: int, why: str, obj: str | None) -> None:
        self.idx += 1
        self.events.append({"step": step, "to": self.idx, "phase": self.phases[self.idx], "why": why, "object": obj})

    def update(self, step: int, action=None) -> None:
        """step: the policy step whose action was just executed; action: that action (its last value is the gripper
        command)."""
        if self.idx >= len(self.phases) - 1:
            return
        preds, grasps, _ = self.lab()
        phase = self.phases[self.idx]
        if phase == "open":
            closing = action is None or float(action[-1]) > 0
            for j, o in enumerate(self.lab.moved):
                key = ("grasp", o)
                self.run[key] = self.run.get(key, 0) + 1 if (grasps[j] and closing and o not in self.placed) else 0
                if self.run[key] >= MIN_RUN:
                    self.held = o
                    self.run = {}
                    self._advance(step, "grasp", o)
                    return
        else:
            o = self.held
            if o is None:  # a closed phase entered without a grasp (cannot happen with alternating phases)
                return
            gi = self.goal_of.get(o)
            if gi is not None and preds[gi]:
                self.placed.add(o)
                self.held = None
                self.run = {}
                self._advance(step, "goal", o)
                return
            j = self.lab.moved.index(o)
            key = ("release", o)
            self.run[key] = self.run.get(key, 0) + 1 if not grasps[j] else 0
            if self.run[key] >= MIN_RUN:
                self.held = None
                self.run = {}
                self._advance(step, "release", o)
