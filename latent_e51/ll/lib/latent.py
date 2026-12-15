"""LIBERO-Latent (libero_latent GOAL.md section 4.2, ICML2027_PLAN D4): hidden goal (L1) and rotated action frame (L2).

Both are used by multi_attempt.run_task (section 4.1); nothing of the model code or of LIBERO is modified.

L1, hidden goal. A group is a set of LIBERO-Goal tasks that share one scene (the 10 LIBERO-Goal bddl files are identical
apart from :language, :obj_of_interest and :goal). The candidate goals are written down by their benchmark instruction
only; task ids and goal predicates are looked up at run time in the LIBERO benchmark and the candidates' bddl files
(resolve_group). Every group is evaluated on the scene of its first candidate: env built from that task's bddl, its 50
init states. During an attempt every candidate's goal (all its predicates, env.env._eval_predicate, the way the eval's
OTHER_TASK record does it) is evaluated after every policy step. Judges (L1Judge):
  instructed  the policy gets the instruction of one candidate; only that candidate's goal ends the attempt and counts
              as success (the standard eval's rule; for the scene's own task it is the env's `done`);
  any         empty instruction; the first candidate whose goal holds ends the attempt and is recorded as `selected`;
  hidden      (for the B main experiment) like any, but only the hidden candidate is a success; another candidate
              ends the attempt as "completed, wrong goal". The hidden candidate of init state i is assigned by a rule:
              mod (default, i % N), mod+K ((i + K) % N) or fixed:<key>.

L2, rotated action frame. One angle per scene: +theta for even init states, -theta for odd ones. RotatedActions wraps
env.step: the translation part of the action (first 3 numbers) becomes R_z(theta) dp, rotation and gripper unchanged
(theta = 0 passes the action through untouched). The compensated expert (--compensate 1) multiplies the translation of
the policy's action by R_z(-theta) before it goes to the env (compensate()), so the executed action is the policy's own.
"""

from __future__ import annotations

import math
import pathlib
import re

import numpy as np

L1_SUITE = "libero_goal"
# GOAL.md section 1: candidate goals of each group, by benchmark instruction, in the order of the task book's table
# (the first one gives the group's scene). role: "train_test" or "test_only" (later use).
GROUPS: dict[str, dict] = {
    "bowl": {"role": "train_test", "candidates": [
        ("stove", "put the bowl on the stove"),
        ("cabinet", "put the bowl on top of the cabinet"),
        ("plate", "put the bowl on the plate")]},
    "switch": {"role": "train_test", "candidates": [
        ("stove", "turn on the stove"),
        ("drawer", "open the middle drawer of the cabinet")]},
    "wine": {"role": "test_only", "candidates": [
        ("cabinet", "put the wine bottle on top of the cabinet"),
        ("rack", "put the wine bottle on the rack")]},
}
EMPTY = "empty"  # --l1_instruction value for the empty instruction
JUDGES = ("instructed", "any", "hidden")


# ----------------------------------------------------------------------------------------------------------------------
# L1: groups, goals and the judge

def bddl_path(task) -> pathlib.Path:
    from libero.libero import get_libero_path

    return pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file


def parse_goal(bddl_file) -> list[list[str]]:
    """Goal predicates of a bddl file as LIBERO's parser returns them (lower-cased predicate names), e.g.
    [['on', 'akita_black_bowl_1', 'plate_1']]."""
    from libero.libero.envs.bddl_utils import robosuite_parse_problem

    return [list(p) for p in robosuite_parse_problem(str(bddl_file))["goal_state"]]


def raw_goal_text(bddl_file) -> str:
    """The (:goal ...) block of a bddl file, whitespace collapsed (independent of LIBERO's parser; used by the tests)."""
    text = pathlib.Path(bddl_file).read_text()
    m = re.search(r"\(:goal(.*)\)\s*\)\s*$", text, flags=re.S)
    if m is None:
        raise ValueError(f"no (:goal ...) block in {bddl_file}")
    return " ".join(m.group(1).split())


def resolve_group(name: str, benchmark_suite=None) -> dict:
    """Task ids (by benchmark instruction, exactly one match each) and goal predicates (from each candidate's bddl) of
    an L1 group. The scene is the first candidate's task."""
    if name not in GROUPS:
        raise ValueError(f"unknown L1 group {name!r} (known: {sorted(GROUPS)})")
    if benchmark_suite is None:
        from libero.libero import benchmark

        benchmark_suite = benchmark.get_benchmark_dict()[L1_SUITE]()
    tasks = [benchmark_suite.get_task(i) for i in range(benchmark_suite.n_tasks)]
    cands = []
    for key, language in GROUPS[name]["candidates"]:
        ids = [i for i, t in enumerate(tasks) if t.language == language]
        if len(ids) != 1:
            raise ValueError(f"L1 {name}/{key}: {len(ids)} {L1_SUITE} tasks with instruction {language!r}")
        t = tasks[ids[0]]
        b = bddl_path(t)
        cands.append({"key": key, "language": language, "task_id": ids[0], "task_name": t.name, "bddl": str(b),
                      "goal": parse_goal(b)})
    keys = [c["key"] for c in cands]
    assert len(set(keys)) == len(keys), keys
    return {"group": name, "suite": L1_SUITE, "role": GROUPS[name]["role"], "scene_task_id": cands[0]["task_id"],
            "scene_task_name": cands[0]["task_name"], "n": len(cands), "candidates": cands}


def hidden_index(rule: str, init_state: int, n: int, keys: list[str]) -> int:
    """Index of the hidden candidate of an init state: 'mod' -> i % N (default), 'mod+K' -> (i + K) % N,
    'fixed:<key>' -> that candidate."""
    if rule == "mod":
        return int(init_state) % n
    m = re.fullmatch(r"mod\+(\d+)", rule)
    if m:
        return (int(init_state) + int(m.group(1))) % n
    if rule.startswith("fixed:"):
        return keys.index(rule.split(":", 1)[1])
    raise ValueError(f"unknown hidden-goal rule {rule!r}")


def goal_holds(env, goal: list[list[str]]) -> bool:
    """All predicates of a goal hold (every predicate is evaluated, like the problems' _check_success)."""
    vals = [bool(env.env._eval_predicate(p)) for p in goal]
    return all(vals)


class L1Judge:
    """Per attempt: evaluates every candidate's goal after every policy step and decides when the attempt ends."""

    def __init__(self, group: dict, instruction: str, judge: str = "auto", hidden_rule: str = "mod"):
        self.group = group
        self.keys = [c["key"] for c in group["candidates"]]
        if instruction != EMPTY and instruction not in self.keys:
            raise ValueError(f"--l1_instruction {instruction!r} is neither {EMPTY!r} nor one of {self.keys}")
        if judge == "auto":
            judge = "any" if instruction == EMPTY else "instructed"
        if judge not in JUDGES:
            raise ValueError(f"unknown L1 judge {judge!r}")
        if judge == "instructed" and instruction == EMPTY:
            raise ValueError("the instructed judge needs a candidate's instruction")
        self.instruction, self.judge, self.hidden_rule = instruction, judge, hidden_rule
        hidden_index(hidden_rule, 0, group["n"], self.keys)  # validate the rule
        self.goals = {c["key"]: c["goal"] for c in group["candidates"]}
        self.cur: dict | None = None

    @property
    def prompt(self) -> str:
        if self.instruction == EMPTY:
            return ""
        return next(c["language"] for c in self.group["candidates"] if c["key"] == self.instruction)

    def info(self) -> dict:
        g = self.group
        return {"group": g["group"], "role": g["role"], "suite": g["suite"], "scene_task_id": g["scene_task_id"],
                "scene_task_name": g["scene_task_name"], "instruction": self.instruction, "prompt": self.prompt,
                "judge": self.judge, "hidden_rule": self.hidden_rule,
                "candidates": [{k: c[k] for k in ("key", "language", "task_id", "task_name", "goal")}
                               for c in g["candidates"]]}

    def begin(self, init_state: int) -> None:
        h = self.keys[hidden_index(self.hidden_rule, init_state, self.group["n"], self.keys)]
        self.cur = {"hidden": h, "goal_first_step": dict.fromkeys(self.keys), "goal_at_start": None,
                    "selected": None, "selected_tie": None, "env_done_first_step": None, "satisfied_at_end": None,
                    "outcome": None}

    def at_start(self, env) -> None:
        """Goals at the first policy step (after the settle steps), before any policy action."""
        self.cur["goal_at_start"] = {k: goal_holds(env, g) for k, g in self.goals.items()}

    def check(self, env, step: int, env_done: bool) -> tuple[bool, bool, str | None]:
        """After the env.step of policy step `step` -> (end the attempt, success, reason)."""
        c = self.cur
        if env_done and c["env_done_first_step"] is None:
            c["env_done_first_step"] = step
        now = {k: goal_holds(env, g) for k, g in self.goals.items()}
        for k, v in now.items():
            if v and c["goal_first_step"][k] is None:
                c["goal_first_step"][k] = step
        held = [k for k in self.keys if now[k]]
        if self.judge == "instructed":
            if now[self.instruction]:
                c["selected"], c["outcome"] = self.instruction, "success"
                return True, True, "success"
            return False, False, None
        if not held:
            return False, False, None
        c["selected"] = held[0]
        c["selected_tie"] = held if len(held) > 1 else None
        if self.judge == "any":
            c["outcome"] = "success"
            return True, True, "success"
        ok = held[0] == c["hidden"]
        c["outcome"] = "success" if ok else "wrong_goal"
        return True, ok, c["outcome"]

    def finish(self, env) -> dict:
        c = self.cur
        c["satisfied_at_end"] = {k: goal_holds(env, g) for k, g in self.goals.items()}
        if c["outcome"] is None:
            c["outcome"] = "none"
        self.cur = None
        return c


# ----------------------------------------------------------------------------------------------------------------------
# L2: rotated action frame

def rot_z(theta_deg: float) -> np.ndarray:
    t = math.radians(float(theta_deg))
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def scene_theta(theta_abs: float, init_state: int) -> float:
    """+theta for even init states, -theta for odd ones."""
    return float(theta_abs) if int(init_state) % 2 == 0 else -float(theta_abs)


def rotate_translation(action, theta_deg: float):
    """The action with its first 3 numbers (translation) multiplied by R_z(theta); theta = 0 returns it untouched."""
    if theta_deg == 0:
        return action
    a = np.array(action, dtype=np.float64)
    a[:3] = rot_z(theta_deg) @ a[:3]
    return a.tolist() if isinstance(action, list) else a


class RotatedActions:
    """L2 wrapper of one LIBERO env (instance attribute env.step): executed translation = R_z(theta) dp, theta fixed per
    scene by begin(init_state). compensate(): the compensated expert's policy-side R_z(-theta)."""

    def __init__(self, env, theta_abs: float, compensate: bool = False):
        self.env, self.theta_abs, self.compensating = env, float(theta_abs), bool(compensate)
        self.theta = 0.0
        self.last_executed = None
        self._orig_step = env.step
        env.step = self.step
        env.rotated_actions = self

    def begin(self, init_state: int) -> None:
        self.theta = scene_theta(self.theta_abs, init_state)

    def compensate(self, action):
        """Policy side: translation multiplied by R_z(-theta) if compensating, else the action untouched."""
        if not self.compensating:
            return action
        return rotate_translation(action, -self.theta)

    def step(self, action):
        a = rotate_translation(action, self.theta)
        self.last_executed = a
        return self._orig_step(a)

    def info(self) -> dict:
        return {"theta_abs_deg": self.theta_abs, "compensate": self.compensating,
                "sign_rule": "+theta for even init states, -theta for odd ones",
                "executed": "action[:3] -> R_z(theta) action[:3] in env.step; rotation and gripper unchanged",
                "compensation": "policy action[:3] -> R_z(-theta) action[:3] before env.step" if self.compensating
                else None}
