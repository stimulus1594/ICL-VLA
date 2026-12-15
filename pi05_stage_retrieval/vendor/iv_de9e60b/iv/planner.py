"""VLM planner (GOAL.md 4.3; R2, R3): Qwen3-VL-8B-Instruct, zero-shot, greedy. Prompts fixed here; tuned only on
training tasks (scripts/planner_check.py runs them on training-task val episodes).

  - plan: with the task's demonstrations in the library (training tasks; held-out L1 / L_all), the subtask list is
    the T_sub sequence of the task's episode 0 (iv.gt_planner.plan_episode), in order; without (held-out L0), the
    model decomposes the global instruction (DECOMPOSE, one subtask per line);
  - advance: before every query but the first of an episode, the model sees the top image from when the current
    subtask began (the query at which the pointer moved to it; the episode's first query for the first subtask) and
    the current top and wrist images, and answers whether the current subtask is complete (DONE); "yes" moves the
    pointer one forward (never back, never past the last subtask).
DONE version 2 was chosen on 336 questions from the training tasks' val episodes (scripts/planner_tune.py,
outputs/m1/planner_tune.json: the middle of segment j, expected "no", and the middle of segment j + 1, expected
"yes"): greedy accuracy 0.696 (yes recall 90/168, false yes 24/168), against 0.562 for version 1 (the current two
views only: it almost always said no), 0.560 with a hint on what complete means, and 0.533 for an A/B question.
"""

from __future__ import annotations

import re

PLANNER_VERSION = 2
DECOMPOSE = (
    "A robot arm must perform the task: \"{task}\".\n"
    "Break the task into the ordered sequence of short subtasks the robot performs, one per line. Each subtask is "
    "one short imperative instruction (3 to 10 words), for example \"pick up the milk\" and then \"place the milk "
    "in the basket\". Name the objects as the task does. Answer with the list only, one subtask per line, without "
    "numbers."
)
DONE = (
    "A robot arm is performing the task: \"{task}\".\n"
    "Its current subtask is: \"{t_sub}\".\n"
    "The first image is the top camera view when the current subtask began. The second and third images are the "
    "top and wrist camera views now.\n"
    "Has the robot completed the current subtask? Answer with yes or no only."
)


def decompose_messages(task: str) -> list[dict]:
    return [{"role": "user", "content": [{"type": "text", "text": DECOMPOSE.format(task=task)}]}]


def done_messages(task: str, t_sub: str, start_top, top, wrist) -> list[dict]:
    return [{"role": "user", "content": [{"type": "image", "image": start_top}, {"type": "image", "image": top},
                                         {"type": "image", "image": wrist},
                                         {"type": "text", "text": DONE.format(task=task, t_sub=t_sub)}]}]


def parse_plan(text: str) -> list[str]:
    out = []
    for line in (text or "").splitlines():
        s = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)]|step\s*\d+[:.)]?)\s*", "", line.strip(), flags=re.I)
        s = s.strip().strip("\"'`").strip()
        s = re.sub(r"[.!]+$", "", s).strip()
        if s:
            out.append(s[:1].lower() + s[1:])
    return out


def parse_yes(text: str) -> bool | None:
    t = (text or "").strip().lower()
    m = re.match(r"^\W*(yes|no)\b", t)
    if m:
        return m.group(1) == "yes"
    if "yes" in t and "no" not in t:
        return True
    if "no" in t and "yes" not in t:
        return False
    return None
