"""Prompts and readouts (vlm_critic/GOAL.md 3.4). English, fixed here; the zero-shot models and the trained ones (B) use
the same prompts. A prompt is a list of parts: ("text", str) or ("image", (episode_id, cam, frame)); the runners turn
image parts into the model's image inputs (always vc.frames-unified frames from vc.sources).

done / sub, two modes
  answer  the last sentence is "Answer yes or no."; score = P(yes) / (P(yes) + P(no)) on the first answer token, P(yes)
          summed over the yes tokens (yes, Yes, YES, with and without a leading space) and P(no) over the no tokens
  reason  the last sentence asks for reasoning in <think></think> and the answer in <answer></answer>; greedy decoding;
          score = the same normalised P(yes) on the first token after <answer>; 0.5 when there is no <answer> or the
          output is cut off (counted, reported)

Reward models (their own formats, frames from the same query): RoboReward (video of the done query's top frames,
expected 1-5 score), SOLE-R1 (its first/current composite of the done query's first and last top frames, progress %),
Robometer (the done query's top frames, success probability of the last frame), GVL (16 shuffled frames, per-frame
progress %).
"""

from __future__ import annotations

import math
import re

ANSWER_LINE = "Answer yes or no."
REASON_LINE = ("First think step by step inside <think></think>, then give your answer, yes or no, inside "
               "<answer></answer>.")
MODES = ("answer", "reason")
YES_STRINGS = ("yes", "Yes", "YES", " yes", " Yes", " YES")
NO_STRINGS = ("no", "No", "NO", " no", " No", " NO")
REASON_MAX_TOKENS = 1024


def _last(mode: str) -> str:
    return {"answer": ANSWER_LINE, "reason": REASON_LINE}[mode]


def done_prompt(q: dict, mode: str) -> list[tuple]:
    eid = q["episode"]
    parts = [("text", "The images show a robot arm attempting a task.\n"
                      f"Task: \"{q['instruction']}\"\n")]
    tops = q["top"]
    if len(tops) == 1:
        parts.append(("text", "Top camera now: "))
        parts.append(("image", (eid, "top", tops[0])))
        parts.append(("text", "\n"))
    else:
        parts.append(("text", f"Top camera, {len(tops)} frames in time order from the start of the episode to now:\n"))
        for i, f in enumerate(tops):
            parts.append(("text", f"Frame {i + 1}: "))
            parts.append(("image", (eid, "top", f)))
            parts.append(("text", "\n"))
    parts.append(("text", "Wrist camera now: "))
    parts.append(("image", (eid, "wrist", q["wrist"][0])))
    parts.append(("text", "\nHas the robot completed the task now, i.e. does the scene now satisfy everything the task "
                          f"asks for?\n{_last(mode)}"))
    return parts


def sub_prompt(q: dict, mode: str) -> list[tuple]:
    eid, ref, step = q["episode"], q["ref_episode"], q["subtask_text"]
    return [
        ("text", "The images show a robot arm attempting a task.\n"
                 f"Task: \"{q['instruction']}\"\n"
                 f"A reference demonstration of the same task, at the moment it completed the step \"{step}\":\n"
                 "Reference top camera: "),
        ("image", (ref, "top", q["ref_top"][0])),
        ("text", "\nReference wrist camera: "),
        ("image", (ref, "wrist", q["ref_wrist"][0])),
        ("text", "\nThe robot now. Top camera 10 steps ago, 5 steps ago and now:\n"),
        ("image", (eid, "top", q["top"][0])),
        ("image", (eid, "top", q["top"][1])),
        ("image", (eid, "top", q["top"][2])),
        ("text", "\nWrist camera now: "),
        ("image", (eid, "wrist", q["wrist"][0])),
        ("text", f"\nHas the robot now completed the step \"{step}\"?\n{_last(mode)}"),
    ]


def prompt(q: dict, mode: str) -> list[tuple]:
    if q["type"] == "done":
        return done_prompt(q, mode)
    if q["type"] == "sub":
        return sub_prompt(q, mode)
    raise ValueError(q["type"])


# ---------------------------------------------------------------------------------------------------------------------
# readouts

def yes_prob(top: dict[str, float]) -> float | None:
    """Normalised P(yes) from {token string: logprob} of one position; None if neither class appears."""
    py = sum(math.exp(lp) for s, lp in top.items() if s in YES_STRINGS)
    pn = sum(math.exp(lp) for s, lp in top.items() if s in NO_STRINGS)
    if py + pn <= 0:
        return None
    return py / (py + pn)


def answer_position(tokens: list[str]) -> int | None:
    """Index of the first generated token after '<answer>' (tokens as decoded strings), skipping whitespace tokens."""
    text = ""
    for i, tok in enumerate(tokens):
        text += tok
        if "<answer>" in text:
            tail = text.split("<answer>", 1)[1]
            j = i + 1
            if tail.strip():  # the tag and the answer share a token: no clean answer position
                return None
            while j < len(tokens) and not tokens[j].strip():
                j += 1
            return j if j < len(tokens) else None
    return None


# GVL (arXiv:2411.04549, its prompt with our frames): the first frame is given as the initial scene with 0%, then the 16
# frames in shuffled order.
def gvl_prompt(q: dict) -> list[tuple]:
    eid, task = q["episode"], q["instruction"]
    parts = [("text", f"You are an expert roboticist tasked to predict task completion percentages for frames of a robot "
                      f"for the task of {task}. The task completion percentages are between 0 and 100, where 100 "
                      "corresponds to full task completion. Note that these frames are in random order, so please pay "
                      "attention to the individual frames when reasoning about task completion percentage.\n"
                      "Initial robot scene: "),
             ("image", (eid, "top", q["first_frame"])),
             ("text", "\nIn the initial robot scene, the task completion percentage is 0.\n"
                      f"Now, for the task of {task}, output the task completion percentage for the following frames "
                      "that are presented in random order. For each frame, format your response as follows: "
                      "Frame {i}: Frame Description: {description}, Task Completion Percentage: {percentage}%\n")]
    for i, f in enumerate(q["frames"]):
        parts.append(("text", f"Frame {i + 1}: "))
        parts.append(("image", (eid, "top", f)))
        parts.append(("text", "\n"))
    return parts


GVL_MAX_TOKENS = 2048


def gvl_parse(text: str, n: int) -> list[float | None]:
    """Per shown frame (1..n) the last 'Task Completion Percentage: X%' after 'Frame i:'; None where missing."""
    out: list[float | None] = [None] * n
    for m in re.finditer(r"Frame\s*(\d+)\s*:(.*?)(?=Frame\s*\d+\s*:|$)", text, re.S):
        i = int(m.group(1)) - 1
        v = re.findall(r"Task Completion Percentage\s*:?\s*\**\s*(-?\d+(?:\.\d+)?)\s*%", m.group(2), re.I)
        if 0 <= i < n and v:
            out[i] = float(v[-1])
    return out


# RoboReward-8B (its model card prompt; video = the done query's top frames)
ROBOREWARD_PROMPT = (
    "Given the task, assign a discrete progress score reward (1,2,3,4,5) for the robot in the video "
    "in the format: ANSWER: <score>\n"
    "Rubric for end-of-episode progress (judge only the final state without time limits):\n"
    "1 - No Success: Final state shows no goal-relevant change for the command.\n"
    "2 - Minimal Progress: Final state shows a small but insufficient change toward the goal.\n"
    "3 - Partial Completion: The final state shows good progress toward the goal but violates more than one requirement "
    "or a major requirement.\n"
    "4 - Near Completion: Final state is correct in region and intent but misses a single minor requirement.\n"
    "5 - Perfect Completion: Final state satisfies all requirements.\n\n"
    "Task: {instruction}")
ROBOREWARD_MAX_TOKENS = 16


def roboreward_expectation(top: dict[str, float]) -> float | None:
    """Expected score over the tokens '1'..'5' (with or without a leading space) at the score position."""
    p = {k: 0.0 for k in range(1, 6)}
    for s, lp in top.items():
        if s.strip() in ("1", "2", "3", "4", "5") and len(s.strip()) == 1:
            p[int(s.strip())] += math.exp(lp)
    z = sum(p.values())
    if z <= 0:
        return None
    return sum(k * v for k, v in p.items()) / z


# SOLE-R1-8B (rewardgen 46179e8, sole.py: system_prompt_template1 and the static-view first/current template)
SOLE_SYSTEM = (
    "You are an expert roboticist with the goal of predicting task progress percentages given frames from a video of a "
    "robot attempting to complete a task. You first think, in the form of an internal monologue, before providing your "
    "final answer. Your reasoning process MUST BE enclosed within <think> </think> tags and should include detailed "
    "reasoning. Your final answer MUST BE enclosed within <answer> </answer> tags and should be a integer (positive or "
    "negative) representing current task progress percentage. Example output format: <think>[detailed reasoning "
    "process]</think><answer>[current task progress]%</answer>")
SOLE_USER = (
    "Here is an image containing multiple camera views of a robot attempting to complete a task. "
    "The views from the very first timestep are shown to the left. The views from the current timestep are shown to the "
    "right. The task description is: {task_description}. "
    "The task progress for the very first timestep is 0%. Predict the task progress for the current timestep.")
SOLE_MAX_TOKENS = 1000


def sole_parse(text: str) -> float | None:
    """rewardgen's get_answer_from_completion: the integer inside <answer>...</answer> (a '%' removed), clipped to
    [-100, 100]; None when there is no parsable answer."""
    m = re.search(r"<answer>(.*?)</answer>", text, re.S) or re.search(r"<answer>(.*?)</answer", text, re.S)
    if not m:
        return None
    a = m.group(1).strip().replace("%", "")
    try:
        v = int(a)
    except ValueError:
        try:
            v = int(round(float(a)))
        except ValueError:
            return None
    return float(max(-100, min(100, v)))
